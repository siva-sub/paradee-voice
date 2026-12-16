#!/usr/bin/env python3
"""Train a small sweep of design-encoder arms/configs and select one on dev.

Selection rule (transparent and dev-only; test is never touched here):
  1. Rank configs by dev attribute accuracy of the decoded conditional mean
     (register, range, energy, timbre accuracy on held-out-template captions
     of the 4 dev speakers; gender AUC is reported too).
  2. Reject configs whose dev seed diversity is degenerate: mean within-caption
     ECAPA cosine across 4 seeds of the conditional Gaussian >= 0.995 (i.e. the
     seeds are effectively identical voices). If all are degenerate, keep the
     highest-accuracy config and mark it as collapsed.
  3. Among remaining, take highest dev accuracy; tie-break lowest dev NLL.
Best model is copied to --best-out (default /data/runs/design/model.pt).

Usage:
  python scripts/design_sweep.py --configs pca32_kl0,pca32_kl002,... --steps 1200
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ("/app/src", str(ROOT / "src"), "/app/scripts", str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from paradee_voice import design as D  # noqa: E402
import design_train as DT  # noqa: E402

# Sweep v2 (attribute-grid compositional augmentation). Sweep v1 (without the
# attribute grid; three template families held out) showed caption memorisation
# (100% train attribute-head accuracy, ~40% dev) and is reported as an ablation.
SWEEP_DEFS = {
    "pca32_kl002_cls0": {"arch": "pca", "z_dim": 32, "kl_weight": 0.02, "lambda_cls": 0.0, "lambda_attr": 1.0},
    "pca32_kl002_cls1": {"arch": "pca", "z_dim": 32, "kl_weight": 0.02, "lambda_cls": 1.0, "lambda_attr": 1.0},
    "pca32_kl010_cls1": {"arch": "pca", "z_dim": 32, "kl_weight": 0.10, "lambda_cls": 1.0, "lambda_attr": 1.0},
    "pca16_kl002_cls1": {"arch": "pca", "z_dim": 16, "kl_weight": 0.02, "lambda_cls": 1.0, "lambda_attr": 1.0},
    "pca32_kl002_cls1_attr2": {"arch": "pca", "z_dim": 32, "kl_weight": 0.02, "lambda_cls": 1.0, "lambda_attr": 2.0},
    "direct_kl002_cls1": {"arch": "direct", "z_dim": 290, "kl_weight": 0.02, "lambda_cls": 1.0, "lambda_attr": 1.0},
}


def dev_seed_diversity(model: D.DesignModel, dev_rows, seeds=(0, 1, 2, 3)):
    """Dev-only proxy for seed diversity and collapse (no synthesis)."""
    rows = [r for r in dev_rows if r["caption_id"] == "F6_v0"]
    texts = [r["text"] for r in rows]
    feats, mu_e, sig_norm = [], [], []
    mu, sigma = model.conditional(texts)
    sig_norm = np.linalg.norm(sigma, axis=1)
    for s in seeds:
        out = model.features_for(texts, seeds=[s] * len(texts))
        feats.append(out["features"])
    feats = np.stack(feats, axis=0)  # [S, N, 290]
    ec = D.l2_normalize(feats[:, :, :192].reshape(-1, 192)).reshape(len(seeds), len(rows), 192)
    pair_cos = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            pair_cos.append((ec[i] * ec[j]).sum(-1))
    pair_cos = np.stack(pair_cos, axis=0)  # [pairs, N]
    return {
        "n_rows": len(rows),
        "mean_within_caption_seed_ecapa_cos": float(pair_cos.mean()),
        "min_within_caption_seed_ecapa_cos": float(pair_cos.mean(0).min()),
        "max_within_caption_seed_ecapa_cos": float(pair_cos.mean(0).max()),
        "mean_sigma_norm": float(sig_norm.mean()),
        "mean_mu_norm": float(np.linalg.norm(mu, axis=1).mean()),
        "within_caption_f0_std_mean": float(np.std(feats[:, :, 192], axis=0).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--data", default="/data/runs/design/data")
    ap.add_argument("--heldout", default="/app/vendor/paradee/training/data/heldout_200.jsonl")
    ap.add_argument("--models-dir", default="/data/runs/design/models")
    ap.add_argument("--best-out", default="/data/runs/design/model.pt")
    ap.add_argument("--configs", default=",".join(SWEEP_DEFS))
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--select-tag", default="")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    t_all = time.time()
    for tag in [t.strip() for t in args.configs.split(",") if t.strip()]:
        if tag not in SWEEP_DEFS:
            raise SystemExit(f"unknown config {tag}; known: {list(SWEEP_DEFS)}")
        cfg = {
            "tag": tag, "corpus": args.corpus, "data": args.data, "heldout": args.heldout,
            "out": str(models_dir / tag), "arch": "pca", "z_dim": 32, "steps": args.steps,
            "bs": args.bs, "lr": args.lr, "lambda_ecapa": 1.0, "lambda_attr": 1.0,
            "kl_weight": 0.02, "lambda_cls": 1.0, "weight_decay": 0.01, "eval_every": 100, "seed": args.seed,
            "device": args.device,
        }
        cfg.update(SWEEP_DEFS[tag])
        rep = DT.train_one(cfg)
        # dev seed-diversity proxy
        model = D.DesignModel.load(Path(cfg["out"]) / "model.pt")
        rf, rd, split, held = D.load_reference_assets(args.corpus, args.heldout)
        profiles = D.build_voice_profiles(rf, rd, split, held)
        rows = [json.loads(l) for l in open(Path(args.data) / "descriptions.jsonl", encoding="utf-8")]
        dev_rows = [r for r in rows if r["split"] == "dev"]
        for r in dev_rows:
            r["caption_id"] = "F6_v0" if (r["family"] == "flowing" and r["variant"] == 0) else r["id"]
        div = dev_seed_diversity(model, dev_rows)
        rep["dev_seed_diversity"] = div
        reports.append(rep)
        D.save_json(Path(cfg["out"]) / "sweep_row.json", rep)
        print(f"[sweep] {tag}: dev_decoded_acc={rep['best_dev']['pred_attr_acc_mean']:.4f} "
              f"dev_head_acc={rep['best_dev'].get('attr_head_acc_mean', float('nan')):.4f} "
              f"dev_nll={rep['best_dev']['target_nll']:.4f} "
              f"dev_seed_cos={div['mean_within_caption_seed_ecapa_cos']:.4f} sigma_norm={div['mean_sigma_norm']:.3f}", flush=True)

    # selection
    def score(r):
        return (r["best_dev"]["pred_attr_acc_mean"], -r["best_dev"]["target_nll"])

    if args.select_tag:
        best = next(r for r in reports if r["tag"] == args.select_tag)
        reason = f"manual override --select-tag {args.select_tag}"
    else:
        nondeg = [r for r in reports if r["dev_seed_diversity"]["mean_within_caption_seed_ecapa_cos"] < 0.995]
        pool = nondeg if nondeg else reports
        best = max(pool, key=score)
        reason = ("highest dev attribute accuracy among non-degenerate seed-diversity configs"
                  if nondeg else "highest dev attribute accuracy (all configs degenerate in seed diversity)")
    best_model = models_dir / best["tag"] / "model.pt"
    Path(args.best_out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_model, args.best_out)
    summary = {
        "selection_rule": "max dev attribute accuracy over all 24 captions of the 4 dev speakers (unseen speakers; 20 seen-template + 4 held-out-template captions; dev attribute-head and held-out-template accuracy reported separately), tie-break lowest dev NLL; reject configs with dev within-caption seed ECAPA cosine >= 0.995 unless all are degenerate",
        "selected_tag": best["tag"], "selection_reason": reason,
        "best_out": args.best_out, "configs": [r["tag"] for r in reports],
        "elapsed_s": round(time.time() - t_all, 1),
        "rows": [{
            "tag": r["tag"], "arch": r["config"]["arch"], "z_dim": r["config"]["z_dim"],
            "kl_weight": r["config"]["kl_weight"], "lambda_attr": r["config"]["lambda_attr"],
            "lambda_cls": r["config"].get("lambda_cls"),
            "best_step": r["best_step"],
            "dev_attr_acc": r["best_dev"]["pred_attr_acc_mean"],
            "dev_attr_acc_by_attr": r["best_dev"]["pred_attr_acc"],
            "dev_attr_acc_heldout_template": r["best_dev"].get("pred_attr_acc_heldout_tmpl"),
            "dev_attr_acc_heldout_template_mean": r["best_dev"].get("pred_attr_acc_heldout_tmpl_mean"),
            "dev_target_nll": r["best_dev"]["target_nll"],
            "dev_ecapa_cos_to_target": r["best_dev"]["ecapa_cos_to_target"],
            "dev_gender_auc": r["best_dev"].get("pred_gender_auc"),
            "dev_attr_head_acc": r["best_dev"].get("attr_head_acc_mean"),
            "dev_attr_head_acc_by_attr": r["best_dev"].get("attr_head_acc"),
            "dev_attr_head_acc_heldout_template": r["best_dev"].get("attr_head_acc_heldout_tmpl_mean"),
            "dev_seed_ecapa_cos": r["dev_seed_diversity"]["mean_within_caption_seed_ecapa_cos"],
            "dev_sigma_norm": r["dev_seed_diversity"]["mean_sigma_norm"],
            "elapsed_s": r["elapsed_s"],
            "param_count": r["param_count"],
        } for r in reports],
    }
    D.save_json(Path(args.models_dir).parent / "sweep_report.json", summary)
    print(json.dumps({k: summary[k] for k in ["selected_tag", "selection_reason", "elapsed_s"]}, indent=1))


if __name__ == "__main__":
    main()
