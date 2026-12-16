#!/usr/bin/env python3
"""Train the E5 description encoder (conditional Gaussian over speaker features).

Arms
----
* pca    : char-level TextStyleEncoder -> Gaussian over a whitened PCA code of
           the 290-d rich features (PCA fit on train reference features only);
           samples are projected back through the PCA and ECAPA is renormalised.
* direct : TextStyleEncoder -> diagonal Gaussian directly over the 290-d
           standardised rich feature vector (comparison arm).

Training targets are the *conditional pools* of reference features: each
training caption asserts a subset of measurable attributes, and every training
speaker matching those attributes contributes its 5 reference rich features.
Held-out template families are never used for training.

Loss = Gaussian NLL (pool) + lambda_ecapa * (1 - ECAPA cosine of mu) +
       lambda_attr * standardised MSE on 8 interpretable descriptors of mu +
       kl_weight * KL(N(mu, sigma) || N(0, I)).

Model selection uses dev speakers only (never test), by dev attribute accuracy
on the decoded conditional mean (tie-break: dev NLL). Test is reported once by
the evaluation script.

Usage (Modal):
  python scripts/design_train.py --corpus /data/corpus/kokoro28 \
     --data /data/runs/design/data --out /data/runs/design/models/pca_kl002 \
     --arch pca --z-dim 32 --steps 1500 --kl-weight 0.02
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in ("/app/src", str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from paradee_voice import design as D  # noqa: E402


# ---------------------------------------------------------------------------
# Data / feature preparation
# ---------------------------------------------------------------------------


def prepare_data(corpus: str, data_dir: str, heldout: str, arch: str, z_dim: int):
    rf, rd, split, held = D.load_reference_assets(corpus, heldout)
    profiles = D.build_voice_profiles(rf, rd, split, held)
    rows = [json.loads(l) for l in open(Path(data_dir) / "descriptions.jsonl", encoding="utf-8")]
    examples = D.build_training_targets(rows, profiles)
    combo_path = Path(data_dir) / "combo_captions.jsonl"
    n_combo = 0
    if combo_path.exists():
        for r in (json.loads(l) for l in open(combo_path, encoding="utf-8")):
            w = r["target_weights"]
            voices = sorted(w)
            rich = np.concatenate([profiles[v]["rich_per_ref"] for v in voices], axis=0).astype(np.float32)
            weights = np.concatenate([np.full(profiles[v]["rich_per_ref"].shape[0], w[v] / profiles[v]["rich_per_ref"].shape[0], dtype=np.float32)
                                      for v in voices])
            examples.append({"text": r["text"], "voices": voices, "asserted": r["asserted"],
                             "rich": rich, "weights": weights, "family": r["family"], "variant": r["variant"],
                             "synthetic_combo": True})
            n_combo += 1

    # Feature space fit on training reference features ONLY
    train_voices = split["train"]
    rich_train = np.concatenate([profiles[v]["rich_per_ref"] for v in train_voices], axis=0).astype(np.float32)
    fs = D.FeatureSpace.fit(rich_train, z_dim=z_dim if arch == "pca" else 32)
    ev = fs.explained_variance
    whit = np.sqrt(ev + 1e-12)

    def target_codes(rich: np.ndarray) -> np.ndarray:
        """Map rich features [N,290] to the training code space."""
        if arch == "pca":
            return (fs.pca_encode(rich) / whit).astype(np.float32)
        return fs.standardize(rich).astype(np.float32)

    for ex in examples:
        w = np.asarray(ex.get("weights", np.ones(len(ex["rich"]), dtype=np.float32)), dtype=np.float64)
        w = w / w.sum()
        ex["weights"] = w.astype(np.float32)
        ex["label_idx"] = np.array([D.ATTR_CLASSES[a].index(ex["asserted"][a]) if a in ex["asserted"] else -100
                                    for a in D.ATTRIBUTES], dtype=np.int64)
        ex["z_pool"] = target_codes(ex["rich"])
        rich_mean = (ex["rich"].astype(np.float64) * w[:, None]).sum(0).astype(np.float32)
        ex["rich_mean"] = rich_mean
        ex["ecapa_mean"] = D.l2_normalize(rich_mean[:192])
        ex["desc_mean_full"] = (ex["rich"][:, 192:].astype(np.float64) * w[:, None]).sum(0).astype(np.float32)

    # descriptor indices in rich space for the attribute loss
    desc_names = list(rd["descriptor_names"])
    key_idx = np.array([desc_names.index(n) for n in D.KEY_DESCRIPTOR_NAMES], dtype=np.int64)

    tokenizer = D.CharTokenizer.fit([ex["text"] for ex in examples] + [r["text"] for r in rows])
    meta = {
        "arch": arch, "z_dim": int(z_dim if arch == "pca" else 290), "d_model": 128, "n_heads": 4,
        "n_layers": 3, "max_len": 400, "dropout": 0.1,
        "train_voices": train_voices, "dev_voices": split["dev"], "test_voices": split["test"],
    }
    dev_rows = [r for r in rows if r["split"] == "dev"]
    meta["n_combo_examples"] = n_combo
    meta["n_real_examples"] = len(examples) - n_combo
    return {
        "profiles": profiles, "rows": rows, "examples": examples, "fs": fs, "tokenizer": tokenizer,
        "meta": meta, "key_idx": key_idx, "dev_rows": dev_rows, "heldout": held,
        "corpus": corpus, "data_dir": data_dir,
    }


# ---------------------------------------------------------------------------
# Decode helpers in torch (mirrors DesignModel.decode_features)
# ---------------------------------------------------------------------------


class TorchFeatureSpace:
    def __init__(self, fs: D.FeatureSpace, arch: str, device: str):
        self.arch = arch
        self.device = device
        self.mean = torch.tensor(fs.feature_mean, dtype=torch.float32, device=device)
        self.std = torch.tensor(fs.feature_std, dtype=torch.float32, device=device)
        self.components = torch.tensor(fs.components, dtype=torch.float32, device=device)
        self.ev = torch.tensor(fs.explained_variance, dtype=torch.float32, device=device)
        self.pca_mean = torch.tensor(fs.pca_mean, dtype=torch.float32, device=device)

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        if self.arch == "pca":
            z = code * torch.sqrt(self.ev + 1e-12) @ self.components + self.pca_mean
            f = z * self.std + self.mean
        else:
            f = code * self.std + self.mean
        e = f[:, :192]
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.cat([e, f[:, 192:]], dim=-1)


def _batch_pools(examples, idx, device):
    zs = [torch.tensor(examples[i]["z_pool"], dtype=torch.float32) for i in idx]
    maxn = max(z.shape[0] for z in zs)
    d = zs[0].shape[1]
    z_pad = torch.zeros(len(idx), maxn, d, device=device)
    mask = torch.zeros(len(idx), maxn, device=device)
    w_pad = torch.zeros(len(idx), maxn, device=device)
    for b, z in enumerate(zs):
        z_pad[b, :z.shape[0]] = z.to(device)
        mask[b, :z.shape[0]] = 1.0
        w = torch.tensor(examples[idx[b]]["weights"], dtype=torch.float32)
        w_pad[b, :w.shape[0]] = w.to(device)
    ecapa = torch.stack([torch.tensor(examples[i]["ecapa_mean"], dtype=torch.float32) for i in idx]).to(device)
    desc = torch.stack([torch.tensor(examples[i]["desc_mean_full"], dtype=torch.float32) for i in idx]).to(device)
    attr_tgt = torch.tensor(np.stack([examples[i]["label_idx"] for i in idx]), dtype=torch.long, device=device)
    return z_pad, mask, w_pad, ecapa, desc, attr_tgt


# ---------------------------------------------------------------------------
# Train one config
# ---------------------------------------------------------------------------


def train_one(cfg: dict) -> dict:
    import onnxruntime  # noqa: F401  (ensures env consistency, unused)

    t_start = time.time()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    prep = prepare_data(cfg["corpus"], cfg["data"], cfg["heldout"], cfg["arch"], cfg["z_dim"])
    profiles, rows, examples, fs, tokenizer = prep["profiles"], prep["rows"], prep["examples"], prep["fs"], prep["tokenizer"]
    key_idx = prep["key_idx"]
    rd = torch.load(Path(cfg["corpus"]) / "ref_descriptors.pt", map_location="cpu", weights_only=False)
    desc_names = list(rd["descriptor_names"])
    desc_idx = {n: i for i, n in enumerate(desc_names)}
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)

    encoder = D.build_encoder(vocab_size=len(tokenizer.itos), z_dim=prep["meta"]["z_dim"],
                              d_model=prep["meta"]["d_model"], n_heads=prep["meta"]["n_heads"],
                              n_layers=prep["meta"]["n_layers"], max_len=prep["meta"]["max_len"],
                              dropout=prep["meta"]["dropout"]).to(device)
    tfs = TorchFeatureSpace(fs, cfg["arch"], device)
    key_idx_t = torch.tensor(key_idx, dtype=torch.long, device=device)
    attr_std = torch.tensor(fs.feature_std[192:][key_idx], dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(encoder.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01))
    steps = int(cfg["steps"])
    bs = int(cfg["bs"])
    warmup = max(1, int(0.05 * steps))
    n_ex = len(examples)

    def schedule(step):
        if step <= warmup:
            return step / warmup
        t = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0))) * 0.9 + 0.1

    def loss_fn(batch_idx, need_parts=True):
        idx = [int(i) for i in batch_idx]
        texts = [examples[i]["text"] for i in idx]
        ids, mask = tokenizer.batch(texts, max_len=prep["meta"]["max_len"])
        ids_t = torch.from_numpy(ids).to(device)
        mask_t = torch.from_numpy(mask).to(device)
        mu, logvar, logits = encoder(ids_t, mask_t)
        ll = logvar.clamp(-8.0, 4.0)
        z_pad, pool_mask, w_pad, ecapa_tgt, desc_tgt, attr_tgt = _batch_pools(examples, idx, device)
        var = torch.exp(ll)
        diff2 = (z_pad - mu[:, None, :]) ** 2
        nll_terms = 0.5 * (ll[:, None, :] + diff2 / var[:, None, :])
        denom = w_pad.sum(1).clamp_min(1e-8) * mu.shape[1]
        nll = (nll_terms * w_pad[..., None]).sum(dim=(1, 2)) / denom
        l_nll = nll.mean()

        f_mu = tfs.decode(mu)
        ecapa_pred = f_mu[:, :192]
        ecapa_pred = ecapa_pred / ecapa_pred.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        l_ecapa = (1.0 - (ecapa_pred * ecapa_tgt).sum(-1)).mean()

        attr_pred = f_mu[:, 192:][:, key_idx_t]
        desc_key_tgt = desc_tgt[:, key_idx_t]
        l_attr = (((attr_pred - desc_key_tgt) / attr_std) ** 2).mean()

        l_kl = 0.5 * (mu ** 2 + var - 1.0 - ll).mean()
        # auxiliary attribute classification (masked to asserted attributes)
        ce_terms = []
        for ai, a in enumerate(D.ATTRIBUTES):
            tgt = attr_tgt[:, ai]
            keep = tgt >= 0
            if keep.any():
                o = D.ATTR_OFFSETS[a]
                ce_terms.append(F.cross_entropy(logits[keep, o:o + D.ATTR_SIZES[a]], tgt[keep]))
        l_cls = torch.stack(ce_terms).mean() if ce_terms else torch.zeros((), device=device)
        total = (l_nll + cfg["lambda_ecapa"] * l_ecapa + cfg["lambda_attr"] * l_attr
                 + cfg["kl_weight"] * l_kl + cfg.get("lambda_cls", 1.0) * l_cls)
        return total, {"nll": float(l_nll.detach()), "ecapa": float(l_ecapa.detach()),
                       "attr": float(l_attr.detach()), "kl": float(l_kl.detach()), "cls": float(l_cls.detach())}

    # ---- dev evaluation (unseen speakers, held-out templates) -----------
    @torch.no_grad()
    def evaluate(rows_eval, split_name="dev"):
        encoder.eval()
        results = {"n": len(rows_eval)}
        texts = [r["text"] for r in rows_eval]
        ids, mask = tokenizer.batch(texts, max_len=prep["meta"]["max_len"])
        mu, logvar, logits = encoder(torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device))
        ll = logvar.clamp(-8.0, 4.0)
        var = torch.exp(ll)
        mu_np = mu.cpu().numpy()
        f_mu = tfs.decode(mu).cpu().numpy()
        # predicted attributes from decoded mu descriptors
        pred_vals = {k: [] for k in ["f0_mean", "f0_std", "phoneme_rate", "rms", "tilt_mean"]}
        # NOTE: decoded features carry descriptors only; phoneme_rate is not in
        # the 290-d vector, so predicted pace proxies use syllable_rate instead.
        # For consistency with caption labels (phoneme rate), pace accuracy is
        # not computed here; use syllable-rate ordering as a secondary proxy.
        attr_acc = {a: [] for a in ["register", "range", "energy", "timbre"]}
        for r, f in zip(rows_eval, f_mu):
            d = f[192:]
            val = {n: float(d[desc_idx[n]]) for n in ["f0_mean", "f0_std", "rms", "tilt_mean", "syllable_rate"]}
            gender = r["labels"]["gender"]
            reg_t = D.THRESHOLDS["register_f0_hz"][gender]
            pred_reg = "low" if val["f0_mean"] < reg_t["low_max"] else ("high" if val["f0_mean"] >= reg_t["high_min"] else "mid")
            rng_t = D.THRESHOLDS["range_f0_std_hz"]
            pred_rng = "narrow" if val["f0_std"] < rng_t["narrow_max"] else ("wide" if val["f0_std"] >= rng_t["wide_min"] else "medium")
            en_t = D.THRESHOLDS["energy_rms"]
            pred_en = "soft" if val["rms"] < en_t["soft_max"] else ("strong" if val["rms"] >= en_t["strong_min"] else "medium")
            ti_t = D.THRESHOLDS["timbre_tilt"]
            pred_ti = "warm" if val["tilt_mean"] < ti_t["warm_max"] else ("bright" if val["tilt_mean"] >= ti_t["bright_min"] else "neutral")
            for a, p in [("register", pred_reg), ("range", pred_rng), ("energy", pred_en), ("timbre", pred_ti)]:
                if a in r["asserted"]:
                    attr_acc[a].append(p == r["asserted"][a])
        acc = {a: (float(np.mean(v)) if v else None) for a, v in attr_acc.items()}
        # gender: predicted F0 separation (fraction of female > male cut at 150 Hz)
        fem = [f[192:][desc_idx["f0_mean"]] for r, f in zip(rows_eval, f_mu) if r["labels"]["gender"] == "female"]
        mal = [f[192:][desc_idx["f0_mean"]] for r, f in zip(rows_eval, f_mu) if r["labels"]["gender"] == "male"]
        results["pred_attr_acc"] = acc
        results["pred_attr_acc_mean"] = float(np.mean([v for v in acc.values() if v is not None]))
        results["pred_f0_female_mean"] = float(np.mean(fem)) if fem else None
        results["pred_f0_male_mean"] = float(np.mean(mal)) if mal else None
        if fem and mal:
            results["pred_gender_auc"] = float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in fem for b in mal]))
        # feature-space dev NLL / ECAPA cosine against each voice's reference pool
        nlls, coses = [], []
        pools = {}
        for v in {r["voice"] for r in rows_eval}:
            if cfg["arch"] == "pca":
                p = fs.pca_encode(profiles[v]["rich_per_ref"]) / np.sqrt(fs.explained_variance + 1e-12)
            else:
                p = fs.standardize(profiles[v]["rich_per_ref"])
            pools[v] = p.astype(np.float32)
        for bi, (r, m, lv) in enumerate(zip(rows_eval, mu_np, ll.cpu().numpy())):
            v = r["voice"]
            pool = pools[v]
            nll_v = 0.5 * (lv + ((pool - m) ** 2) / np.exp(lv)).mean()
            nlls.append(float(nll_v))
            ep = f_mu[bi, :192]
            ep = ep / max(np.linalg.norm(ep), 1e-8)
            coses.append(float(ep @ profiles[v]["ecapa_mean"]))
        results["target_nll"] = float(np.mean(nlls))
        results["ecapa_cos_to_target"] = float(np.mean(coses))
        # auxiliary attribute-head accuracy (caption semantics; not used for decoding)
        head_labels = D.attr_head_to_labels(logits.detach().cpu().numpy())
        head_acc = {}
        for a in D.ATTRIBUTES:
            vals = [hl[a] == rr["asserted"][a] for hl, rr in zip(head_labels, rows_eval) if a in rr["asserted"]]
            head_acc[a] = float(np.mean(vals)) if vals else None
        results["attr_head_acc"] = head_acc
        results["attr_head_acc_mean"] = float(np.mean([v for v in head_acc.values() if v is not None]))
        # held-out template subset (flowing family) for diagnostics
        ho = [i for i, rr in enumerate(rows_eval) if rr["family"] in D.HELDOUT_FAMILIES]
        if ho:
            hacc = {}
            for a in ["register", "range", "energy", "timbre"]:
                vals = []
                for i in ho:
                    rr = rows_eval[i]
                    if a not in rr["asserted"]:
                        continue
                    d = f_mu[i, 192:]
                    g = rr["labels"]["gender"]
                    reg_t = D.THRESHOLDS["register_f0_hz"][g]
                    if a == "register":
                        p = "low" if d[desc_idx["f0_mean"]] < reg_t["low_max"] else ("high" if d[desc_idx["f0_mean"]] >= reg_t["high_min"] else "mid")
                    elif a == "range":
                        t = D.THRESHOLDS["range_f0_std_hz"]
                        p = "narrow" if d[desc_idx["f0_std"]] < t["narrow_max"] else ("wide" if d[desc_idx["f0_std"]] >= t["wide_min"] else "medium")
                    elif a == "energy":
                        t = D.THRESHOLDS["energy_rms"]
                        p = "soft" if d[desc_idx["rms"]] < t["soft_max"] else ("strong" if d[desc_idx["rms"]] >= t["strong_min"] else "medium")
                    else:
                        t = D.THRESHOLDS["timbre_tilt"]
                        p = "warm" if d[desc_idx["tilt_mean"]] < t["warm_max"] else ("bright" if d[desc_idx["tilt_mean"]] >= t["bright_min"] else "neutral")
                    vals.append(p == rr["asserted"][a])
                hacc[a] = float(np.mean(vals)) if vals else None
            results["pred_attr_acc_heldout_tmpl"] = hacc
            results["pred_attr_acc_heldout_tmpl_mean"] = float(np.mean([v for v in hacc.values() if v is not None]))
            hhead = {a: float(np.mean([(head_labels[i] or {}).get(a) == rows_eval[i]["asserted"][a]
                                       for i in ho if a in rows_eval[i]["asserted"]])) for a in D.ATTRIBUTES}
            results["attr_head_acc_heldout_tmpl_mean"] = float(np.mean(list(hhead.values())))
        encoder.train()
        return results

    log = open(out / "train_log.jsonl", "a")
    best = {"dev_acc": -1.0, "dev_nll": 1e9, "step": -1, "state": None, "eval": None}
    rng = np.random.default_rng(cfg["seed"])
    t0 = time.time()
    for step in range(1, steps + 1):
        encoder.train()
        idx = rng.choice(n_ex, size=bs, replace=False if n_ex >= bs else True)
        total, parts = loss_fn(idx)
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * schedule(step)
        opt.step()
        if step % 50 == 0 or step == steps:
            print(f"[{cfg['tag']}] step {step} loss {float(total):.4f} nll {parts['nll']:.4f} ecapa {parts['ecapa']:.4f} "
                  f"attr {parts['attr']:.4f} kl {parts['kl']:.4f} cls {parts.get('cls', 0.0):.4f} lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        if step % cfg.get("eval_every", 100) == 0 or step == steps:
            ev = evaluate(prep["dev_rows"], "dev")
            rec = {"step": step, "loss": parts, "dev": ev}
            log.write(json.dumps(rec, default=D._json_default) + "\n"); log.flush()
            print(f"[{cfg['tag']}] DEV step {step} decoded_acc {ev['pred_attr_acc_mean']:.3f} "
                  f"(heldout_tmpl {ev.get('pred_attr_acc_heldout_tmpl_mean', float('nan')):.3f}) "
                  f"head_acc {ev['attr_head_acc_mean']:.3f} nll {ev['target_nll']:.3f} cos {ev['ecapa_cos_to_target']:.3f}", flush=True)
            better = (ev["pred_attr_acc_mean"] > best["dev_acc"] + 1e-9) or (
                abs(ev["pred_attr_acc_mean"] - best["dev_acc"]) <= 1e-9 and ev["target_nll"] < best["dev_nll"])
            if better:
                best = {"dev_acc": ev["pred_attr_acc_mean"], "dev_nll": ev["target_nll"], "step": step,
                        "state": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                        "eval": ev}
    log.close()
    if best["state"] is not None:
        encoder.load_state_dict(best["state"])
    encoder.eval()

    model = D.DesignModel(arch=cfg["arch"], tokenizer=tokenizer, encoder=encoder, feature_space=fs,
                          meta={**prep["meta"], "tag": cfg["tag"], "cfg": cfg,
                                "best_step": best["step"], "dev_eval": best["eval"],
                                "explained_variance": [float(x) for x in fs.explained_variance]})
    model.save(out / "model.pt", extra={"cfg": cfg})

    report = {
        "tag": cfg["tag"], "config": cfg, "best_step": best["step"],
        "best_dev": best["eval"], "elapsed_s": round(time.time() - t_start, 1),
        "explained_variance": [float(x) for x in fs.explained_variance],
        "explained_variance_total": float(fs.explained_variance.sum()),
        "n_train_examples": n_ex, "n_train_examples_real": prep["meta"].get("n_real_examples"),
        "n_train_examples_combo": prep["meta"].get("n_combo_examples"),
        "n_train_voices": len(prep["meta"]["train_voices"]),
        "n_dev_rows": len(prep["dev_rows"]),
        "param_count": int(sum(p.numel() for p in encoder.parameters())),
        "model_bytes": int((out / "model.pt").stat().st_size),
    }
    D.save_json(out / "report.json", report)
    print(f"[{cfg['tag']}] done best step {best['step']} dev acc {best['dev_acc']:.3f} -> {out / 'model.pt'}", flush=True)
    return report


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--data", default="/data/runs/design/data")
    ap.add_argument("--heldout", default="/app/vendor/paradee/training/data/heldout_200.jsonl")
    ap.add_argument("--out", default="/data/runs/design/models/pca")
    ap.add_argument("--tag", default="pca")
    ap.add_argument("--arch", default="pca", choices=["pca", "direct"])
    ap.add_argument("--z-dim", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lambda-ecapa", type=float, default=1.0)
    ap.add_argument("--lambda-attr", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = vars(a)
    cfg["tag"] = a.tag
    train_one(cfg)


if __name__ == "__main__":
    main()
