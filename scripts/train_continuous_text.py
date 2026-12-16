#!/usr/bin/env python3
"""Train continuous reference conditioning for Paradee's text side (pilot).

The text side is initialised from upstream Paradee-8M v1.3 and conditioned on a
speaker feature vector (ECAPA + prosody stats) through a small StyleAdapter.
The adapter is trained jointly with the text-side core (unless --freeze-core).
Teacher targets come from the matched Kokoro28 pilot corpus.

Usage (Modal):
  python scripts/train_continuous_text.py --steps 6000 --freeze-core 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/app/src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--extra-corpus", default="", help="optional extra train-only corpus, e.g. /data/corpus/kokoro28_blends")
    ap.add_argument("--feature-kind", default="ecapa_stats", choices=["ecapa_stats", "rich"])
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--out", default="/data/runs/continuous_ecapa")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--adapter-lr", type=float, default=5e-4)
    ap.add_argument("--freeze-core", type=int, default=0)
    ap.add_argument("--style-dropout", type=float, default=0.05)
    ap.add_argument("--feature-noise", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="")
    ap.add_argument("--multistyle", action="store_true", help="per-block style bank (Phase-2 multi-vector conditioning)")
    ap.add_argument("--init-adapters", default="", help="Phase-1 checkpoint whose text adapter initialises the multi-style adapter")
    ap.add_argument("--f0-ref-weight", type=float, default=0.0, help="weight on reference F0 mean/std consistency loss")
    ap.add_argument("--init-from", default="", help="checkpoint (text or vhead) whose core+text adapter initialise this run")
    ap.add_argument("--reset-feature-stats", action="store_true", help="after init-from, re-standardise features with the current corpus stats (for real-domain fine-tuning)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    from paradee_voice.data import PilotCorpus, text_batch
    from paradee_voice.models import (load_upstream_paradee, text_forward_with_style, StyleAdapter,
                                      MultiStyleAdapter, TEXT_BANK_SLOTS, text_forward_with_bank)
    from paradee_voice.probe_utils import ensure_paradee_assets

    assets = ensure_paradee_assets(args.assets) if not Path(args.assets).exists() else Path(args.assets)
    corpus = PilotCorpus(args.corpus, extra_dirs=[x for x in args.extra_corpus.split(",") if x] or None, feature_kind=args.feature_kind)
    ts, vd, cfg = load_upstream_paradee(assets, device="cpu")
    ts = ts.to(dev)
    ref_f0 = {}
    if args.f0_ref_weight > 0:
        for v in corpus.meta["voices"]:
            ds = np.stack([corpus.descriptors[v][r["ref_idx"]]["descriptor"] for r in corpus.ref_feats["voices"][v]])
            ref_f0[v] = ds[:, :2].mean(0)  # raw f0_mean, f0_std
        print(f"reference F0 loss enabled: weight {args.f0_ref_weight}", flush=True)
    ntext, ndec = ts.style.shape[1], vd.style.shape[1]
    base_text = ts.style[:4].detach().mean(0)
    if args.multistyle:
        adapter = MultiStyleAdapter(corpus.feature_dim, TEXT_BANK_SLOTS, ntext, hidden=256, base=base_text).to(dev)
        adapter.set_feature_stats(corpus.feature_mean, corpus.feature_std)
        if args.init_adapters:
            _ck = torch.load(args.init_adapters, map_location="cpu", weights_only=False)
            adapter.init_from_style_adapter(_ck["adapter"], slice(0, ntext))
            adapter.to(dev)
            print(f"initialised multi-style text adapter from {args.init_adapters}", flush=True)
    else:
        adapter = StyleAdapter(corpus.feature_dim, text_dim=ntext, dec_dim=0, hidden=256,
                               base_text=base_text).to(dev)
        adapter.set_feature_stats(corpus.feature_mean, corpus.feature_std)

    core_params = list(ts.parameters())
    if args.freeze_core:
        for p in core_params: p.requires_grad_(False)
    train_params = [p for p in core_params if p.requires_grad] + list(adapter.parameters())
    opt = torch.optim.AdamW([
        {"params": [p for p in core_params if p.requires_grad], "lr": args.lr, "weight_decay": 0.01},
        {"params": list(adapter.parameters()), "lr": args.adapter_lr, "weight_decay": 0.01},
    ])
    sched = lambda s: min(1.0, s / 300.0) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    step = 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        ts.load_state_dict(ck["model"]); adapter.load_state_dict(ck["adapter"])
        if "opt" in ck: opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed step {step}", flush=True)
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=dev, weights_only=False)
        ts.load_state_dict(ck["model"]); adapter.load_state_dict(ck["adapter"])
        print(f"initialised text core+adapter from {args.init_from}", flush=True)
        if args.reset_feature_stats:
            adapter.set_feature_stats(corpus.feature_mean, corpus.feature_std)
            print("reset feature stats to current corpus mean/std", flush=True)
    if args.eval_only:
        pass  # jump to eval below

    ts.train(); adapter.train()
    mean_feat = corpus.feature_mean.to(dev)

    def features_for(rows, rng, eval_mode=False):
        if eval_mode:
            return torch.stack([corpus.mean_feature(r["voice"]) for r in rows]).to(dev).float()
        fs = []
        for r in rows:
            f = corpus.sample_feature(r["voice"], rng=rng)
            fs.append(f)
        f = torch.stack(fs).to(dev).float()
        if args.feature_noise > 0:
            f = f + torch.randn_like(f) * args.feature_noise * corpus.feature_std.to(dev)
        return f

    def loss_fn(batch, features):
        ids = batch["ids"].to(dev); L = batch["lengths"].to(dev); aln = batch["aln"].to(dev)
        dur_t = batch["dur"].to(dev); F0_t = batch["F0"].to(dev); N_t = batch["N"].to(dev)
        t_en = batch["t_en"].to(dev); tm = batch["tm"].to(dev); fm = batch["fm"].to(dev)
        if args.style_dropout > 0 and features is not None:
            drop = (torch.rand(features.shape[0], device=dev) < args.style_dropout)
            if drop.any():
                features = features.clone(); features[drop] = mean_feat
        if args.multistyle:
            bank = adapter(features)
            pdur, pF0, pN, pasr, _ = text_forward_with_bank(ts, ids, L, bank, aln)
        else:
            s_text, _ = adapter(features)
            pdur, pF0, pN, pasr, _ = text_forward_with_style(ts, ids, L, s_text, aln)
        l_dur = (F.l1_loss(torch.log(pdur.clamp_min(1e-3)), torch.log(dur_t.clamp_min(1e-3)), reduction="none") * tm).sum() / tm.sum()
        l_f0 = (F.l1_loss(pF0, F0_t, reduction="none") * fm).sum() / fm.sum() / 100
        l_n = (F.l1_loss(pN, N_t, reduction="none") * fm).sum() / fm.sum()
        l_asr = (F.l1_loss(pasr, t_en, reduction="none") * tm[:, None]).sum() / tm.sum() / 512
        l_f0ref = torch.zeros((), device=dev)
        if args.f0_ref_weight > 0:
            w = fm & (pF0 > 30)
            cnt = w.sum(1).clamp(min=1).float()
            pm = (pF0 * w).sum(1) / cnt
            pstd = torch.sqrt((((pF0 - pm[:, None]) ** 2) * w).sum(1) / cnt + 1e-6)
            tg = torch.tensor([ref_f0[v] for v in batch["voices"]], device=dev, dtype=torch.float32)
            l_f0ref = ((pm - tg[:, 0]).abs() / 50.0 + (pstd - tg[:, 1]).abs() / 30.0).mean()
        total = l_dur + l_f0 + l_n + l_asr + args.f0_ref_weight * l_f0ref
        return total, {"dur": float(l_dur.detach()), "f0": float(l_f0.detach()),
                       "n": float(l_n.detach()), "asr": float(l_asr.detach()),
                       "f0ref": float(l_f0ref.detach())}

    @torch.no_grad()
    def evaluate():
        ts.eval(); adapter.eval()
        acc = None; n = 0; dur_mae = []; f0_rmse = []
        for i in range(0, len(corpus.dev_rows), 32):
            rows = corpus.dev_rows[i:i + 32]
            feats = features_for(rows, None, eval_mode=True)
            batch = text_batch(corpus, rows, features=feats.detach().cpu())
            loss, parts = loss_fn(batch, feats)
            vals = np.array([loss.item(), parts["dur"], parts["f0"], parts["n"], parts["asr"], parts["f0ref"]])
            acc = vals if acc is None else acc + vals; n += 1
            # metrics vs teacher
            L = batch["lengths"].to(dev); ids = batch["ids"].to(dev); aln = batch["aln"].to(dev)
            dur_t = batch["dur"].to(dev); F0_t = batch["F0"].to(dev); fm = batch["fm"].to(dev)
            if args.multistyle:
                bank = adapter(feats)
                pdur, pF0, _, _, _ = text_forward_with_bank(ts, ids, L, bank, aln)
            else:
                s_text, _ = adapter(feats)
                pdur, pF0, _, _, _ = text_forward_with_style(ts, ids, L, s_text, aln)
            # predicted durations for each row
            for bi, r in enumerate(rows):
                t = int(L[bi]); pd = torch.round(pdur[bi, :t]).clamp(min=1)
                td = r["pred_dur"].to(dev)
                m = min(len(pd), len(td))
                dur_mae.append(float((pd[:m].float() - td[:m].float()).abs().mean()))
            f = min(pF0.shape[1], F0_t.shape[1]); v = F0_t[:, :f] > 30
            if v.any():
                f0_rmse.append(float(torch.sqrt(((pF0[:, :f] - F0_t[:, :f])[v] ** 2).mean())))
        ts.train(); adapter.train()
        return {"step": step, "loss": round(float(acc[0] / n), 4), "l_dur": round(float(acc[1] / n), 4),
                "l_f0": round(float(acc[2] / n), 4), "l_n": round(float(acc[3] / n), 4),
                "l_asr": round(float(acc[4] / n), 4), "l_f0ref": round(float(acc[5] / n), 4),
                "dur_mae_frames": round(float(np.mean(dur_mae)), 3),
                "f0_rmse_hz": round(float(np.mean(f0_rmse)), 2)}

    log = open(out / "log.jsonl", "a")
    if args.eval_only:
        ev = evaluate(); print(json.dumps(ev, indent=1)); return
    print(f"text continuous{' multi-style' if args.multistyle else ''}: {sum(p.numel() for p in ts.parameters())/1e6:.2f}M core + adapter {adapter.param_count()/1e3:.1f}k "
          f"| trainable core {sum(p.numel() for p in core_params if p.requires_grad)/1e6:.2f}M | freeze_core={bool(args.freeze_core)}", flush=True)
    rng = random.Random(args.seed)
    t0 = time.time(); s0 = step
    while step < args.steps:
        rows = [corpus.train_rows[rng.randrange(len(corpus.train_rows))] for _ in range(args.bs)]
        feats = features_for(rows, rng)
        batch = text_batch(corpus, rows, features=feats.detach().cpu())
        loss, parts = loss_fn(batch, feats)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step(); step += 1
        for g in opt.param_groups:
            g["lr"] = (args.lr if g is opt.param_groups[0] else args.adapter_lr) * sched(step)
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} dur {parts['dur']:.4f} f0 {parts['f0']:.4f} n {parts['n']:.4f} asr {parts['asr']:.4f} "
                  f"{(time.time()-t0)/(step-s0):.2f}s/step", flush=True)
        if step % 500 == 0 or step == args.steps:
            torch.save({"model": ts.state_dict(), "adapter": adapter.state_dict(), "opt": opt.state_dict(),
                        "step": step, "config": vars(args)}, last)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(); print("EVAL", json.dumps(ev), flush=True); log.write(json.dumps(ev) + "\n"); log.flush()
            torch.save({"model": ts.state_dict(), "adapter": adapter.state_dict(), "step": step}, out / f"step{step}.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
