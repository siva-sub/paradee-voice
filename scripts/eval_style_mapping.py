#!/usr/bin/env python3
"""Compare reference->style mapping strategies on dev/test speakers.

Uses a trained continuous checkpoint's adapters to produce a style bank for the
20 train speakers, then compares:
  - adapter: the learned neural adapter on the reference feature
  - nearest: nearest train speaker in feature space
  - knn: similarity-weighted average of top-k train speaker styles
  - ridge: linear map from reference features to style vectors
Metrics are ECAPA generated-target vs reference clips (no F0/HNR to keep it fast).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/app/src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--assets", default="/data/assets/paradee_v13")
    ap.add_argument("--text-ckpt", required=True)
    ap.add_argument("--vhead-ckpt", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--feature-kind", default="rich", choices=["ecapa_stats", "rich"])
    ap.add_argument("--out", default="/data/runs/style_mapping_dev")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    from paradee_voice.data import PilotCorpus
    from paradee_voice.models import load_upstream_paradee, StyleAdapter, synth_with_styles
    from paradee_voice.eval_metrics import EcapaEncoder, read_audio, cosine, mean_embedding
    import soundfile as sf

    corpus = PilotCorpus(args.corpus, feature_kind=args.feature_kind)
    ts, vd, cfg = load_upstream_paradee(args.assets, device=dev)
    for p in ts.parameters(): p.requires_grad_(False)
    for p in vd.parameters(): p.requires_grad_(False)
    ck = torch.load(args.text_ckpt, map_location=dev, weights_only=False); ts.load_state_dict(ck["model"])
    ta = StyleAdapter(corpus.feature_dim, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"])
    ck2 = torch.load(args.vhead_ckpt, map_location=dev, weights_only=False); vd.load_state_dict(ck2["model"])
    da = StyleAdapter(corpus.feature_dim, text_dim=0, dec_dim=16, hidden=256).to(dev); da.load_state_dict(ck2["adapter"])
    ts.eval(); vd.eval(); ta.eval(); da.eval()

    train_v = [v for v in corpus.splits["train"] if v in corpus.voices]
    eval_v = [v for v in corpus.splits[args.split] if v in corpus.voices]
    Xtr = torch.stack([corpus.mean_feature(v) for v in train_v]).float()
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Xtrn = (Xtr - mu) / sd
    with torch.no_grad():
        S_text = torch.stack([ta(Xtr.to(dev))[0][0] for _ in [0]]).squeeze(0) if False else None
        st_list, sd_list = [], []
        for v in train_v:
            z = corpus.mean_feature(v)[None].to(dev).float()
            a, _ = ta(z); _, b = da(z)
            st_list.append(a[0].cpu()); sd_list.append(b[0].cpu())
        S_text = torch.stack(st_list); S_dec = torch.stack(sd_list)
        # feature standardization to match adapters
        Xmean = ta.feat_mean.cpu(); Xstd = ta.feat_std.cpu()
        # For a train feature bank, compute styles via adapters using standardized features (already done).
    # eval features
    Xev = torch.stack([corpus.mean_feature(v) for v in eval_v]).float()
    Xevn = (Xev - mu) / sd

    def adapter_styles(X):
        z = X.to(dev).float()
        with torch.no_grad():
            a, _ = ta(z); _, b = da(z)
        return a.cpu(), b.cpu()

    def nearest_styles(Xn, k=1, temp=0.25):
        # Euclidean distance in standardized feature space
        d = torch.cdist(Xn, Xtrn)  # [E, T]
        vals, idx = torch.topk(d, k, largest=False)
        if k == 1:
            w = torch.ones_like(vals)
        else:
            w = torch.softmax(-(vals ** 2) / (temp ** 2), dim=1)
        w = w / w.sum(1, keepdim=True)
        st = (S_text[idx] * w[:, :, None]).sum(1)
        sd = (S_dec[idx] * w[:, :, None]).sum(1)
        return st, sd, idx, w

    def ridge_styles(alpha):
        # standardize by train stats from adapter
        Xm, Xs = ta.feat_mean.cpu(), ta.feat_std.cpu()
        A = (Xtr - Xm) / Xs
        Ae = (Xev - Xm) / Xs
        C = A.T @ A
        st = Ae @ torch.linalg.solve(C + alpha * torch.eye(A.shape[1]), A.T @ S_text)
        sd = Ae @ torch.linalg.solve(C + alpha * torch.eye(A.shape[1]), A.T @ S_dec)
        return st, sd

    enc = EcapaEncoder(device=args.device, savedir=str(Path(args.corpus) / "ecapa"))
    ref_emb = {}
    for v in eval_v:
        paths = [corpus.ref_wav(v, j) for j in range(len(corpus.voices[v]["refs"]))]
        ref_emb[v] = mean_embedding(enc.embed_files(paths))

    def evaluate(name, st_all, sd_all, save=False):
        per = {}
        for vi, v in enumerate(eval_v):
            rows = corpus.voices[v]["targets"]
            embs = []
            vdir = out / name / v; vdir.mkdir(parents=True, exist_ok=True)
            for k, r in enumerate(rows):
                torch.manual_seed(args.seed + 1000 * vi + k)
                y = synth_with_styles(ts, vd, r["ids"], st_all[vi], sd_all[vi])
                if save and k < 3:
                    sf.write(vdir / f"{r['target_id']}.wav", y, 24000)
                embs.append(enc.embed_arrays([y])[0])
            per[v] = round(float(np.mean([cosine(e, ref_emb[v]) for e in embs])), 4)
        macro = float(np.mean(list(per.values())))
        return {"macro_gen_ref": round(macro, 4), "per_voice": per}

    results = {}
    # adapter
    a_st, a_sd = adapter_styles(Xev)
    results["adapter"] = evaluate("adapter", a_st, a_sd, save=True)
    print("adapter", results["adapter"], flush=True)
    # nearest (rich feature space)
    for k in (1, 2, 4):
        st, sd, _, _ = nearest_styles(Xevn, k=k, temp=0.25)
        results[f"knn_k{k}"] = evaluate(f"knn_k{k}", st, sd, save=(k == 1))
        print(f"knn_k{k}", results[f"knn_k{k}"], flush=True)
    # ridge (rich features)
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        st, sd = ridge_styles(alpha)
        results[f"ridge_a{alpha:g}"] = evaluate(f"ridge_a{alpha:g}", st, sd)
        print(f"ridge_a{alpha:g}", results[f"ridge_a{alpha:g}"], flush=True)
    # save best per-voice samples? (knn1/adapter already saved)
    report = {"split": args.split, "feature_kind": args.feature_kind, "results": results}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
