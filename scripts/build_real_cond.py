#!/usr/bin/env python3
"""Precompute student-text conditioning for real decoder training (student-consistent fine-tune).

For each real corpus target, run the real-trained text side with the speaker's mean
reference feature and the real alignment, and store F0/N/asr conditioning. The decoder
is then trained with exactly the kind of conditioning it will see from the text side at
inference (instead of teacher-forced real F0/N/asr, which caused a train/inference mismatch).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/real_pilot")
    ap.add_argument("--text-ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--feature-kind", default="rich")
    args = ap.parse_args()
    from paradee_voice.data import PilotCorpus, _align_matrix
    from paradee_voice.models import load_upstream_paradee, StyleAdapter, text_forward_with_style
    from paradee_voice.probe_utils import ensure_paradee_assets
    dev = torch.device("cuda")
    corpus = PilotCorpus(args.corpus, feature_kind=args.feature_kind)
    assets = ensure_paradee_assets()
    ts, vd, _ = load_upstream_paradee(assets, device="cpu"); ts = ts.to(dev).eval()
    ck = torch.load(args.text_ckpt, map_location=dev, weights_only=False)
    ts.load_state_dict(ck["model"])
    ta = StyleAdapter(corpus.feature_dim, text_dim=32, dec_dim=0, hidden=256).to(dev); ta.load_state_dict(ck["adapter"]); ta.eval()
    out = Path(args.out or args.corpus)
    n = 0
    for s in corpus.meta["voices"]:
        vp = Path(args.corpus) / "voices" / f"{s}.pt"
        row = torch.load(vp, map_location="cpu", weights_only=False)
        feat = corpus.mean_feature(s).float()
        for r in row["targets"]:
            if len(r["ids"]) > 512:
                print("skip overlong", s, r.get("target_id"), len(r["ids"]), flush=True)
                continue
            F = int(r["pred_dur"].sum()); T = len(r["ids"])
            aln = _align_matrix(r["pred_dur"], F)[None].to(dev)
            ids = r["ids"].long()[None].to(dev); L = torch.tensor([T], device=dev)
            f = feat[None].to(dev)
            with torch.no_grad():
                s_text, _ = ta(f)
                _, F0, N, asr_tok, _ = text_forward_with_style(ts, ids, L, s_text, aln)
                asr = (asr_tok @ aln)[0].cpu().float()
            r["cond_feat"] = feat.half()
            r["cond_F0"] = F0[0].cpu().float().half()
            r["cond_N"] = N[0].cpu().float().half()
            r["cond_asr"] = asr.half()
            n += 1
        torch.save(row, vp)
        print(f"{s}: {len(row['targets'])} cond rows", flush=True)
    print("done", n, "rows ->", out, flush=True)

if __name__ == "__main__":
    main()
