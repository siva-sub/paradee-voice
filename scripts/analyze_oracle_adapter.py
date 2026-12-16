#!/usr/bin/env python3
"""Post-hoc adapter analysis on cached oracle styles.

Uses the per-speaker oracle style vectors optimized in `probe_oracle.py` and
tests whether richer reference features (explicit F0/energy/spectral/HNR
descriptors + ECAPA) map to native styles better than ECAPA+4 stats alone.
Reports style-level cosine/MSE and, optionally, synthesis ECAPA similarity.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/app/src")

TRAIN_VOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_jessica", "af_kore", "af_nova", "af_river",
    "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_liam", "am_onyx",
    "am_santa", "am_puck", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable",
]
DEV_VOICES = ["af_nicole", "am_michael", "bf_alice", "bm_lewis"]
TEST_VOICES = ["af_bella", "am_fenrir", "bf_emma", "bm_george"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-dir", default="/data/runs/probe_oracle")
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--out", default="/data/runs/oracle_adapter_analysis.json")
    args = ap.parse_args()
    o = Path(args.oracle_dir)
    styles = __import__("torch").load(o / "oracle_styles.pt", map_location="cpu", weights_only=False)
    feats = __import__("torch").load(Path(args.corpus) / "ref_features.pt", map_location="cpu", weights_only=False)
    desc = __import__("torch").load(Path(args.corpus) / "ref_descriptors.pt", map_location="cpu", weights_only=False)
    voices = [v for v in TRAIN_VOICES + DEV_VOICES + TEST_VOICES if v in styles]
    train = [v for v in TRAIN_VOICES if v in styles]
    dev = [v for v in DEV_VOICES if v in styles]
    test = [v for v in TEST_VOICES if v in styles]

    def mean_ecapa(v):
        E = __import__("torch").stack([r["ecapa"] for r in feats["voices"][v]]).mean(0)
        return (E / E.norm().clamp_min(1e-8)).numpy()

    def mean_stats(v):
        return __import__("torch").stack([r["stats"] for r in feats["voices"][v]]).mean(0).numpy()

    def mean_rich(v):
        return __import__("torch").stack([r["rich"] for r in desc["voices"][v]]).mean(0).numpy()

    def mean_desc(v):
        return __import__("torch").stack([r["descriptor"] for r in desc["voices"][v]]).mean(0).numpy()

    F = {}
    for v in voices:
        e = mean_ecapa(v); st = mean_stats(v); d = mean_desc(v); r = mean_rich(v)
        F[v] = {
            "ecapa_stats": np.concatenate([e, st]),
            "ecapa_only": e,
            "desc_only": d,
            "rich": r,
            "f0_energy": np.concatenate([st, d[0:10], d[80:88]]),  # stats + f0/energy/syll + spectral shape
            "rich_no_ecapa": d,
            "ecapa_f0": np.concatenate([e, st, d[0:10], d[80:88]]),
        }
    Y_text = {v: styles[v]["text"].numpy() for v in voices}
    Y_dec = {v: styles[v]["dec"].numpy() for v in voices}
    Y = {v: np.concatenate([Y_text[v], Y_dec[v]]) for v in voices}

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    results = {}
    for name in F[next(iter(F))]:
        Xtr = np.stack([F[v][name] for v in train]).astype(np.float64)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtrn = (Xtr - mu) / sd
        C = Xtrn.T @ Xtrn
        best = None
        for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
            W = np.linalg.solve(C + alpha * np.eye(Xtrn.shape[1]), Xtrn.T @ np.stack([Y[v] for v in train]))
            b = np.stack([Y[v] for v in train]).mean(0) - Xtrn.mean(0) @ W

            def pred(vs):
                X = (np.stack([F[v][name] for v in vs]) - mu) / sd
                return X @ W + b
            def sc(vs):
                P = pred(vs)
                text_cos = np.mean([cos(p[:32], Y_text[v]) for p, v in zip(P, vs)])
                dec_cos = np.mean([cos(p[32:], Y_dec[v]) for p, v in zip(P, vs)])
                mse = np.mean([np.mean((p - Y[v]) ** 2) for p, v in zip(P, vs)])
                return float(text_cos), float(dec_cos), float(mse)
            dsc = sc(dev) if dev else (np.nan, np.nan, np.nan)
            key = (dsc[0] + dsc[1]) if not np.isnan(dsc[0]) else 0
            if best is None or key > best[0]:
                best = (key, alpha, dsc, sc(test) if test else (np.nan,) * 3)
        results[name] = {"best_alpha": best[1], "dev_text_cos": round(best[2][0], 4),
                         "dev_dec_cos": round(best[2][1], 4), "dev_mse": round(best[2][2], 4),
                         "test_text_cos": round(best[3][0], 4), "test_dec_cos": round(best[3][1], 4),
                         "test_mse": round(best[3][2], 4)}
    out = {"train": train, "dev": dev, "test": test, "results": results,
           "note": "style-level prediction vs oracle styles; does not by itself prove synthesis quality"}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
