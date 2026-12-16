#!/usr/bin/env python3
"""Select a reader-disjoint CC0 subset of RPGForgeAI/librivox-character-voices.

Output selection.json: train/val/test rows with reference/target splits to be
materialised by lcv_prepare.py. Readers (not clips) are held out, so evaluation
voices are unseen speakers; each clip yields a disjoint reference span (first
~6 s) and target span (rest) for reference->target training/evaluation.
"""
from __future__ import annotations
import argparse, collections, json, random
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="results/lcv/metadata.jsonl")
    ap.add_argument("--out", default="results/lcv/selection.json")
    ap.add_argument("--min-dur", type=float, default=16.0)
    ap.add_argument("--max-per-reader", type=int, default=2)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.meta)]
    rows = [r for r in rows if r["license"] == "cc0-1.0" and r["reader"] and r["duration_s"] >= args.min_dur]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["reader"]].append(r)
    readers = sorted(by)
    rng = random.Random(args.seed)
    rng.shuffle(readers)
    n = len(readers); n_train = int(n * args.train_frac); n_val = int(n * args.val_frac)
    splits = {"train": readers[:n_train], "val": readers[n_train:n_train + n_val], "test": readers[n_train + n_val:]}
    out = {"dataset": "RPGForgeAI/librivox-character-voices", "license_filter": "cc0-1.0",
           "min_duration_s": args.min_dur, "readers": {k: len(v) for k, v in splits.items()},
           "rows": {}}
    chosen = []
    for sp, rds in splits.items():
        rs = []
        for rd in rds:
            cands = sorted(by[rd], key=lambda r: (-r["duration_s"], r["id"]))
            pick = cands[: args.max_per_reader]
            # diversify gender/delivery if 2 picks and candidates allow
            if len(cands) >= 2:
                # pick one from each gender if possible
                g0 = pick[0]["gender"]; alt = [c for c in cands[1:] if c["gender"] != g0]
                if alt: pick[1] = alt[0]
            rs.extend(pick)
        out["rows"][sp] = rs
        chosen.extend(rs)
        print(sp, "readers", len(rds), "clips", len(rs), flush=True)
    # basic balance
    for sp, rs in out["rows"].items():
        print(sp, collections.Counter(r["gender"] for r in rs), collections.Counter(r["delivery"] for r in rs))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out, "total", len(chosen), "audio_h", round(sum(r["duration_s"] for r in chosen) / 3600, 2), flush=True)

if __name__ == "__main__":
    main()
