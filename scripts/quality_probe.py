#!/usr/bin/env python3
"""Score WAVs with UTMOS22-strong and UTMOSv2 (naturalness) + HNR."""
import glob, json, os, sys
import numpy as np, soundfile as sf
sys.path.insert(0, "/app/src")
from paradee_voice.eval_metrics import UTMOS22StrongScorer, UTMOSv2Scorer, hnr_diagnostic
src = sys.argv[1] if len(sys.argv) > 1 else "/data/runs/variant_probe"
out = sys.argv[2] if len(sys.argv) > 2 else "/data/runs/variant_probe/utmos.json"
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
files = sorted(glob.glob(os.path.join(src, "**", "*.wav"), recursive=True))
print("files", len(files), flush=True)
u22 = UTMOS22StrongScorer(device="cuda")
u2 = UTMOSv2Scorer(device="cuda", cache_dir="/data/runs/baseline_eval/cache/utmosv2")
res = {}
for p in files:
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    key = os.path.relpath(p, src)
    r = {"utmos22": round(float(u22.score_arrays([x], sr=sr)[0]), 3), "utmosv2": round(float(np.mean(u2.score_arrays([x], sr=sr, num_repetitions=reps))), 3), "hnr_2_4k": round(float(hnr_diagnostic(x).get("hnr_2_4khz_db", 0)), 2)}
    res[key] = r; print(key, r, flush=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
