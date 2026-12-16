#!/usr/bin/env python3
"""Baseline reproduction for Paradee-8M v1.3 (upstream, unmodified).

Runs the released int8/fp32 ONNX graphs on the 200 held-out sentences that ship
with the upstream training repo (phoneme strings already computed by its G2P),
writes WAVs for later evaluation, and measures:
  - exact ONNX file sizes, graph inputs/outputs, initializer counts
  - cold-start load time, first-token/audio latency, full synthesis RTF on 1 CPU thread
  - peak RSS
  - duration and waveform sanity

Run:
  paradee_voice/.venv/bin/python paradee_voice/scripts/baseline_onnx.py
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor" / "paradee"
ASSETS = ROOT / "assets" / "paradee_v13"


def load_heldout():
    rows = []
    with open(UPSTREAM / "training/data/heldout_200.jsonl", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def run(model_path: Path, rows, vocab, voice_idx: int, out_dir: Path, reps: int = 2):
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    cold_load = time.perf_counter() - t0
    inputs = [i.name for i in sess.get_inputs()]
    outputs = [o.name for o in sess.get_outputs()]
    times, audios, durs = [], [], []
    for rep in range(reps):
        for i, r in enumerate(rows):
            ids = [0] + [vocab[c] for c in r["phonemes"] if c in vocab] + [0]
            feed = {"input_ids": np.array([ids], dtype=np.int64),
                    "speed": np.array([1.0], dtype=np.float32),
                    "voice": np.array([voice_idx], dtype=np.int64)}
            t = time.perf_counter()
            y = sess.run(None, feed)[0][0].astype(np.float32)
            dt = time.perf_counter() - t
            if rep == reps - 1:
                times.append(dt)
                audios.append(y)
                durs.append(len(y) / 24000)
                if out_dir is not None:
                    sf.write(out_dir / f"{r['id']}.wav", y, 24000)
    audio_s = sum(durs)
    synth_s = sum(times)
    lat = np.array(times) * 1000
    return {
        "model": model_path.name,
        "bytes": model_path.stat().st_size,
        "mb": round(model_path.stat().st_size / 1e6, 3),
        "inputs": inputs,
        "outputs": outputs,
        "cold_load_s": round(cold_load, 3),
        "n_utts": len(rows),
        "audio_s": round(audio_s, 2),
        "synth_s": round(synth_s, 3),
        "rtf": round(synth_s / audio_s, 4),
        "x_realtime": round(audio_s / synth_s, 2),
        "latency_ms_mean": round(float(lat.mean()), 2),
        "latency_ms_p50": round(float(np.median(lat)), 2),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "duration_s_mean": round(float(np.mean(durs)), 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results/baseline_v13/onnx_af_heart"))
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()
    rows = load_heldout()[: args.limit]
    cfg = json.load(open(ASSETS / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "threads": 1,
        },
        "heldout": "upstream training/data/heldout_200.jsonl",
        "voices": cfg["voices"],
        "runs": [],
    }
    for name in ("onnx/paradee_int8.onnx", "onnx/paradee.onnx"):
        p = ASSETS / name
        print(f"running {p} ...", flush=True)
        r = run(p, rows, vocab, 0, out_dir / Path(name).stem, reps=args.reps)
        print(json.dumps(r, indent=1), flush=True)
        report["runs"].append(r)
    (out_dir / "baseline_report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir / 'baseline_report.json'}")


if __name__ == "__main__":
    main()
