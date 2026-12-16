#!/usr/bin/env python3
"""Minimal offline demo for the Paradee Voice WIP research preview.

Usage:
  python run_demo.py --reference samples/phase2/ref_af_bella.wav \
      --text "Hello. This is a research preview of Paradee Voice." --out demo.wav

The reference must be a clean 3-10 s WAV (24 kHz preferred; other rates are
resampled). Only synthetic Kokoro voice references are included in this repo;
do not use another person's voice without their explicit consent.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

def find_model_dir():
    for cand in (ROOT / "models/continuous_spk", ROOT / "continuous_spk", ROOT / "models/continuous_pilot"):
        if (cand / "synthesis_int8.onnx").exists():
            return cand
    raise FileNotFoundError("no synthesis_int8.onnx found under models/continuous_spk or continuous_spk")

def find_assets_dir():
    for cand in (ROOT / "assets/paradee_v13", ROOT / "assets"):
        if (cand / "config.json").exists():
            return cand
    raise FileNotFoundError("no assets config.json found")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default=str(ROOT / "samples/phase2/ref_af_bella.wav"))
    ap.add_argument("--text", default="Hello. This is a research preview of Paradee Voice, an experimental offline speech system.")
    ap.add_argument("--out", default=str(ROOT / "demo.wav"))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--assets-dir", default="")
    args = ap.parse_args()
    import numpy as np, soundfile as sf
    from paradee_voice import ParadeeVoice
    model_dir = Path(args.model_dir) if args.model_dir else find_model_dir()
    assets_dir = Path(args.assets_dir) if args.assets_dir else find_assets_dir()
    print(f"model: {model_dir}\nassets: {assets_dir}\nreference: {args.reference}", flush=True)
    m = ParadeeVoice(backend="continuous", model_dir=str(model_dir), assets_dir=str(assets_dir))
    v = m.clone_voice(args.reference, name="synthetic_demo")
    audio = m.speak(args.text, voice=v, speed=args.speed)
    sf.write(args.out, audio, 24000)
    print(f"wrote {args.out}: {len(audio)/24000:.2f} s, peak {float(np.abs(audio).max()):.3f}", flush=True)
    print("Note: research preview; partial synthetic-voice transfer only; not a real-person cloner.", flush=True)

if __name__ == "__main__":
    main()
