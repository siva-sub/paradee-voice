#!/usr/bin/env python3
"""Working real-speaker cloning demo using Kyutai Pocket TTS small models.

This is an external open model (not our 8M ONNX package): MIT code, CC-BY-4.0
weights, gated HF repo `kyutai/pocket-tts`. Install with
`pip install -r requirements-pocket.txt` and request access to the gated repo
for the model weights (or use a voice/config you have rights to).

Usage:
  python run_pocket_demo.py --reference samples/pocket_tts/reference_mrs_jones_cc0.wav \
      --text "Hello. This is a cloned character voice." --out cloned.wav
"""
from __future__ import annotations
import argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default="samples/pocket_tts/reference_mrs_jones_cc0.wav")
    ap.add_argument("--text", default="Hello. This is a cloned character voice.")
    ap.add_argument("--out", default="pocket_clone.wav")
    ap.add_argument("--model", default="english_18m_2026-10",
                    help="english_18m_2026-10 (best identity), english_7m_2026-10 (best balance), english_2m_2026-10")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--config", default="", help="local Pocket TTS model config YAML (e.g. our fine-tuned 7m-LCV checkpoint)")
    args = ap.parse_args()
    import numpy as np, soundfile as sf, torch
    from pocket_tts import TTSModel
    model = TTSModel.load_model(config=args.config) if args.config else TTSModel.load_model(language=args.model)
    state = model.get_state_for_audio_prompt(args.reference)
    torch.manual_seed(args.seed)
    audio = model.generate_audio(state, args.text, copy_state=True).detach().cpu().numpy().squeeze()
    sf.write(args.out, audio, model.sample_rate)
    print(f"wrote {args.out}: {len(audio)/model.sample_rate:.2f}s peak {float(np.abs(audio).max()):.3f}")
    print("External Pocket TTS research preview (MIT code, CC-BY-4.0 weights); not our 8M ONNX package.")
    print("Use only voices you have consent to clone; do not impersonate readers/real people.")

if __name__ == "__main__":
    main()
