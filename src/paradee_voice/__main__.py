"""Command-line interface for Paradee Voice."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .api import ParadeeVoice, UnsupportedControlError, SAMPLE_RATE
from .voice import save_voice


def _write(path, audio, sr=SAMPLE_RATE):
    import soundfile as sf
    sf.write(path, audio, sr)
    print(f"wrote {path} ({len(audio) / sr:.2f} s)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="paradee_voice", description="Paradee Voice — compact offline TTS")
    ap.add_argument("--backend", default="baseline", choices=["baseline", "continuous"])
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--assets-dir", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("voices", help="list available fixed voices")
    p = sub.add_parser("info", help="show backend capabilities")
    p = sub.add_parser("speak", help="synthesise text to a WAV file")
    p.add_argument("--text", required=True)
    p.add_argument("--voice", default="af_heart")
    p.add_argument("--voice-file", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--direction", default="")
    p = sub.add_parser("save-voice", help="write a fixed-voice reference file")
    p.add_argument("--voice", default="af_heart")
    p.add_argument("--out", required=True)
    p = sub.add_parser("clone", help="enrol a reference voice (continuous backend only)")
    p.add_argument("--reference", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("design", help="design a voice from text (continuous backend only)")
    p.add_argument("--description", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "voices":
        m = ParadeeVoice(backend="baseline", assets_dir=args.assets_dir or None)
        print("\n".join(m.voices))
        return 0
    if args.cmd == "info":
        m = ParadeeVoice(backend=args.backend, assets_dir=args.assets_dir or None, model_dir=args.model_dir or None)
        print(json.dumps({"backend": args.backend, "capabilities": sorted(m.capabilities), "voices": m.voices}, indent=2))
        return 0
    if args.cmd == "speak":
        m = ParadeeVoice(backend=args.backend, assets_dir=args.assets_dir or None, model_dir=args.model_dir or None)
        voice = m.load_voice(args.voice_file) if args.voice_file else args.voice
        audio = m.speak(args.text, voice=voice, speed=args.speed, direction=args.direction or None)
        _write(args.out, audio)
        return 0
    if args.cmd == "save-voice":
        m = ParadeeVoice(backend="baseline", assets_dir=args.assets_dir or None)
        v = m.backend.resolve_voice(args.voice)
        from .voice import Voice
        path = save_voice(Voice(kind="fixed", name=v, voice_id=v, backend="baseline"), args.out)
        print(f"wrote {path}")
        return 0
    m = ParadeeVoice(backend=args.backend, assets_dir=args.assets_dir or None, model_dir=args.model_dir or None)
    if args.cmd == "clone":
        v = m.clone_voice(args.reference, name=args.name)
    elif args.cmd == "design":
        v = m.design_voice(args.description, seed=args.seed)
    else:
        raise SystemExit(f"unknown command {args.cmd}")
    save_voice(v, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
