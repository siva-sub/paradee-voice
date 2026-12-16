#!/usr/bin/env python3
"""Prepare 16 kHz clips + ECAPA targets for compact speaker-encoder distillation.

Reads the Kokoro28 pilot corpus, resamples every reference and target utterance
to 16 kHz, writes WAVs under `/data/corpus/kokoro28/wav16k/`, computes the
SpeechBrain ECAPA embedding (L2-normalised) for each clip, and saves
`/data/corpus/kokoro28/encoder_clips.pt`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    wav_dir = corpus / "wav16k"
    wav_dir.mkdir(exist_ok=True)
    import soundfile as sf
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier

    dev = torch.device(args.device)
    spk = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(corpus / "ecapa"),
        run_opts={"device": str(dev)})
    spk.eval()

    @torch.no_grad()
    def embed(x16):
        t = torch.from_numpy(np.asarray(x16, dtype=np.float32))[None].to(dev)
        e = spk.encode_batch(t).squeeze().detach().cpu().float()
        return e / e.norm().clamp_min(1e-8)

    def to16(x24):
        t = torch.from_numpy(np.asarray(x24, dtype=np.float32))[None]
        y = torchaudio.functional.resample(t, 24000, 16000)[0].numpy()
        return y

    clips = []
    for vp in sorted((corpus / "voices").glob("*.pt")):
        row = torch.load(vp, map_location="cpu", weights_only=False)
        v = row["voice"]; split = row["split"]
        vdir = wav_dir / v; vdir.mkdir(exist_ok=True)
        # references
        for j in range(len(row["refs"])):
            src = corpus / "refs" / v / f"ref_{j}.wav"
            x24, sr = sf.read(src, dtype="float32")
            x16 = to16(x24)
            out = vdir / f"ref_{j}.wav"
            sf.write(out, x16, 16000, subtype="PCM_16")
            clips.append({"clip_id": f"{v}_ref{j}", "voice": v, "split": split, "is_ref": True,
                          "path": str(out), "duration_s": len(x16) / 16000.0,
                          "ecapa": embed(x16)})
        # targets
        for r in row["targets"]:
            x24 = r["audio"].float().numpy() / 32767.0
            x16 = to16(x24)
            out = vdir / f"{r['target_id']}.wav"
            sf.write(out, x16, 16000, subtype="PCM_16")
            clips.append({"clip_id": r["target_id"], "voice": v, "split": split, "is_ref": False,
                          "path": str(out), "duration_s": len(x16) / 16000.0,
                          "ecapa": embed(x16)})
        print(f"{v:12s} {split:5s} clips={len(row['refs']) + len(row['targets'])}", flush=True)
    torch.save({"schema": "paradee-voice/encoder-clips/v1", "clips": clips}, corpus / "encoder_clips.pt")
    print(f"saved {len(clips)} clips to {corpus / 'encoder_clips.pt'}", flush=True)


if __name__ == "__main__":
    main()
