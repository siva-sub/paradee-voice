#!/usr/bin/env python3
"""Precompute reference-clip speaker features for the Kokoro28 pilot.

For every reference WAV we compute:
  - SpeechBrain ECAPA-TDNN embedding (192-d, L2-normalised) — pilot reference
    encoder ("teacher" representation; compact encoder is distilled later).
  - 4 explicit prosody/channel statistics: mean F0, F0 std, RMS, duration.
Together: 196-d feature vector. Also computes teacher-target ECAPA embeddings
for dev/test rows (for later evaluation anchors).

Output: /data/corpus/kokoro28/ref_features.pt
  {"schema": ..., "voices": {voice: [{"ref_idx", "ecapa", "stats", "path", ...}]},
   "feature_mean": tensor(196), "feature_std": tensor(196)}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    out = Path(args.out) if args.out else corpus / "ref_features.pt"
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import f0_stats
    from speechbrain.inference.speaker import EncoderClassifier
    import torchaudio

    dev = torch.device(args.device)
    spk = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(corpus / "ecapa"),
        run_opts={"device": str(dev)},
    )
    spk.eval()

    @torch.no_grad()
    def embed(wav):
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None]
        x = torchaudio.functional.resample(x, 24000, 16000).to(dev)
        e = spk.encode_batch(x).squeeze().detach().cpu().float()
        return e / e.norm().clamp_min(1e-8)

    import soundfile as sf
    voices = sorted(p.stem for p in (corpus / "voices").glob("*.pt"))
    feats = {}
    for v in voices:
        row = torch.load(corpus / "voices" / f"{v}.pt", map_location="cpu", weights_only=False)
        refs = []
        for j, r in enumerate(row["refs"]):
            path = corpus / "refs" / v / f"ref_{j}.wav"
            wav, sr = sf.read(path, dtype="float32")
            assert sr == 24000
            e = embed(wav)
            st = f0_stats(wav)
            rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
            stats = torch.tensor([st["mean"], st["std"], rms, len(wav) / 24000.0], dtype=torch.float32)
            refs.append({"ref_idx": j, "ref_id": r["ref_id"], "path": str(path),
                         "text": r["text"], "duration_s": len(wav) / 24000.0,
                         "ecapa": e, "stats": stats})
        feats[v] = refs
        print(f"{v:12s} {len(refs)} refs  ecapa norm {refs[0]['ecapa'].norm():.3f}  "
              f"f0 {np.mean([x['stats'][0].item() for x in refs]):.1f} Hz", flush=True)

    # feature statistics over train speakers
    train_voices = [v for v in voices if torch.load(corpus / "voices" / f"{v}.pt", map_location="cpu", weights_only=False)["split"] == "train"]
    allf = []
    for v in train_voices:
        for r in feats[v]:
            allf.append(torch.cat([r["ecapa"], r["stats"]]))
    X = torch.stack(allf)
    mean, std = X.mean(0), X.std(0).clamp_min(1e-6)
    torch.save({"schema": "paradee-voice/ref-features/v1", "voices": feats,
                "feature_mean": mean, "feature_std": std,
                "train_voices": train_voices}, out)
    print(f"saved {out}: {len(feats)} voices, feature dim {mean.numel()}, train voices {len(train_voices)}", flush=True)


if __name__ == "__main__":
    main()
