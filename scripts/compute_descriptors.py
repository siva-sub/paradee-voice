#!/usr/bin/env python3
"""Compute explicit acoustic descriptors for every reference clip."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    import sys; sys.path.insert(0, "/app/src")
    from paradee_voice.speaker_features import extract_descriptors, combine_features, DESCRIPTOR_NAMES
    import soundfile as sf
    base = torch.load(corpus / "ref_features.pt", map_location="cpu", weights_only=False)
    out = {}
    for v, refs in base["voices"].items():
        rows = []
        for r in refs:
            wav, sr = sf.read(r["path"], dtype="float32")
            assert sr == 24000
            d = extract_descriptors(wav, sr)
            rows.append({"ref_idx": r["ref_idx"], "descriptor": torch.from_numpy(d),
                         "ecapa": r["ecapa"], "stats": r["stats"],
                         "rich": torch.from_numpy(combine_features(r["ecapa"].numpy(), d))})
        out[v] = rows
    torch.save({"voices": out, "descriptor_names": DESCRIPTOR_NAMES}, corpus / "ref_descriptors.pt")
    dims = [len(out[v][0]["rich"]) for v in out]
    print(f"saved {corpus / 'ref_descriptors.pt'}: {len(out)} voices, rich dim {set(dims)}")

if __name__ == "__main__":
    main()
