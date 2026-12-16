#!/usr/bin/env python3
"""Merge sharded LCV corpus outputs into one corpus with features + splits."""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import torch
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", default="/data/corpus/lcv_shards")
    ap.add_argument("--out", default="/data/corpus/lcv_real")
    ap.add_argument("--selection", default="/data/runs/lcv/selection.json")
    args = ap.parse_args()
    from paradee_voice.speaker_features import DESCRIPTOR_NAMES
    out = Path(args.out); (out / "voices").mkdir(parents=True, exist_ok=True)
    sel = json.load(open(args.selection))
    split_map = {"train": "train", "val": "dev", "test": "test"}
    sel_ids = {sp: [r["id"] for r in sel["rows"][sp]] for sp in ("train", "val", "test")}
    voices = {}
    for sd in sorted(Path(args.shards_dir).glob("shard_*")):
        for vp in sorted((sd / "voices").glob("*.pt")):
            v = vp.stem
            row = torch.load(vp, map_location="cpu", weights_only=False)
            voices[v] = row
            shutil.copy2(vp, out / "voices" / f"{v}.pt")
            src = sd / "refs" / v
            if src.exists():
                shutil.copytree(src, out / "refs" / v, dirs_exist_ok=True)
    feat_voices, desc_voices, splits = {}, {}, {"train": [], "dev": [], "test": []}
    for sp, s_out in split_map.items():
        for v in sel_ids[sp]:
            if v not in voices: continue
            row = voices[v]; splits[s_out].append(v)
            fr, dr = [], []
            for rr in row["refs"]:
                fr.append({"ref_idx": rr["ref_idx"], "ref_id": rr["ref_id"], "path": rr["path"], "text": rr["text"],
                           "duration_s": rr["duration_s"], "ecapa": rr["ecapa"], "stats": rr["stats"]})
                dr.append({"ref_idx": rr["ref_idx"], "descriptor": rr["descriptor"], "ecapa": rr["ecapa"], "stats": rr["stats"], "rich": rr["rich"]})
            feat_voices[v] = fr; desc_voices[v] = dr
    train_ids = [v for v in splits["train"] if v in feat_voices]
    if not train_ids: train_ids = list(feat_voices)
    X = torch.stack([desc_voices[v][0]["rich"] for v in train_ids])
    torch.save({"schema": "paradee-voice/ref-features/v1", "voices": feat_voices, "feature_mean": X.mean(0),
                "feature_std": X.std(0).clamp_min(1e-6), "train_voices": splits["train"]}, out / "ref_features.pt")
    torch.save({"voices": desc_voices, "descriptor_names": DESCRIPTOR_NAMES}, out / "ref_descriptors.pt")
    voice_meta = {}
    for v, row in voices.items():
        r = row["targets"][0]
        voice_meta[v] = {"n_refs": 1, "n_targets": 1, "split": row["split"], "reader": row.get("reader"),
                         "gender": r.get("gender"), "age": r.get("age"), "delivery": r.get("delivery"),
                         "character": r.get("character"), "duration_s": r.get("duration_s")}
    meta = {"schema": "paradee-voice/lcv-corpus/v1", "sample_rate": 24000, "voices": sorted(voices),
            "splits": splits, "provenance": "RPGForgeAI/librivox-character-voices CC0 LibriVox drama clips (reader-disjoint); reference=first 6s, target=remaining speech (disjoint words); approximate Whisper/G2P alignment; F0/N from audio; t_en from Kokoro text encoder; research preview. Do not impersonate readers.",
            "n_targets": {v: 1 for v in voices}, "voice_meta": voice_meta}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("merged", len(voices), "voices; splits", {k: len(v) for k, v in splits.items()}, "->", out, flush=True)

if __name__ == "__main__":
    main()
