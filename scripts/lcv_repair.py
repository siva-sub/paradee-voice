#!/usr/bin/env python3
"""Scan and sanitise NaN/Inf values in an LCV corpus; rebuild ref features/stats."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/app/src")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/lcv_real")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    from paradee_voice.speaker_features import DESCRIPTOR_NAMES
    root = Path(args.corpus); out = Path(args.out or args.corpus)
    (out / "voices").mkdir(parents=True, exist_ok=True)
    counts = {"ref_rich_nan": 0, "ref_desc_nan": 0, "ref_ecapa_nan": 0, "f0_nan": 0, "n_nan": 0, "ten_nan": 0, "audio_nan": 0, "ids_over": 0, "rows": 0}
    voices = {}
    for vp in sorted((root / "voices").glob("*.pt")):
        row = torch.load(vp, map_location="cpu", weights_only=False)
        for rr in row["refs"]:
            for k in ("rich", "descriptor", "ecapa", "stats"):
                x = rr.get(k)
                if x is not None:
                    xf = torch.as_tensor(x).float()
                    bad = ~torch.isfinite(xf)
                    if bad.any():
                        if k == "rich": counts["ref_rich_nan"] += int(bad.sum())
                        if k == "descriptor": counts["ref_desc_nan"] += int(bad.sum())
                        if k == "ecapa": counts["ref_ecapa_nan"] += int(bad.sum())
                        rr[k] = torch.nan_to_num(xf, nan=0.0, posinf=0.0, neginf=0.0).to(x.dtype)
        for r in row["targets"]:
            counts["rows"] += 1
            if len(r["ids"]) > 512: counts["ids_over"] += 1
            for k, ck in (("F0", "f0_nan"), ("N", "n_nan"), ("t_en", "ten_nan"), ("audio", "audio_nan")):
                x = torch.as_tensor(r[k]).float()
                bad = ~torch.isfinite(x)
                if bad.any():
                    counts[ck] += int(bad.sum())
                    r[k] = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).to(torch.tensor(r[k]).dtype)
        for rr in row["refs"]:
            e = torch.as_tensor(rr["ecapa"]).float(); d = torch.as_tensor(rr["descriptor"]).float()
            rr["rich"] = torch.cat([e, d]).to(torch.float32)
        voices[row["voice"]] = row
        if out == root:
            torch.save(row, vp)
        else:
            torch.save(row, out / "voices" / vp.name)
    sel = json.load(open("/data/runs/lcv/selection.json")) if Path("/data/runs/lcv/selection.json").exists() else None
    feat_voices, desc_voices = {}, {}
    for v, row in voices.items():
        fr, dr = [], []
        for rr in row["refs"]:
            fr.append({"ref_idx": rr["ref_idx"], "ref_id": rr["ref_id"], "path": rr["path"], "text": rr["text"],
                       "duration_s": rr["duration_s"], "ecapa": rr["ecapa"].float(), "stats": rr["stats"].float()})
            dr.append({"ref_idx": rr["ref_idx"], "descriptor": rr["descriptor"].float(), "ecapa": rr["ecapa"].float(),
                       "stats": rr["stats"].float(), "rich": rr["rich"].float()})
        feat_voices[v] = fr; desc_voices[v] = dr
    splits = {"train": [], "dev": [], "test": []}
    split_map = {"train": "train", "val": "dev", "test": "test"}
    for sp in ("train", "val", "test"):
        ids = [r["id"] for r in sel["rows"][sp]] if sel else [v for v, row in voices.items() if row["split"] == split_map[sp]]
        splits[split_map[sp]] = [v for v in ids if v in voices]
    train_ids = [v for v in splits["train"] if v in feat_voices] or list(feat_voices)
    X = torch.stack([desc_voices[v][0]["rich"] for v in train_ids]).float()
    X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    torch.save({"schema": "paradee-voice/ref-features/v1", "voices": feat_voices, "feature_mean": X.mean(0),
                "feature_std": X.std(0).clamp_min(1e-6), "train_voices": splits["train"]}, out / "ref_features.pt")
    torch.save({"voices": desc_voices, "descriptor_names": DESCRIPTOR_NAMES}, out / "ref_descriptors.pt")
    voice_meta = {}
    for v, row in voices.items():
        r = row["targets"][0]
        voice_meta[v] = {"n_refs": 1, "n_targets": 1, "split": row["split"], "reader": row.get("reader"),
                         "gender": r.get("gender"), "age": r.get("age"), "delivery": r.get("delivery"),
                         "character": r.get("character"), "duration_s": r.get("duration_s")}
    meta = {"schema": "paradee-voice/lcv-corpus/v1", "sample_rate": 24000, "voices": list(voices), "splits": splits,
            "provenance": "RPGForgeAI/librivox-character-voices CC0 LibriVox drama clips (reader-disjoint); reference=first 6s, target=remaining speech (disjoint words); approximate Whisper/G2P alignment; F0/N from audio; t_en from Kokoro text encoder; research preview. Do not impersonate readers.",
            "n_targets": {v: 1 for v in voices}, "voice_meta": voice_meta}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(counts, indent=1), flush=True)
    print("rich finite", bool(torch.isfinite(X).all()), "min", float(X.min()), "max", float(X.max()), "std_min", float(X.std(0).min()), flush=True)

if __name__ == "__main__":
    main()
