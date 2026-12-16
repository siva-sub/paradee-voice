#!/usr/bin/env python3
"""Build the E5 voice-design description corpus and per-voice measured profiles.

Outputs (under --out, default results/design/data):
  voices.json       per-voice measured profile, attribute labels, thresholds
  descriptions.jsonl  one row per (voice, family, variant) synthetic caption
  corpus_stats.json   counts, split sizes, bin counts, provenance
  training_targets_summary.json  caption -> target-pool sizes (no tensors)

Usage (local):
  .venv/bin/python scripts/design_corpus.py \
      --corpus results/design_raw --heldout vendor/paradee/training/data/heldout_200.jsonl \
      --out results/design/data
On Modal:
  python scripts/design_corpus.py --corpus /data/corpus/kokoro28 \
      --heldout /app/vendor/paradee/training/data/heldout_200.jsonl --out /data/runs/design/data
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in ("/app/src", str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from paradee_voice import design as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "results/design_raw"))
    ap.add_argument("--heldout", default=str(ROOT / "vendor/paradee/training/data/heldout_200.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/design/data"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rf, rd, split, held = D.load_reference_assets(args.corpus, args.heldout)
    profiles = D.build_voice_profiles(rf, rd, split, held)
    rows, stats = D.build_description_corpus(profiles, split)
    train_examples = D.build_training_targets(rows, profiles)
    combo_rows = D.generate_combo_captions(profiles, split["train"])

    # corpus stats additions
    attr_counts = {a: Counter(p["labels"][a] for p in profiles.values()) for a in D.ATTRIBUTES}
    stats["attribute_label_counts"] = {a: dict(c) for a, c in attr_counts.items()}
    stats["n_train_examples_real"] = len(train_examples)
    stats["n_combo_captions"] = len(combo_rows)
    stats["n_combo_unique_texts"] = len({r["text"] for r in combo_rows})
    stats["n_train_examples"] = len(train_examples) + len(combo_rows)
    stats["train_target_pool_voices"] = {ex["text"][:60]: len(ex["voices"]) for ex in train_examples[:5]}
    combo_pool_sizes = [len(r["target_weights"]) for r in combo_rows]
    stats["combo_target_voice_pool_sizes"] = {"min": int(min(combo_pool_sizes)), "max": int(max(combo_pool_sizes)),
                                              "mean": float(np.mean(combo_pool_sizes))}
    stats["combo_metadata"] = {
        "n_grid_combinations": int(2 * 2 * 3 ** 5),
        "n_realised_by_train_voices": len({tuple(p["labels"][a] for a in D.ATTRIBUTES) for p in profiles.values() if p["split"] == "train"}),
        "templates_per_combo": 3,
        "families_used": D.TRAIN_FAMILIES,
        "target": "soft attribute-match weights over training speakers only (see design.py::combo_target_weights)",
        "note": "Synthetic attribute-grid captions cover combinations not realised by a training speaker. They are generated from attribute labels, not from audio or from dev/test speakers, and are clearly marked synthetic_combo=true.",
    }
    stats["splits"]["dev"] = {**stats["splits"]["dev"], "n_unique_captions": len({r["text"] for r in rows if r["split"] == "dev"})}
    stats["splits"]["test"] = {**stats["splits"]["test"], "n_unique_captions": len({r["text"] for r in rows if r["split"] == "test"})}
    stats["n_heldout_unique_captions"] = len({r["text"] for r in rows if r["split"] in ("train_heldout", "dev", "test")})
    stats["caption_length_chars"] = {
        "min": int(min(len(r["text"]) for r in rows)),
        "max": int(max(len(r["text"]) for r in rows)),
        "mean": float(np.mean([len(r["text"]) for r in rows])),
    }

    # voices.json (without bulky tensors)
    voices_out = {}
    for v, p in sorted(profiles.items()):
        voices_out[v] = {
            "voice": v, "split": p["split"], "gender": p["gender"], "accent": p["accent"],
            "labels": p["labels"],
            "values": {k: float(val) for k, val in p["values"].items()},
            "ecapa_mean": [float(x) for x in p["ecapa_mean"]],
            "rich_mean": [float(x) for x in p["rich_mean"]],
            "descriptors_mean": [float(x) for x in p["descriptors_mean"]],
            "refs": p["refs"],
        }
    D.save_json(out / "voices.json", {
        "schema": "paradee-voice/design-voices/v1",
        "thresholds": D.THRESHOLDS,
        "attribute_measurement": D.ATTRIBUTE_MEASUREMENT,
        "notes": [
            "gender and accent come from Kokoro voice IDs; accent is not acoustically verified",
            "descriptions are synthetic template captions, not human-authored ground truth",
            "no age, personality, emotion, breathiness or clarity claims are made",
        ],
        "voices": voices_out,
    })
    with open(out / "descriptions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=D._json_default) + "\n")
    # training target summary (caption text -> voices / pool size)
    tsum = [{"text": ex["text"], "voices": ex["voices"], "n_ref_targets": int(len(ex["rich"])),
             "n_voices": len(ex["voices"]), "family": ex["family"], "variant": ex["variant"],
             "asserted": ex["asserted"]} for ex in train_examples]
    D.save_json(out / "training_targets.json", tsum)
    with open(out / "combo_captions.jsonl", "w", encoding="utf-8") as f:
        for r in combo_rows:
            f.write(json.dumps(r, ensure_ascii=False, default=D._json_default) + "\n")
    D.save_json(out / "corpus_stats.json", stats)

    print(f"wrote {len(rows)} captions for {len(profiles)} voices -> {out}")
    print(json.dumps({k: stats[k] for k in
                      ["n_voices", "n_rows", "n_captions_total", "train_unique_captions",
                       "train_pool_sizes", "n_train_examples_real", "n_combo_captions",
                       "n_train_examples", "combo_target_voice_pool_sizes", "caption_length_chars"]}, indent=1))
    print("splits:", {k: v["n_rows"] for k, v in stats["splits"].items()})
    print("attr counts:", json.dumps(stats["attribute_label_counts"]))


if __name__ == "__main__":
    main()
