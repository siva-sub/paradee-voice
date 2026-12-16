#!/usr/bin/env python3
"""Correct the pilot split so dev/test are genuinely unseen by the base model.

The initial split (from the data review) accidentally placed three of Paradee
1.3's own English voices (bf_isabella, am_puck, bm_fable) in dev/test. That is
not a valid unseen-speaker test for a model initialised from 1.3. This script
keeps the base voices in TRAIN and moves only truly unseen voices to dev/test:

  train (20): af_heart, af_alloy, af_aoede, af_jessica, af_kore, af_nova,
              af_river, af_sarah, af_sky, am_adam, am_echo, am_eric, am_liam,
              am_onyx, am_santa, am_puck, bf_isabella, bf_lily, bm_daniel,
              bm_fable
  dev   (4):  af_nicole, am_michael, bf_alice, bm_lewis
  test  (4):  af_bella, am_fenrir, bf_emma, bm_george

Data changes:
  - base voices moved to train get 120 fresh wiki targets (their old 20 eval
    targets are discarded to avoid the shared eval sentences entering train);
  - old-train voices moved to dev/test get the same 20 heldout-200 eval
    sentences as the other dev/test voices (replacing their old train targets);
  - all dev/test voices therefore read the same 20 heldout sentences, with
    references from a disjoint heldout pool;
  - original voice files are backed up under voices_v1/ before modification.

Run on a GPU: python scripts/revise_split.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

TRAIN = ["af_heart", "af_alloy", "af_aoede", "af_jessica", "af_kore", "af_nova", "af_river",
         "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_liam", "am_onyx",
         "am_santa", "am_puck", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable"]
DEV = ["af_nicole", "am_michael", "bf_alice", "bm_lewis"]
TEST = ["af_bella", "am_fenrir", "bf_emma", "bm_george"]
BASE_13 = {"af_heart", "bf_isabella", "am_puck", "bm_fable"}
NEW_TRAIN_BASE = ["am_puck", "bf_isabella", "bm_fable"]   # old dev/test, now train
OLD_TRAIN_NEW_EVAL = ["am_fenrir", "am_michael", "bf_alice", "bm_lewis"]


def cpu_source_stft(decoder):
    g = decoder.generator; st = g.stft; orig = type(st).transform
    def transform(x):
        mag, ph = orig(st, x.cpu()); return mag.to(x.device), ph.to(x.device)
    st.transform = transform
    return decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/kokoro28")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    import torch
    from kokoro import KPipeline
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import kokoro_run

    assert len(TRAIN) == 20 and len(DEV) == 4 and len(TEST) == 4 and len(set(TRAIN + DEV + TEST)) == 28
    assert BASE_13 <= set(TRAIN)
    backup = corpus / "voices_v1"; backup.mkdir(exist_ok=True)
    for v in sorted(set(TRAIN + DEV + TEST)):
        src = corpus / "voices" / f"{v}.pt"; dst = backup / f"{v}.pt"
        if src.exists() and not dst.exists():
            torch.save(torch.load(src, map_location="cpu", weights_only=False), dst)

    # Existing text usage; exclude all so new train targets cannot collide.
    rows = {}
    used_texts = set()
    for v in sorted(set(TRAIN + DEV + TEST)):
        r = torch.load(corpus / "voices" / f"{v}.pt", map_location="cpu", weights_only=False)
        rows[v] = r
        used_texts |= {t["text"] for t in r["targets"]}
        used_texts |= {x["text"] for x in r["refs"]}
    upstream = Path("/app/vendor/paradee/training/data")
    held = [json.loads(l) for l in open(upstream / "heldout_200.jsonl", encoding="utf-8")]
    eval_rows = held[:20]
    ref_texts = [x["text"] for v in TRAIN + DEV + TEST for x in rows[v]["refs"]]
    eval_texts = [r["text"] for r in eval_rows]
    used_texts |= set(eval_texts) | set(ref_texts)

    # Build fresh train targets for the three base voices moved to train.
    wiki = json.load(open(upstream / "wikitext_sents.json", encoding="utf-8"))
    held_texts = {r["text"] for r in held}
    rng = random.Random(20261215)
    wiki_pool = [s for s in wiki if s not in held_texts]
    rng.shuffle(wiki_pool)
    need = 120 * len(NEW_TRAIN_BASE)
    fresh = []
    seen8 = set()
    for r in eval_rows + [{"text": t} for t in ref_texts]:
        w = r["text"].lower().split(); seen8 |= {tuple(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
    for text in wiki_pool:
        if len(fresh) >= need:
            break
        if text in used_texts or not (5 <= len(text.split()) <= 30):
            continue
        try:
            ps, _ = (None, None)
            # use pipe.g2p only after pipe is loaded below; do a light filter first
        except Exception:
            continue
        w = text.lower().split(); g = {tuple(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
        if g & seen8:
            continue
        fresh.append(text); seen8 |= g
    # G2P + length filter using the teacher pipeline
    dev = torch.device(args.device)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval(); cpu_source_stft(km.decoder)
    good = []
    for text in fresh:
        try:
            ps, _ = pipe.g2p(text)
        except Exception:
            continue
        if ps and 20 <= len(ps) <= 340:
            good.append((text, ps))
        if len(good) >= need:
            break
    assert len(good) >= need, (len(good), need)
    packs = {v: torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt"), map_location="cpu", weights_only=True).float()
             for v in sorted(set(NEW_TRAIN_BASE + OLD_TRAIN_NEW_EVAL))}

    def render(ps, voice, seed):
        torch.manual_seed(seed)
        o = kokoro_run(km, ps, packs[voice], device=dev)
        au = np.clip(o["audio"], -1, 1)
        return {"ids": o["ids"].long(), "dur": o["dur"].float(), "pred_dur": o["pred_dur"].long(),
                "d": o["d"].float().half(), "t_en": o["t_en"].float().half(),
                "F0": o["F0"].float(), "N": o["N"].float(),
                "audio": torch.from_numpy((au * 32767).astype(np.int16)),
                "duration_s": round(len(au) / 24000, 3)}

    # 1) base voices moved to train: replace old eval targets with 120 fresh targets
    for bi, v in enumerate(NEW_TRAIN_BASE):
        rows[v]["split"] = "train"
        items = good[bi * 120:(bi + 1) * 120]
        new = []
        for j, (text, ps) in enumerate(items):
            seed = 700000 + bi * 1000 + j
            o = render(ps, v, seed)
            new.append({"target_id": f"{v}_train_{j:03d}", "text": text, "ps": ps, "voice": v,
                        "split": "train", "seed": seed, **o})
        rows[v]["targets"] = new
        print(f"train base {v}: 120 new targets ({sum(x['duration_s'] for x in new)/60:.1f} min)", flush=True)

    # 2) old-train voices moved to dev/test: replace with the 20 common heldout eval rows
    for vi, v in enumerate(OLD_TRAIN_NEW_EVAL):
        sp = "dev" if v in DEV else "test"
        rows[v]["split"] = sp
        new = []
        for j, r in enumerate(eval_rows):
            seed = 800000 + vi * 1000 + j
            o = render(r["phonemes"], v, seed)
            new.append({"target_id": f"{v}_{sp}_{j:03d}", "text": r["text"], "ps": r["phonemes"],
                        "voice": v, "split": sp, "seed": seed, **o})
        rows[v]["targets"] = new
        print(f"eval {sp} {v}: 20 common heldout targets", flush=True)

    # 3) unchanged eval voices: keep their 20 heldout targets, retag split
    for v in DEV + TEST:
        sp = "dev" if v in DEV else "test"
        rows[v]["split"] = sp
        for t in rows[v]["targets"]:
            t["split"] = sp

    for v in TRAIN:
        rows[v]["split"] = "train"
        for t in rows[v]["targets"]:
            t["split"] = "train"
        torch.save(rows[v], corpus / "voices" / f"{v}.pt")

    meta = json.load(open(corpus / "meta.json", encoding="utf-8"))
    meta["splits"] = {"train": TRAIN, "dev": DEV, "test": TEST}
    meta["split_revision"] = "v2 (base-1.3 voices moved to train; only unseen voices in dev/test)"
    meta["eval_texts"] = eval_texts
    meta["v1_splits"] = {
        "train": ["af_alloy", "af_aoede", "af_heart", "af_jessica", "af_kore", "af_nova", "af_river",
                  "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_liam", "am_michael",
                  "am_onyx", "am_santa", "bf_alice", "bf_lily", "bm_daniel", "bm_lewis"],
        "dev": ["af_nicole", "am_fenrir", "bf_isabella", "bm_fable"],
        "test": ["af_bella", "am_puck", "bf_emma", "bm_george"]}
    meta["split_v2_note"] = ("Initial v1 split accidentally held out base-1.3 voices (bf_isabella, am_puck, bm_fable) in dev/test; "
                              "v2 keeps them in train and uses only truly unseen voices in dev/test. Voice files backed up in voices_v1/.")
    (corpus / "meta_v2.json").write_text(json.dumps(meta, indent=2))
    (corpus / "meta.json").write_text(json.dumps(meta, indent=2))
    (corpus / "split_v2.json").write_text(json.dumps({"train": TRAIN, "dev": DEV, "test": TEST}, indent=2))
    print("split revised; meta.json updated", flush=True)


if __name__ == "__main__":
    main()
