#!/usr/bin/env python3
"""Generate the matched multi-speaker Kokoro-82M pilot corpus for Paradee Voice.

Pilot corpus (Phase-1a):
  - 28 English Kokoro voices, speaker-disjoint 20 train / 4 dev / 4 test.
  - 20 fixed dev/test target sentences (from upstream heldout_200, unseen by
    the upstream student as well as by this pilot) and 20 fixed reference-pool
    sentences.
  - Train: 120 unique target sentences per train voice, disjoint from all
    reference and eval text; 5 reference clips per voice.
  - Every row comes from ONE Kokoro forward pass (matched teacher provenance):
    ids, dur, pred_dur, d, t_en, F0, N, audio. Audio is rendered with the
    harmonic-source STFT on CPU (Paradee's `cpu_source_stft` trick) and a fixed
    per-utterance seed, so it is deterministic and close to the CPU-canonical
    target used to train upstream Paradee 1.3.

Provenance/licence: prompt text is from upstream's WikiText-103 derived lists
(CC BY-SA 3.0 / GFDL) and upstream heldout_200. This pilot is RESEARCH-ONLY;
release models must use public-domain/CC0 prompts (see docs/LICENSING.md).

Output:
  /data/corpus/kokoro28/meta.json
  /data/corpus/kokoro28/voices/{voice}.pt   refs + targets for one voice
  /data/corpus/kokoro28/refs/{voice}/*.wav
Run on a GPU via Modal (`--stage gen_corpus`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/app") if Path("/app/scripts").exists() else Path(__file__).resolve().parents[1]

ALL_VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]
TRAIN_VOICES = [
    "af_alloy", "af_aoede", "af_heart", "af_jessica", "af_kore", "af_nova",
    "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_liam", "am_michael", "am_onyx", "am_santa",
    "bf_alice", "bf_lily", "bm_daniel", "bm_lewis",
]
DEV_VOICES = ["af_nicole", "am_fenrir", "bf_isabella", "bm_fable"]
TEST_VOICES = ["af_bella", "am_puck", "bf_emma", "bm_george"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cpu_source_stft(decoder):
    """Same device-canonical trick as upstream training/scripts/common.py."""
    g = decoder.generator
    st = g.stft
    orig = type(st).transform

    def transform(x):
        mag, ph = orig(st, x.cpu())
        return mag.to(x.device), ph.to(x.device)

    st.transform = transform
    return decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/corpus/kokoro28")
    ap.add_argument("--voices", default="")
    ap.add_argument("--train-per-voice", type=int, default=120)
    ap.add_argument("--eval-per-voice", type=int, default=20)
    ap.add_argument("--refs-per-voice", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "voices").mkdir(parents=True, exist_ok=True)
    (out / "refs").mkdir(parents=True, exist_ok=True)

    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KPipeline
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import kokoro_run

    dev = torch.device(args.device)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval()
    cpu_source_stft(km.decoder)

    # ---------------- text pools
    upstream = Path("/app/vendor/paradee/training/data")
    held = [json.loads(l) for l in open(upstream / "heldout_200.jsonl", encoding="utf-8")]
    wiki = json.load(open(upstream / "wikitext_sents.json", encoding="utf-8"))
    held_texts = {r["text"] for r in held}
    # eval targets: heldout 0..19 (same text read by all 8 dev/test voices)
    eval_rows = held[: args.eval_per_voice]
    # reference pool: heldout 40..199 with 45..190 phonemes, 8..24 words
    ref_cands = [r for r in held[40:] if 8 <= len(r["text"].split()) <= 24 and 45 <= len(r["phonemes"]) <= 190]
    # deterministically trim to 40 candidates, spread across the range
    ref_cands = ref_cands[:40]
    # train target pool: wikitext sentences not in heldout, reasonable length; G2P now
    rng = random.Random(20261215)
    wiki_pool = [s for s in wiki if s not in held_texts]
    rng.shuffle(wiki_pool)
    # over-sample so we can drop bad/long ones
    n_needed = len(TRAIN_VOICES) * args.train_per_voice
    train_texts, train_ps = [], []
    seen8 = set()
    for r in eval_rows + ref_cands:
        w = r["text"].lower().split()
        seen8 |= {tuple(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
    for text in wiki_pool:
        if len(train_texts) >= n_needed:
            break
        if not (5 <= len(text.split()) <= 30):
            continue
        try:
            ps, _ = pipe.g2p(text)
        except Exception:
            continue
        if not ps or len(ps) > 340 or len(ps) < 20:
            continue
        # cheap 8-gram decontamination against eval/ref texts
        words = text.lower().split()
        grams = {tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7))}
        if grams & seen8:
            continue
        seen8 |= grams
        train_texts.append(text); train_ps.append(ps)
    assert len(train_texts) >= n_needed, (len(train_texts), n_needed)
    # assign 120 unique target sentences per train voice
    train_assign = {}
    for vi, v in enumerate(TRAIN_VOICES):
        lo = vi * args.train_per_voice
        train_assign[v] = [(train_texts[i], train_ps[i]) for i in range(lo, lo + args.train_per_voice)]
    # assign references: rotate through ref candidate pool so voices have varied ref content
    ref_assign = {}
    for vi, v in enumerate(ALL_VOICES):
        refs = [ref_cands[(vi * 3 + j) % len(ref_cands)] for j in range(args.refs_per_voice)]
        ref_assign[v] = refs

    split = {}
    for v in TRAIN_VOICES: split[v] = "train"
    for v in DEV_VOICES: split[v] = "dev"
    for v in TEST_VOICES: split[v] = "test"

    # ---------------- voicepacks
    packs = {}
    for v in ALL_VOICES:
        p = hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt")
        packs[v] = torch.load(p, map_location="cpu", weights_only=True).float()

    def render(ps, voice, seed):
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32 - 1))
        r = kokoro_run(km, ps, packs[voice], device=dev)
        audio = r["audio"].astype(np.float32)
        au16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        return {
            "ids": r["ids"].long(),
            "dur": r["dur"].float(),
            "pred_dur": r["pred_dur"].long(),
            "d": r["d"].float().half(),
            "t_en": r["t_en"].float().half(),
            "F0": r["F0"].float(),
            "N": r["N"].float(),
            "audio": torch.from_numpy(au16),
            "audio_fp": audio,
        }

    voices = args.voices.split(",") if args.voices else ALL_VOICES
    meta_path = out / "meta.json"
    if args.force:
        for v in voices:
            p = out / "voices" / f"{v}.pt"
            if p.exists():
                p.unlink()
    for vi, v in enumerate(voices):
        vp = out / "voices" / f"{v}.pt"
        if vp.exists() and not args.force:
            print(f"[skip] {v} exists", flush=True)
            continue
        t0 = time.time()
        refs = []
        for j, r in enumerate(ref_assign[v]):
            seed = 100000 + ALL_VOICES.index(v) * 100 + j
            out_r = render(r["phonemes"], v, seed)
            dur_s = len(out_r["audio"]) / 24000
            refs.append({
                "ref_id": f"{v}_ref{j}", "text": r["text"], "ps": r["phonemes"],
                "seed": seed, "duration_s": round(dur_s, 3),
                "audio": out_r["audio"],
            })
        targets = []
        if split[v] == "train":
            items = train_assign[v]
            tag = "train"
        else:
            items = [(r["text"], r["phonemes"]) for r in eval_rows]
            tag = split[v]
        for j, (text, ps) in enumerate(items):
            seed = 200000 + ALL_VOICES.index(v) * 1000 + j
            out_t = render(ps, v, seed)
            dur_s = len(out_t["audio"]) / 24000
            targets.append({
                "target_id": f"{v}_{tag}_{j:03d}", "text": text, "ps": ps,
                "voice": v, "split": tag, "seed": seed, "duration_s": round(dur_s, 3),
                **{k: v_ for k, v_ in out_t.items() if k != "audio_fp"},
            })
        # save refs as WAV + metadata; target audio stays in the voice .pt
        rdir = out / "refs" / v
        rdir.mkdir(parents=True, exist_ok=True)
        import soundfile as sf
        for j, r in enumerate(refs):
            sf.write(rdir / f"ref_{j}.wav", r["audio"].numpy(), 24000, subtype="PCM_16")
        row = {"voice": v, "split": split[v], "refs": refs, "targets": targets,
               "ref_dir": str(rdir), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = vp.with_suffix(".pt.tmp")
        torch.save(row, tmp)
        os.replace(tmp, vp)
        tot = sum(t["duration_s"] for t in targets) + sum(r["duration_s"] for r in refs)
        print(f"[{vi + 1}/{len(voices)}] {v:12s} {split[v]:5s} refs={len(refs)} targets={len(targets)} "
              f"audio={tot / 60:.1f} min  {time.time() - t0:.1f}s", flush=True)
        vol_commit = os.environ.get("PV_COMMIT")
        if vol_commit:
            pass

    if not args.voices:
        # write manifest only when all voices exist
        ok = all((out / "voices" / f"{v}.pt").exists() for v in ALL_VOICES)
        meta = {
            "schema": "paradee-voice/kokoro28-pilot-corpus/v1",
            "teacher": "hexgrad/Kokoro-82M",
            "sample_rate": 24000,
            "voices": ALL_VOICES, "splits": {"train": TRAIN_VOICES, "dev": DEV_VOICES, "test": TEST_VOICES},
            "train_per_voice": args.train_per_voice, "eval_per_voice": args.eval_per_voice,
            "refs_per_voice": args.refs_per_voice,
            "eval_texts": [r["text"] for r in eval_rows],
            "ref_texts": [r["text"] for r in ref_cands],
            "provenance": "upstream WikiText-103-derived prompts + heldout_200; research-only pilot",
            "audio_canonical": "GPU render with CPU harmonic-source STFT (cpu_source_stft), fixed per-utterance seed",
            "complete": ok,
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"meta: {meta_path} complete={ok}", flush=True)


if __name__ == "__main__":
    main()
