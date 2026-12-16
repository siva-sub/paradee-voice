#!/usr/bin/env python3
"""Generate 20 synthetic blend speakers from TRAIN-only Kokoro voicepacks.

Voicepacks are linearly interpolated (`w1*pack1 + w2*pack2`, equivalent to
Kokoro's `load_voice("a,b")` averaging), then the same matched-forward-pass
pipeline as `gen_corpus.py` is used. Held-out dev/test voices are never used.

Purpose: speaker augmentation for the pilot. Twenty real train speakers are
below the 30-50 target; blends add 20 smooth intermediate identities and test
whether the reference->style mapping benefits from denser speaker coverage.
They are synthetic interpolation anchors, not real speakers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/app") if Path("/app/scripts").exists() else Path(__file__).resolve().parents[1]

# Pairs/triples drawn only from TRAIN voices (see canonical split)
TRAIN_VOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_jessica", "af_kore", "af_nova", "af_river",
    "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_liam", "am_onyx",
    "am_santa", "am_puck", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable",
]
BLENDS = [
    ("blend_00", ["af_heart", "af_sky"], [0.70, 0.30]),
    ("blend_01", ["af_heart", "af_sky"], [0.30, 0.70]),
    ("blend_02", ["af_sarah", "af_alloy"], [0.60, 0.40]),
    ("blend_03", ["af_kore", "af_nova"], [0.50, 0.50]),
    ("blend_04", ["af_aoede", "af_jessica"], [0.60, 0.40]),
    ("blend_05", ["af_river", "af_heart"], [0.40, 0.60]),
    ("blend_06", ["af_alloy", "af_nova"], [0.50, 0.50]),
    ("blend_07", ["af_sarah", "af_kore"], [0.30, 0.70]),
    ("blend_08", ["af_aoede", "af_sky"], [0.55, 0.45]),
    ("blend_09", ["af_jessica", "af_river"], [0.65, 0.35]),
    ("blend_10", ["am_puck", "am_santa"], [0.60, 0.40]),
    ("blend_11", ["am_puck", "am_santa"], [0.35, 0.65]),
    ("blend_12", ["am_echo", "am_adam"], [0.50, 0.50]),
    ("blend_13", ["am_eric", "am_liam"], [0.60, 0.40]),
    ("blend_14", ["am_onyx", "am_puck"], [0.50, 0.50]),
    ("blend_15", ["am_adam", "am_liam"], [0.40, 0.60]),
    ("blend_16", ["am_echo", "am_eric"], [0.45, 0.55]),
    ("blend_17", ["am_onyx", "am_santa"], [0.30, 0.70]),
    ("blend_18", ["bf_isabella", "bf_lily"], [0.50, 0.50]),
    ("blend_19", ["bm_daniel", "bm_fable"], [0.50, 0.50]),
]

def cpu_source_stft(decoder):
    g = decoder.generator; st = g.stft; orig = type(st).transform
    def transform(x):
        mag, ph = orig(st, x.cpu()); return mag.to(x.device), ph.to(x.device)
    st.transform = transform
    return decoder


def build_fresh_pool(pipe, held, corpus, n_needed):
    """Select wiki sentences unused by any existing corpus target/ref/eval text."""
    wiki = json.load(open(Path("/app/vendor/paradee/training/data/wikitext_sents.json"), encoding="utf-8"))
    held_texts = {r["text"] for r in held}
    used = set(held_texts)
    for vp in (corpus / "voices").glob("*.pt"):
        row = torch.load(vp, map_location="cpu", weights_only=False)
        used |= {t["text"] for t in row["targets"]}
        used |= {r["text"] for r in row["refs"]}
    rng = random.Random(20261215)
    pool = [s for s in wiki if s not in held_texts]
    rng.shuffle(pool)
    out, seen8 = [], set()
    for r in held[:20]:
        w = r["text"].lower().split(); seen8 |= {tuple(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
    for text in pool:
        if len(out) >= n_needed: break
        if text in used or not (5 <= len(text.split()) <= 30): continue
        w = text.lower().split(); g = {tuple(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
        if g & seen8: continue
        try: ps, _ = pipe.g2p(text)
        except Exception: continue
        if not ps or len(ps) > 340 or len(ps) < 20: continue
        seen8 |= g; out.append((text, ps))
    assert len(out) >= n_needed, (len(out), n_needed)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/corpus/kokoro28_blends")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-targets", type=int, default=120)
    ap.add_argument("--n-refs", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out); (out / "voices").mkdir(parents=True, exist_ok=True); (out / "refs").mkdir(parents=True, exist_ok=True)
    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KPipeline
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import kokoro_run

    dev = torch.device(args.device)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval(); cpu_source_stft(km.decoder)
    upstream = Path("/app/vendor/paradee/training/data")
    held = [json.loads(l) for l in open(upstream / "heldout_200.jsonl", encoding="utf-8")]
    ref_cands = [r for r in held[40:] if 8 <= len(r["text"].split()) <= 24 and 45 <= len(r["phonemes"]) <= 190][:40]
    # Fresh texts, disjoint from every existing target/ref/eval text.
    extra = build_fresh_pool(pipe, held, out, len(BLENDS) * args.n_targets)
    packs = {}
    for v in TRAIN_VOICES:
        p = hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt")
        packs[v] = torch.load(p, map_location="cpu", weights_only=True).float()
    blend_packs = {}
    for name, vs, ws in BLENDS:
        pk = sum(w * packs[v] for v, w in zip(vs, ws))
        blend_packs[name] = pk

    import soundfile as sf
    meta = {"schema": "paradee-voice/kokoro28-blends/v1", "teacher": "hexgrad/Kokoro-82M",
            "speakers": [], "blends": [{"name": n, "voices": v, "weights": w} for n, v, w in BLENDS],
            "note": "train-only synthetic blends; dev/test voices excluded"}
    for bi, (name, vs, ws) in enumerate(BLENDS):
        vp = out / "voices" / f"{name}.pt"
        if vp.exists():
            print(f"[skip] {name}", flush=True); meta["speakers"].append(name); continue
        t0 = time.time()
        refs = []
        for j in range(args.n_refs):
            r = ref_cands[(ALL_INDEX := (bi * 3 + j)) % len(ref_cands)]
            seed = 300000 + bi * 100 + j
            torch.manual_seed(seed)
            o = kokoro_run(km, r["phonemes"], blend_packs[name], device=dev)
            au16 = (np.clip(o["audio"], -1, 1) * 32767).astype(np.int16)
            refs.append({"ref_id": f"{name}_ref{j}", "text": r["text"], "ps": r["phonemes"],
                         "seed": seed, "duration_s": round(len(au16) / 24000, 3), "audio": torch.from_numpy(au16)})
            sf.write(out / "refs" / f"{name}_ref{j}.wav", au16, 24000, subtype="PCM_16")
            (out / "refs" / name).mkdir(exist_ok=True)
            sf.write(out / "refs" / name / f"ref_{j}.wav", au16, 24000, subtype="PCM_16")
        targets = []
        for j in range(args.n_targets):
            text, ps = extra[bi * args.n_targets + j]
            seed = 400000 + bi * 1000 + j
            torch.manual_seed(seed)
            o = kokoro_run(km, ps, blend_packs[name], device=dev)
            au16 = (np.clip(o["audio"], -1, 1) * 32767).astype(np.int16)
            targets.append({"target_id": f"{name}_train_{j:03d}", "text": text, "ps": ps,
                            "voice": name, "split": "train", "seed": seed,
                            "duration_s": round(len(au16) / 24000, 3),
                            "ids": o["ids"].long(), "dur": o["dur"].float(), "pred_dur": o["pred_dur"].long(),
                            "d": o["d"].float().half(), "t_en": o["t_en"].float().half(),
                            "F0": o["F0"].float(), "N": o["N"].float(), "audio": torch.from_numpy(au16)})
        torch.save({"voice": name, "split": "train", "refs": refs, "targets": targets,
                    "ref_dir": str(out / "refs" / name), "blend": {"voices": vs, "weights": ws}}, vp)
        meta["speakers"].append(name)
        print(f"[{bi+1}/{len(BLENDS)}] {name} {vs} {ws} refs={len(refs)} targets={len(targets)} {time.time()-t0:.1f}s", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
