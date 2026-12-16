#!/usr/bin/env python3
"""Ensure the four old-train voices moved to dev/test have the common 20 heldout eval targets."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

DEV = ["af_nicole", "am_michael", "bf_alice", "bm_lewis"]
TEST = ["af_bella", "am_fenrir", "bf_emma", "bm_george"]
FIX = ["am_fenrir", "am_michael", "bf_alice", "bm_lewis"]

def cpu_source_stft(decoder):
    g = decoder.generator; st = g.stft; orig = type(st).transform
    def transform(x):
        mag, ph = orig(st, x.cpu()); return mag.to(x.device), ph.to(x.device)
    st.transform = transform
    return decoder

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus", default="/data/corpus/kokoro28"); ap.add_argument("--device", default="cuda")
    args = ap.parse_args(); corpus = Path(args.corpus)
    from kokoro import KPipeline
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, "/app/src")
    from paradee_voice.probe_utils import kokoro_run
    held = [json.loads(l) for l in open("/app/vendor/paradee/training/data/heldout_200.jsonl", encoding="utf-8")][:20]
    dev = torch.device(args.device)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M"); km = pipe.model.eval(); cpu_source_stft(km.decoder)
    packs = {v: torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt"), map_location="cpu", weights_only=True).float() for v in FIX + DEV + TEST}
    for vi, v in enumerate(FIX):
        row = torch.load(corpus / "voices" / f"{v}.pt", map_location="cpu", weights_only=False)
        sp = "dev" if v in DEV else "test"
        targets = []
        for j, r in enumerate(held):
            seed = 800000 + vi * 1000 + j
            torch.manual_seed(seed)
            o = kokoro_run(km, r["phonemes"], packs[v], device=dev)
            au = np.clip(o["audio"], -1, 1)
            targets.append({"target_id": f"{v}_{sp}_{j:03d}", "text": r["text"], "ps": r["phonemes"],
                            "voice": v, "split": sp, "seed": seed,
                            "ids": o["ids"].long(), "dur": o["dur"].float(), "pred_dur": o["pred_dur"].long(),
                            "d": o["d"].float().half(), "t_en": o["t_en"].float().half(),
                            "F0": o["F0"].float(), "N": o["N"].float(),
                            "audio": torch.from_numpy((au * 32767).astype(np.int16)), "duration_s": round(len(au)/24000, 3)})
        row["targets"] = targets; row["split"] = sp
        torch.save(row, corpus / "voices" / f"{v}.pt")
        print(f"fixed {v} ({sp}): 20 common heldout targets", flush=True)
    # set split fields for all remaining voices
    for v in DEV + TEST:
        row = torch.load(corpus / "voices" / f"{v}.pt", map_location="cpu", weights_only=False)
        sp = "dev" if v in DEV else "test"
        row["split"] = sp
        for t in row["targets"]: t["split"] = sp
        torch.save(row, corpus / "voices" / f"{v}.pt")
    print("done", flush=True)

if __name__ == "__main__":
    main()
