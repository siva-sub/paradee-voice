#!/usr/bin/env python3
"""Generate evaluation audio with Kyutai Pocket TTS small models on our harness.

LCV: first 60 test readers (same order as eval_lcv_base_prep60); reference =
first 6 s of the CC0 clip; 5 heldout probe sentences.
Real: 6 LibriTTS-R speakers + 251/6345 + user 'siva' (private; never published);
20 heldout sentences.
Outputs: <out>/lcv/<id>/held_XXX.wav, <out>/real/<speaker>/held_XXX.wav
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="english_2026-10")
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--lcv-limit", type=int, default=60)
    ap.add_argument("--lcv-targets", type=int, default=5)
    ap.add_argument("--refs-dir", default="/tmp/pocket_eval/refs")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--real-speakers", default="3752,2803,2086,251")
    ap.add_argument("--real-targets", type=int, default=5)
    ap.add_argument("--config", default="", help="local Pocket TTS model config YAML (for our fine-tuned weights)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    name = args.name or args.model.replace("english_", "").replace("_2026-10", "")
    out = Path(args.out or f"/tmp/pocket_eval/{name}")
    refs = Path(args.refs_dir)
    hp = Path("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")
    if not hp.exists(): hp = Path("results/real_speaker_probe/data/heldout_targets.jsonl")
    held = [json.loads(l) for l in open(hp)]
    texts = [r["text"] for r in held]
    from pocket_tts import TTSModel
    from huggingface_hub import hf_hub_download
    # LCV test refs (first 6 s of the CC0 clip = prepared ref_0)
    sp = Path("/data/runs/lcv/selection.json")
    if not sp.exists(): sp = Path("results/lcv/selection.json")
    sel = json.load(open(sp))
    rows = sel["rows"]["test"][: args.lcv_limit]
    (refs / "lcv").mkdir(parents=True, exist_ok=True)
    lcv_refs = {}
    for r in rows:
        p = refs / "lcv" / f"{r['id']}.wav"
        if not p.exists():
            raw = hf_hub_download(repo_id="RPGForgeAI/librivox-character-voices", repo_type="dataset", filename=r["file_name"], local_dir=str(refs / "_hf"))
            x, sr = sf.read(raw, dtype="float32")
            if sr != 24000:
                import librosa; x = librosa.resample(x, orig_sr=sr, target_sr=24000)
            sf.write(p, x[: int(6.0 * 24000)], 24000, subtype="PCM_16")
        lcv_refs[r["id"]] = str(p)
    # real speakers
    real_refs = {}
    for s in [x.strip() for x in args.real_speakers.split(",") if x.strip()]:
        for p in [Path(f"/data/runs/real_speaker_probe/data/refs/{s}/ref_main.wav"), Path(f"results/real_speaker_probe/data/refs/{s}/ref_main.wav"), Path(f"/data/runs/real_extra/{s}/ref_main.wav"), Path(f"results/real_extra/{s}/ref_main.wav")]:
            if p.exists(): real_refs[s] = str(p); break
    print("model", args.model, "name", name, "lcv", len(lcv_refs), "real", len(real_refs), "out", out, flush=True)
    t0 = time.time()
    model = TTSModel.load_model(config=args.config) if args.config else TTSModel.load_model(language=args.model)
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    # LCV
    for vi, (cid, refp) in enumerate(lcv_refs.items()):
        d = out / "lcv" / cid; d.mkdir(parents=True, exist_ok=True)
        todo = [i for i in range(args.lcv_targets) if not (d / f"held_{i:03d}.wav").exists()]
        if not todo: continue
        t1 = time.time(); st = model.get_state_for_audio_prompt(refp)
        for i in todo:
            torch.manual_seed(args.seed + i)
            a = model.generate_audio(st, texts[i], copy_state=True)
            y = a.detach().cpu().numpy().squeeze()
            sf.write(d / f"held_{i:03d}.wav", y, model.sample_rate)
        print(f"lcv {vi+1}/{len(lcv_refs)} {cid} ({time.time()-t1:.1f}s)", flush=True)
    # real
    if not args.no_real:
        for si, (sp, refp) in enumerate(real_refs.items()):
            d = out / "real" / sp; d.mkdir(parents=True, exist_ok=True)
            todo = [i for i in range(args.real_targets) if not (d / f"held_{i:03d}.wav").exists()]
            if not todo: continue
            t1 = time.time(); st = model.get_state_for_audio_prompt(refp)
            for i in todo:
                torch.manual_seed(args.seed + i)
                a = model.generate_audio(st, texts[i], copy_state=True)
                y = a.detach().cpu().numpy().squeeze()
                sf.write(d / f"held_{i:03d}.wav", y, model.sample_rate)
            print(f"real {si+1}/{len(real_refs)} {sp} ({time.time()-t1:.1f}s)", flush=True)
    print("done", out, flush=True)

if __name__ == "__main__":
    main()
