#!/usr/bin/env python3
"""Evaluate open-supertonic2 zero-shot cloning on the LCV test harness (encoders only)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import soundfile as sf, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/runs/eval_supertonic")
    ap.add_argument("--lcv-limit", type=int, default=60)
    ap.add_argument("--lcv-targets", type=int, default=5)
    ap.add_argument("--refs-dir", default="/tmp/supertonic_refs")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--real-speakers", default="3752,2803,2086,251")
    ap.add_argument("--real-targets", type=int, default=5)
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    # avoid torchcodec dependency: torchaudio.load monkeypatched to soundfile
    import torchaudio
    def _load(path, *a, **k):
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim == 1: x = x[:, None]
        return torch.from_numpy(x.T.copy()), sr
    torchaudio.load = _load
    from open_supertonic_tts import OpenSupertonicTTS
    out = Path(a.out); refs = Path(a.refs_dir); refs.mkdir(parents=True, exist_ok=True)
    hp = Path("/data/runs/real_speaker_probe/data/heldout_targets.jsonl")
    held = [json.loads(l) for l in open(hp)]
    texts = [r["text"] for r in held][: a.lcv_targets]
    sp = Path("/data/runs/lcv/selection.json")
    sel = json.load(open(sp)); rows = sel["rows"]["test"][: a.lcv_limit]
    lcv_refs = []
    for r in rows:
        p = refs / "lcv" / f"{r['id']}.wav"; p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            raw = hf_hub_download(repo_id="RPGForgeAI/librivox-character-voices", repo_type="dataset", filename=r["file_name"], local_dir=str(refs / "_hf"))
            x, sr = sf.read(raw, dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            if sr != 24000:
                import librosa; x = librosa.resample(x, orig_sr=sr, target_sr=24000)
            sf.write(p, x[: int(6.0 * 24000)], 24000, subtype="PCM_16")
        lcv_refs.append((r["id"], str(p)))
    real_refs = []
    if not a.no_real:
        for sp in [x.strip() for x in a.real_speakers.split(",") if x.strip()]:
            for pth in [Path(f"/data/runs/real_speaker_probe/data/refs/{sp}/ref_main.wav"), Path(f"/data/runs/real_extra/{sp}/ref_main.wav")]:
                if pth.exists(): real_refs.append((sp, str(pth))); break
    print("loading supertonic...", flush=True); t0 = time.time()
    tts = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch", device=a.device)
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    for vi, (cid, refp) in enumerate(lcv_refs):
        d = out / "lcv" / cid; d.mkdir(parents=True, exist_ok=True)
        todo = [i for i in range(a.lcv_targets) if not (d / f"held_{i:03d}.wav").exists()]
        if not todo: continue
        t1 = time.time(); voice = tts.clone_voice(refp)
        for i in todo:
            wav = tts.synthesize(texts[i], voice=voice, lang="en", seed=a.seed + i)
            if isinstance(wav, torch.Tensor): wav = wav.detach().cpu().numpy()
            wav = wav.squeeze()
            sf.write(d / f"held_{i:03d}.wav", wav, tts.sample_rate)
        print(f"lcv {vi+1}/{len(lcv_refs)} {cid} ({time.time()-t1:.1f}s)", flush=True)
    for si, (sp, refp) in enumerate(real_refs):
        d = out / "real" / sp; d.mkdir(parents=True, exist_ok=True)
        todo = [i for i in range(a.real_targets) if not (d / f"held_{i:03d}.wav").exists()]
        if not todo: continue
        voice = tts.clone_voice(refp)
        for i in todo:
            wav = tts.synthesize(texts[i], voice=voice, lang="en", seed=a.seed + i)
            if isinstance(wav, torch.Tensor): wav = wav.detach().cpu().numpy()
            sf.write(d / f"held_{i:03d}.wav", wav.squeeze(), tts.sample_rate)
        print(f"real {si+1}/{len(real_refs)} {sp}", flush=True)
    print("done", out, flush=True)

if __name__ == "__main__":
    main()
