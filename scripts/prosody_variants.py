#!/usr/bin/env python3
"""Render v2 artifact-diagnosis variants: base, base-speed, safe WORLD, DIO, no-WORLD, aggressive, old v2."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from prosody_render import ProsodyRuntime, parse_text, analyze_f0
from control_render import measure_audio
from paradee_voice.eval_metrics import hnr_diagnostic, estimate_f0_curve, summarize_f0

CASES = [
 ("e_design_old","design","A deep, gravelly old man with a slow, storybook narrator's cadence.","Long ago, before the city lights, the river remembered every name. But tonight, the river is *silent*. Do you hear it?",None),
 ("e_design_sg","design","A cheerful, playful woman in her late twenties with a light Singaporean accent, speaking quickly and warmly.","Eh, come lah, sit down first! You think I ordered all this for myself meh? Come, come, *eat first*, talk later.",None),
 ("e_dir_serious","direction","Speak slowly with a restrained, serious tone.","We need to talk. Not tomorrow, not next week, *tonight*.","af_heart"),
 ("e_dir_whisper","direction","Speak in a calm, intimate whisper.","Don't worry. I'm here. Take your time... I'm not going *anywhere*.","af_heart"),
 ("e_design_warm","design","A warm, thoughtful young woman with a clear voice and a calm, reflective delivery.","Did you really think I would forget? Of course I came back, and I brought *everyone* with me!",None),
]
OUT = ROOT / "results/variant_probe"; OUT.mkdir(parents=True, exist_ok=True)
rt = ProsodyRuntime(); rows = []
for cid, mode, ins, text, voice in CASES:
    clean, words, em, _ = parse_text(text)
    d = OUT / cid; d.mkdir(parents=True, exist_ok=True)
    c = rt.predict(ins, clean, mode); v = c["voice"] if mode == "design" else (voice or "af_heart")
    y_base = np.asarray(rt.tts.speak(clean, voice=v, speed=1.0), dtype=np.float32)
    safe_no = rt.render(text, ins, str(d/"safe_no_world.wav"), mode, voice, safe=True, use_world=False)
    spd = float(safe_no["chosen"]["speed"])
    y_speed = np.asarray(rt.tts.speak(clean, voice=v, speed=float(np.clip(spd, 0.8, 1.2))), dtype=np.float32)
    info_h = rt.render(text, ins, str(d/"safe_harvest.wav"), mode, voice, safe=True, use_world=True, engine="harvest")
    info_d = rt.render(text, ins, str(d/"safe_dio.wav"), mode, voice, safe=True, use_world=True, engine="dio")
    info_u = rt.render(text, ins, str(d/"aggressive_harvest_nostretch.wav"), mode, voice, safe=False, use_world=True, engine="harvest")
    info_p = rt.render(text, ins, str(d/"safe_praat.wav"), mode, voice, safe=True, use_world=True, engine="praat")
    old = ROOT / "samples/compact_control_v2" / mode / f"ours_{cid}.wav"
    if old.exists(): sf.write(d/"v2_old.wav", sf.read(old, dtype="float32")[0], 24000)
    sf.write(d/"base.wav", y_base, 24000); sf.write(d/"base_speed.wav", y_speed, 24000)
    for name in ["base","base_speed","safe_no_world","safe_praat","safe_harvest","safe_dio","aggressive_harvest_nostretch"] + (["v2_old"] if old.exists() else []):
        p = d/f"{name}.wav"; x, sr = sf.read(p, dtype="float32")
        hn = hnr_diagnostic(x); f0c = estimate_f0_curve(x); fs = summarize_f0(f0c)
        rows.append({"case": cid, "variant": name, "f0_std": round(float(fs.get("f0_std_hz", fs.get("f0_std", 0))),1), "hnr_2_4k": round(float(hn.get("hnr_2_4khz_db", 0)),2), "dur": round(len(x)/sr,2)})
        print(cid, name, "HNR", round(float(hn.get("hnr_2_4khz_db",0)),2), "dur", round(len(x)/sr,2), flush=True)
json.dump(rows, open("results/variant_probe/hnr.json","w"), indent=1)
print("done", len(rows))
