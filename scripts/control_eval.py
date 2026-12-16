#!/usr/bin/env python3
"""Render and evaluate compact direction/design samples (ours vs base vs Breeze reference)."""
from __future__ import annotations
import json, re, shutil
from pathlib import Path
import numpy as np, soundfile as sf, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_render import ControlRuntime, measure_audio

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples/compact_control"
jobs = {}
for f in ["results/breeze/jobs_batch1.json", "results/breeze_ctrl_jobs.json"]:
    for j in json.load(open(f)): jobs[j["id"]] = j
data = json.load(open("results/control/dataset.json")); rows = {r["id"]: r for r in data["rows"]}
rt = ControlRuntime()
res = {"design": [], "direction": []}
# held-out design prompts (Breeze ctrl English)
ctrl_ids = [j for j in jobs if j.startswith("c_en_")]
for jid in ctrl_ids:
    j = jobs[jid]; r = rows[jid]
    ref = ROOT / "results/breeze/ctrl" / f"{jid}.wav"
    (OUT / "design").mkdir(parents=True, exist_ok=True)
    info = rt.render(j["text"], j["instruction"], str(OUT / "design" / f"ours_{jid}.wav"), mode="design")
    shutil.copy2(ref, OUT / "design" / f"breeze_{jid}.wav")
    # base neutral for comparison
    base = rt.tts.speak(j["text"], voice=info["voice"], speed=1.0)
    sf.write(OUT / "design" / f"base_{jid}.wav", base, 24000)
    bm = measure_audio(base, j["text"]); om = measure_audio(sf.read(OUT / "design" / f"ours_{jid}.wav")[0], j["text"])
    res["design"].append({"id": jid, "instruction": j["instruction"], "text": j["text"], "voice": info["voice"], "target": {"pitch_delta": r["pitch_delta"], "rate": r["rate"], "energy_offset": r["energy_offset"], "whisper": r["whisper"]}, "chosen": info, "base_meas": bm, "ours_meas": om, "breeze_meas": {k: r[k] for k in ["f0_med", "rate", "rms_db"]}})
    print("design", jid, info["voice"], "target pitch", r["pitch_delta"], "rate", r["rate"], "ours rate", om["rate"], "ours f0", om["f0_med"], "base f0", bm["f0_med"], flush=True)
# held-out direction prompts (Breeze batch1 sad / sg_auntie)
for jid in ["direction_en_sad", "direction_en_sg_auntie"]:
    j = jobs[jid]; r = rows[jid]
    (OUT / "direction").mkdir(parents=True, exist_ok=True)
    base_voice = "af_heart"
    base = rt.tts.speak(j["text"], voice=base_voice, speed=1.0)
    info = rt.render(j["text"], j["instruction"], str(OUT / "direction" / f"ours_{jid}.wav"), mode="direction", voice=base_voice)
    sf.write(OUT / "direction" / f"base_{jid}.wav", base, 24000)
    shutil.copy2(ROOT / "results/breeze/out1" / f"{jid}.wav", OUT / "direction" / f"breeze_{jid}.wav")
    bm = measure_audio(base, j["text"]); om = measure_audio(sf.read(OUT / "direction" / f"ours_{jid}.wav")[0], j["text"])
    res["direction"].append({"id": jid, "instruction": j["instruction"], "text": j["text"], "voice": base_voice, "target": {"d_pitch": r["d_pitch"], "rate_ratio": r["rate_ratio"], "d_energy": r["d_energy"], "whisper": r["whisper"]}, "chosen": info, "base_meas": bm, "ours_meas": om})
    print("direction", jid, "target dpitch", r["d_pitch"], "drate", r["rate_ratio"], "ours f0", om["f0_med"], "base f0", bm["f0_med"], "breeze f0", r["f0_med"], flush=True)
# a few extra demo directions on our base voices (train prompts, for listening)
demos = [("direction_en_serious","af_heart"),("direction_en_excited","af_heart"),("direction_en_whisper","af_heart"),("direction_en_sg_auntie","af_heart"),("direction_en_sad","af_heart")]
for jid, voice in demos:
    j = jobs[jid]; base = rt.tts.speak(j["text"], voice=voice, speed=1.0)
    info = rt.render(j["text"], j["instruction"], str(OUT / "direction" / f"demo_{jid}.wav"), mode="direction", voice=voice)
    sf.write(OUT / "direction" / f"demo_base_{jid}.wav", base, 24000)
    res["direction"].append({"id": f"demo_{jid}", "instruction": j["instruction"], "text": j["text"], "voice": voice, "chosen": info, "base_meas": measure_audio(base, j["text"]), "ours_meas": measure_audio(sf.read(OUT / "direction" / f"demo_{jid}.wav")[0], j["text"])})
json.dump(res, open("results/compact_control_eval.json", "w"), indent=1)
print("saved", len(res["design"]), len(res["direction"]))
