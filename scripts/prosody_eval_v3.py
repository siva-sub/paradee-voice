#!/usr/bin/env python3
"""v3 clean evaluation: base speed + energy/emphasis/whisper; NO F0 resynthesis."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from prosody_render import ProsodyRuntime, parse_text, analyze_f0
from control_render import measure_audio
from prosody_eval import CASES
OUT = ROOT / "samples/compact_control_v3"; rt = ProsodyRuntime(); res = []
for cid, mode, ins, text, voice in CASES:
    clean, words, em_idx, _ = parse_text(text)
    ref = ROOT / "results/breeze/expr" / f"{cid}.wav"
    (OUT / mode).mkdir(parents=True, exist_ok=True)
    info = rt.render(text, ins, str(OUT / mode / f"ours_{cid}.wav"), mode=mode, voice=voice, safe=True, use_world=False)
    base_voice = info["voice"]
    base = np.asarray(rt.tts.speak(clean, voice=base_voice, speed=1.0), dtype=np.float32)
    sf.write(OUT / mode / f"base_{cid}.wav", base, 24000)
    if ref.exists(): shutil.copy2(ref, OUT / mode / f"breeze_{cid}.wav")
    bm = measure_audio(base, clean); om = measure_audio(sf.read(OUT / mode / f"ours_{cid}.wav")[0], clean)
    f0b, tb, stb, vb, medb, rngb, finb = analyze_f0(base); f0o, to, sto, vo, medo, rngo, fino = analyze_f0(sf.read(OUT / mode / f"ours_{cid}.wav")[0])
    e = {"id": cid, "mode": mode, "instruction": ins, "text": text, "clean": clean, "emphasis_words": info["emphasis_words"], "voice": base_voice, "chosen": info["chosen"],
         "base": {"f0_med": round(medb,1), "range_st": round(rngb,2), "final_slope": round(finb,2), "duration": bm["duration"]},
         "ours": {"f0_med": round(medo,1), "range_st": round(rngo,2), "final_slope": round(fino,2), "duration": om["duration"]},
         "breeze_meas": {}, "has_breeze": ref.exists()}
    if ref.exists():
        yb, sr = sf.read(ref, dtype="float32"); f0, tt, st, v, med, rng, fin = analyze_f0(yb)
        e["breeze_meas"] = {"f0_med": round(med,1), "range_st": round(rng,2), "final_slope": round(fin,2), "duration": round(len(yb)/sr,2)}
    res.append(e); print(cid, "base", round(bm["duration"],2),"s", "ours", round(om["duration"],2),"s", "emph", info["emphasis_words"], flush=True)
json.dump(res, open("results/prosody_v3_eval.json", "w"), indent=1); print("saved", len(res))
