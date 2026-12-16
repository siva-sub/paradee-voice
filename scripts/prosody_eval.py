#!/usr/bin/env python3
"""Render expressive/emphasis held-out eval for compact controller v2 and build gallery."""
from __future__ import annotations
import json, re, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from prosody_render import ProsodyRuntime, parse_text, analyze_f0
from control_render import measure_audio

# Held-out Breeze expressive texts; markup added for our text-emphasis frontend.
CASES = [
 ("e_design_warm","design","A warm, thoughtful young woman with a clear voice and a calm, reflective delivery.","Did you really think I would forget? Of course I came back, and I brought *everyone* with me!",None),
 ("e_design_old","design","A deep, gravelly old man with a slow, storybook narrator's cadence.","Long ago, before the city lights, the river remembered every name. But tonight, the river is *silent*. Do you hear it?",None),
 ("e_design_news","design","A crisp, authoritative British male newsreader with a measured, formal delivery.","Good evening. The results are in, and the outcome is closer than anyone expected. What happens *next*, however, is anyone's guess.",None),
 ("e_design_sg","design","A cheerful, playful woman in her late twenties with a light Singaporean accent, speaking quickly and warmly.","Eh, come lah, sit down first! You think I ordered all this for myself meh? Come, come, *eat first*, talk later.",None),
 ("e_design_oldwoman","design","A slow, gentle elderly woman with a soft, tired voice.","I still remember the day we left. It was raining, and *nobody* said a word. Do you remember?",None),
 ("e_design_haughty","design","A bright, theatrical middle-aged woman with a haughty, refined manner.","Oh, darling, you simply mustn't wear that to the gala. *Everyone* will be looking, and not in a good way!",None),
 ("e_dir_excited","direction","Speak with warm, excited energy, a little faster.","You did it! After all this time, you actually did it, and I could not be *prouder*.","af_heart"),
 ("e_dir_serious","direction","Speak slowly with a restrained, serious tone.","We need to talk. Not tomorrow, not next week, *tonight*.","af_heart"),
 ("e_dir_auntie","direction","Speak with a warm, playful, slightly dramatic Singaporean auntie vibe.","Aiyo, why you never tell me earlier? Come, come, sit down, I make you kopi, then we talk *properly*, okay?","af_heart"),
 ("e_dir_whisper","direction","Speak in a calm, intimate whisper.","Don't worry. I'm here. Take your time... I'm not going *anywhere*.","af_heart"),
 ("e_dir_sad","direction","Speak with a sad, reflective, slower tone.","I still remember the day we left. It was raining, and *nobody* said a word.","af_heart"),
 ("e_design_brit","design","A crisp, authoritative British male newsreader with a measured, formal delivery.","Good evening. The results are in, and the outcome is closer than anyone *expected*.",None),
]
OUT = ROOT / "samples/compact_control_v2"
rt = ProsodyRuntime()
res = []
for cid, mode, ins, text, voice in CASES:
    clean, words, em_idx, _ = parse_text(text)
    ref = ROOT / "results/breeze/expr" / f"{cid}.wav"
    (OUT / mode).mkdir(parents=True, exist_ok=True)
    info = rt.render(text, ins, str(OUT / mode / f"ours_{cid}.wav"), mode=mode, voice=voice)
    base_voice = info["voice"]
    base = np.asarray(rt.tts.speak(clean, voice=base_voice, speed=1.0), dtype=np.float32)
    sf.write(OUT / mode / f"base_{cid}.wav", base, 24000)
    if ref.exists(): shutil.copy2(ref, OUT / mode / f"breeze_{cid}.wav")
    bm = measure_audio(base, clean); om = measure_audio(sf.read(OUT / mode / f"ours_{cid}.wav")[0], clean)
    f0b, tb, stb, vb, medb, rngb, finb = analyze_f0(base); f0o, to, sto, vo, medo, rngo, fino = analyze_f0(sf.read(OUT / mode / f"ours_{cid}.wav")[0])
    entry = {"id": cid, "mode": mode, "instruction": ins, "text": text, "clean": clean, "emphasis_words": info["emphasis_words"], "voice": base_voice, "chosen": info["chosen"],
             "base": {"f0_med": round(medb,1), "range_st": round(rngb,2), "final_slope": round(finb,2), "duration": bm["duration"]},
             "ours": {"f0_med": round(medo,1), "range_st": round(rngo,2), "final_slope": round(fino,2), "duration": om["duration"]},
             "breeze_meas": {}, "has_breeze": ref.exists()}
    if ref.exists():
        r = rt_ref = None
        import librosa
        yb, sr = sf.read(ref, dtype="float32"); f0, tt, st, v, med, rng, fin = analyze_f0(yb)
        entry["breeze_meas"] = {"f0_med": round(med,1), "range_st": round(rng,2), "final_slope": round(fin,2), "duration": round(len(yb)/sr,2)}
    res.append(entry)
    print(cid, "base range", round(rngb,2), "ours range", round(rngo,2), "base final", round(finb,2), "ours final", round(fino,2), "emph", info["emphasis_words"], flush=True)
json.dump(res, open("results/prosody_v2_eval.json", "w"), indent=1)
print("saved", len(res))
