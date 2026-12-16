import sys, numpy as np, soundfile as sf, whisper, torch
for i in [0,1]:
    p=f"/data/runs/real_speaker_probe/data/real_anchor/3752/ua_{i:03d}.wav"
    x,sr=sf.read(p,dtype="float32"); print("audio",i,len(x)/sr,sr)
    for name,kw in [("v3_fp16",dict(fp16=True)),("v3_fp32",dict(fp16=False))]:
        m=whisper.load_model("large-v3",device="cuda",download_root="/data/hf-cache/whisper")
        r=m.transcribe(x,language="en",word_timestamps=True,condition_on_previous_text=False,verbose=None,**kw)
        words=[w for s in r["segments"] for w in s.get("words",[])]
        print(name, "text", r["text"][:120], "nwords", len(words), "last", words[-1] if words else None)
        print(" segs", [(round(s["start"],2),round(s["end"],2)) for s in r["segments"]])
        break
