import sys, glob, whisper, soundfile as sf, numpy as np
m = whisper.load_model("large-v3", device="cuda", download_root="/data/hf-cache/whisper")
for p in sorted(glob.glob("/data/runs/asr_probe/*.wav")):
    x, sr = sf.read(p, dtype="float32")
    if sr != 16000:
        import librosa; x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    r = m.transcribe(x, language="en", fp16=True, condition_on_previous_text=False, verbose=None)
    print(p.split("/")[-1], "->", r["text"].strip(), flush=True)
