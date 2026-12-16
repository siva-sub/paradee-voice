import json, sys
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")
def main():
    from kokoro import KPipeline
    import whisper
    # 1) G2P tokens
    pipe = KPipeline(lang_code="a", device="cpu")
    text = "His name was Kirkland, and he belonged to what were known as the \"educated\" prisoners."
    ps, tokens = pipe.g2p(text)
    print("PS:", ps)
    print("n_tokens", len(tokens))
    for t in tokens[:15]: print("TOK", repr(getattr(t, "text", None)), repr(getattr(t, "phonemes", None)), getattr(t, "whitespace", None))
    # 2) Whisper word timestamps on one real anchor
    p = "/data/runs/real_speaker_probe/data/real_anchor/3752/ua_000.wav"
    x, sr = sf.read(p, dtype="float32")
    model = whisper.load_model("large-v3", device="cuda")
    r = model.transcribe(x, language="en", word_timestamps=True, fp16=True, condition_on_previous_text=False)
    print("whisper text:", r["text"])
    words = [w for seg in r["segments"] for w in seg.get("words", [])]
    print("n_words", len(words), "first", [(w["word"], round(w["start"],2), round(w["end"],2)) for w in words[:8]])
    # 3) teacher F0/N stats from corpus
    d = torch.load("/data/corpus/kokoro28/voices/af_heart.pt", map_location="cpu", weights_only=False)
    F0 = torch.cat([r["F0"].float() for r in d["targets"]])
    N = torch.cat([r["N"].float() for r in d["targets"]])
    print("teacher F0 mean/std/p05/p95", float(F0.mean()), float(F0.std()), float(torch.quantile(F0,0.05)), float(torch.quantile(F0,0.95)))
    print("teacher N mean/std/min/max/p05/p95", float(N.mean()), float(N.std()), float(N.min()), float(N.max()), float(torch.quantile(N,0.05)), float(torch.quantile(N,0.95)))
    # audio length vs F frames
    t = d["targets"][0]
    print("target0 ids", len(t["ids"]), "pred_dur sum", int(t["pred_dur"].sum()), "F0 len", t["F0"].numel(), "N len", t["N"].numel(), "audio len", t["audio"].numel(), "dur s", t["audio"].numel()/24000)
if __name__ == "__main__":
    main()
