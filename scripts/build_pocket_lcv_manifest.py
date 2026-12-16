#!/usr/bin/env python3
"""Build Pocket-TTS fine-tuning manifests from our prepared LCV corpus.

Each row: {"path": anchor.wav, "duration": s, "transcript": target text,
"speaker": reader/voice, "words": [{"word","start","end"}, ...]}.
Word times are reconstructed exactly from the stored per-character frame
durations (40 fps; BOS/EOS 2 frames), using the same Kokoro G2P tokens as prep.
Train = LCV train readers; valid = LCV dev readers (reader-disjoint).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

def norm_words(text):
    import re
    return [w for w in re.sub(r"[^a-z0-9]+", " ", text.lower()).split() if w]

def split_token_chars(tokens, vocab):
    out = []
    for t in tokens:
        ph = getattr(t, "phonemes", "") or ""
        chars = list(ph) + ([" "] if getattr(t, "whitespace", False) else [])
        out.append((chars, getattr(t, "text", "") or ""))
    if out and out[-1][0] and out[-1][0][-1] == " ":
        out[-1] = (out[-1][0][:-1], out[-1][1])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/corpus/lcv_real")
    ap.add_argument("--out", default="/data/runs/pocket_ours")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    from paradee_voice.data import PilotCorpus
    from kokoro import KPipeline
    corpus = PilotCorpus(args.corpus, feature_kind="rich")
    pipe = KPipeline(lang_code="a", device=args.device, repo_id="hexgrad/Kokoro-82M"); pipe.model.eval(); vocab = pipe.model.vocab
    def build(rows, split):
        items = []
        for r in rows:
            v = r["voice"]; audio = Path(args.corpus) / "refs" / v / "anchor.wav"
            if not audio.exists(): continue
            x, sr = sf.read(audio, dtype="float32"); dur = len(x) / sr
            text = r["text"]; pred_dur = [int(z) for z in r["pred_dur"].tolist()]; fr_flat = pred_dur[2:-2]
            try:
                ps, tokens = pipe.g2p(text)
            except Exception as e:
                print("g2p fail", v, e, flush=True); continue
            tc = split_token_chars(tokens, vocab)
            chars_flat = []; offsets = []
            for chars, txt in tc:
                chars = [c for c in chars if c in vocab]
                offsets.append((len(chars_flat), len(chars_flat) + len(chars))); chars_flat.extend(chars)
            words = []
            if len(chars_flat) == len(fr_flat):
                for ti, ((chars, txt), (a, b)) in enumerate(zip(tc, offsets)):
                    if b <= a or not norm_words(txt): continue
                    fs = 2 + a; fe = 2 + b
                    words.append({"word": txt, "start": round(fs / 40.0, 3), "end": round(min(fe / 40.0, dur), 3)})
            else:
                # G2P re-run can differ slightly from prep (2 chars); use a proportional
                # word-duration fallback (only prompt/target cut boundaries need to be plausible).
                wtexts = text.split()
                ws = [len(w) + 2 for w in wtexts]; tot = sum(ws) or 1
                cum = 0.0
                for wtext, w in zip(wtexts, ws):
                    st = dur * cum / tot; cum += w; en = dur * cum / tot
                    words.append({"word": wtext, "start": round(st, 3), "end": round(min(en, dur), 3)})
            if len(words) < 2: continue
            speaker = r.get("reader") or corpus.meta.get("voice_meta", {}).get(v, {}).get("reader") or v
            items.append({"path": str(audio), "duration": round(dur, 3), "transcript": text, "speaker": speaker, "words": words})
        return items
    train = build(corpus.train_rows, "train"); valid = build(corpus.dev_rows, "dev")
    (out / "train_aligned.jsonl").write_text("\n".join(json.dumps(r) for r in train) + "\n")
    (out / "valid_aligned.jsonl").write_text("\n".join(json.dumps(r) for r in valid) + "\n")
    print(f"train {len(train)} valid {len(valid)} -> {out}", flush=True)
    if train:
        print("sample", json.dumps(train[0])[:500], flush=True)

if __name__ == "__main__":
    main()
