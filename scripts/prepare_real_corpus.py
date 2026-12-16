#!/usr/bin/env python3
"""Build a real-speech training corpus in the synthetic corpus format.

Sources: LibriTTS-R dev.clean speakers already prepared for the real-speaker
probe + 12 extra speakers (shards 2/3). Targets are real utterances with
transcripts; targets are aligned approximately with Whisper word timestamps and
Kokoro G2P tokens; F0/energy are extracted from the real audio; content target
`t_en` is the Kokoro text encoder output for the aligned phoneme sequence
(text-only, so it is available for real audio). Reference features are built
with the *compact encoder* + descriptors so training matches offline runtime.

Output: /data/corpus/real_pilot/{meta.json,voices/*.pt,refs/<v>/*.wav,
ref_features.pt,ref_descriptors.pt}
"""
from __future__ import annotations
import argparse, difflib, json, math, re, sys, time
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

ORIG_SPEAKERS = ["3752", "2803", "2086", "2035", "5895", "1988"]
EXTRA_SPEAKERS = ["1462", "174", "1993", "2277", "2428", "251", "3853", "5338", "5694", "6241", "6345", "8297"]
DEV_SPEAKERS = ["2086", "251", "6345"]

def norm_words(text):
    return [w for w in re.sub(r"[^a-z0-9]+", " ", text.lower()).split() if w]

def interpolate_times(word_tokens, manifest_word_texts, whisper_words):
    """Assign (start,end) to each word token using whisper word timestamps."""
    n = len(word_tokens)
    wtexts = [norm_words(w.get("word", w.get("text", ""))) for w in whisper_words]
    wtexts = [" ".join(x) for x in wtexts]
    times = [None] * n
    if n and wtexts:
        sm = difflib.SequenceMatcher(None, manifest_word_texts, wtexts, autojunk=False)
        matched = {}
        for a, b, size in sm.get_matching_blocks():
            for k in range(size):
                if a + k < n and b + k < len(whisper_words):
                    matched[a + k] = (float(whisper_words[b + k]["start"]), float(whisper_words[b + k]["end"]))
        known = sorted(matched)
        for i in range(n):
            if i in matched:
                times[i] = matched[i]
        if known:
            # interpolate gaps between known indices
            for a, b in zip([None] + known, known + [None]):
                if a is None and b is None:
                    continue
                lo = 0 if a is None else a + 1
                hi = n - 1 if b is None else b - 1
                if lo > hi:
                    continue
                t_lo = matched[a][1] if a is not None else matched[known[0]][0]
                t_hi = matched[b][0] if b is not None else matched[known[-1]][1]
                for k in range(lo, hi + 1):
                    frac = (k + 1) / (hi - lo + 2)
                    times[k] = (t_lo + frac * (t_hi - t_lo), t_lo + (frac + 1.0 / (hi - lo + 2)) * (t_hi - t_lo))
        # if no matched at all, use whisper words in order
        if not known:
            for i in range(min(n, len(whisper_words))):
                times[i] = (float(whisper_words[i]["start"]), float(whisper_words[i]["end"]))
    # fallback for any remaining None: uniform over [first, last]
    if any(t is None for t in times):
        starts = [t[0] for t in times if t]; ends = [t[1] for t in times if t]
        t0 = min(starts) if starts else 0.0; t1 = max(ends) if ends else 1.0
        for i in range(n):
            if times[i] is None:
                frac = i / max(1, n)
                times[i] = (t0 + frac * (t1 - t0), t0 + (frac + 1.0 / max(1, n)) * (t1 - t0))
    return times

def split_token_chars(tokens, vocab):
    """Return per-token char lists (phonemes + optional trailing space), filtered to vocab."""
    out = []
    for t in tokens:
        ph = getattr(t, "phonemes", "") or ""
        wh = bool(getattr(t, "whitespace", False))
        chars = list(ph) + ([" "] if wh else [])
        out.append((chars, getattr(t, "text", "") or ""))
    # drop trailing space if it ended up last
    if out and out[-1][0] and out[-1][0][-1] == " ":
        out[-1] = (out[-1][0][:-1], out[-1][1])
    return out

def allocate_frames(chars, total):
    """Distribute `total` integer frames across chars; every char >=1."""
    n = len(chars)
    if n == 0: return []
    total = max(total, n)
    weights = []
    for c in chars:
        if c == " " or c in ",.!?;:—…\"'“”‘’()-": weights.append(0.15)
        elif c in "ˈˌ": weights.append(0.0)
        else: weights.append(1.0 if c in "aeiouæɑɒɔəɛɜɪʊʌɚɝAIaʊoʊ" else 0.65)
    base = [1] * n
    rem = total - n
    wsum = sum(weights) or 1.0
    add = [int(rem * w / wsum) for w in weights]
    for i in range(n): base[i] += add[i]
    diff = total - sum(base)
    if diff > 0:
        order = sorted(range(n), key=lambda i: -weights[i])
        for k in range(diff): base[order[k % n]] += 1
    elif diff < 0:
        for i in range(n):
            if diff == 0: break
            if base[i] > 1 and weights[i] < 0.5: base[i] -= 1; diff += 1
    return base

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/corpus/real_pilot")
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-targets-per-speaker", type=int, default=0)
    ap.add_argument("--speakers", default="")
    ap.add_argument("--skip-features", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    from kokoro import KPipeline
    import whisper, librosa, onnxruntime as ort
    from paradee_voice.speaker_features import extract_descriptors, combine_features, DESCRIPTOR_NAMES
    from paradee_voice.mel import logmel16k
    from paradee_voice.eval_metrics import estimate_f0_curve
    dev = torch.device(args.device)
    # source target lists
    anchors = [json.loads(l) for l in open("/data/runs/real_speaker_probe/data/real_anchor_manifest.jsonl")]
    extra_manifest = json.load(open("/data/runs/real_extra/manifest.json"))
    targets_by_speaker = {s: [] for s in ORIG_SPEAKERS + EXTRA_SPEAKERS}
    for r in anchors:
        targets_by_speaker[r["speaker_id"]].append({"audio": f"/data/runs/real_speaker_probe/data/{r['audio']}", "text": r["text"], "id": r["id"]})
    for s, info in extra_manifest.items():
        for c in info["clips"]:
            if c["file"] in ("ref_main.wav", "ref_short.wav"):
                continue
            targets_by_speaker[s].append({"audio": f"/data/runs/real_extra/{s}/{c['file']}", "text": c["text"], "id": c["file"].replace(".wav", "")})
    all_speakers = ORIG_SPEAKERS + EXTRA_SPEAKERS
    if args.speakers:
        all_speakers = [s for s in args.speakers.split(",") if s in targets_by_speaker]
    print("speakers", all_speakers, flush=True)
    # models
    print("loading kokoro + whisper + encoder ...", flush=True)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval()
    vocab = km.vocab
    wmodel = whisper.load_model(args.whisper_model, device=str(dev), download_root="/data/hf-cache/whisper")
    enc = ort.InferenceSession("/data/models/encoder/encoder_int8.onnx", providers=["CPUExecutionProvider"])
    splits = {"train": [], "dev": [], "test": []}
    for s in all_speakers:
        splits["dev" if s in DEV_SPEAKERS else "train"].append(s)
    N_MEAN, N_STD = 3.16, 5.16
    def feat_for(path):
        x, sr = sf.read(path, dtype="float32")
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        mel = logmel16k(x16.astype(np.float32)); e = enc.run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        d = extract_descriptors(x, sr)
        return e, d
    all_meta = {}
    for s in all_speakers:
        t0 = time.time()
        # references: main + short if present
        ref_src = Path("/data/runs/real_speaker_probe/data/refs") / s if s in ORIG_SPEAKERS else Path("/data/runs/real_extra") / s
        ref_files = [ref_src / "ref_main.wav"] + ([ref_src / "ref_short.wav"] if (ref_src / "ref_short.wav").exists() else [])
        rdir = out / "refs" / s; rdir.mkdir(parents=True, exist_ok=True)
        refs = []
        for j, p in enumerate(ref_files):
            if not p.exists(): continue
            x, sr = sf.read(p, dtype="float32"); sf.write(rdir / f"ref_{j}.wav", x, 24000, subtype="PCM_16")
            e, d = feat_for(str(p)); rms = float(np.sqrt(np.mean(x ** 2) + 1e-12))
            refs.append({"ref_idx": j, "ref_id": f"{s}_ref{j}", "text": "", "ps": "", "path": str(rdir / f"ref_{j}.wav"),
                         "duration_s": round(len(x) / 24000, 3), "ecapa": torch.from_numpy(e), "stats": torch.tensor([d[0], d[1], rms, len(x) / 24000], dtype=torch.float32),
                         "descriptor": torch.from_numpy(d), "rich": torch.from_numpy(combine_features(e, d))})
        items = targets_by_speaker[s]
        if args.max_targets_per_speaker:
            items = items[: args.max_targets_per_speaker]
        rows = []
        for it in items:
            t_item = time.time()
            x, sr = sf.read(it["audio"], dtype="float32")
            if sr != 24000: x = librosa.resample(x, orig_sr=sr, target_sr=24000); sr = 24000
            dur_s = len(x) / 24000
            # whisper word timestamps
            x16 = librosa.resample(x, orig_sr=24000, target_sr=16000)
            wres = wmodel.transcribe(x16, language="en", word_timestamps=True, fp16=(dev.type == "cuda"), condition_on_previous_text=False, verbose=None)
            wwords = [w for seg in wres["segments"] for w in seg.get("words", [])]
            if not wwords:
                continue
            wwords.sort(key=lambda w: w["start"])
            # g2p tokens
            ps, tokens = pipe.g2p(it["text"])
            token_chars = split_token_chars(tokens, vocab)
            # map word tokens (non-empty normalized text) to whisper words
            word_tok_idx = [i for i, (chars, txt) in enumerate(token_chars) if norm_words(txt)]
            manifest_word_texts = [w for i in word_tok_idx for w in norm_words(token_chars[i][1])]
            wtimes = interpolate_times([token_chars[i][1] for i in word_tok_idx], manifest_word_texts, wwords)
            # frame allocation
            F_extra = 2 + 2  # BOS/EOS
            tok_frames = []
            for i, (chars, txt) in enumerate(token_chars):
                chars = [c for c in chars if c in vocab]
                token_chars[i] = (chars, txt)
                if not norm_words(txt):
                    n = max(1, len(chars)); tok_frames.append(max(2, n + 1)); continue
                wi = word_tok_idx.index(i)
                ws, we = wtimes[wi]
                nfr = max(len(chars), int(round((we - ws) * 40)))
                tok_frames.append(nfr)
            # ensure chars nonempty and build per-token distributions
            char_frames = []
            total_chars = 0
            for i, (chars, txt) in enumerate(token_chars):
                if not chars:
                    char_frames.append([]); continue
                dist = allocate_frames(chars, tok_frames[i])
                char_frames.append(dist); total_chars += sum(dist)
            F = 4 + total_chars
            # audio trim start chosen to cover first word through end; adjust to fit
            first_start = float(wwords[0]["start"]); last_end = float(wwords[-1]["end"])
            start_f = max(0, int(round(first_start * 40)) - 2)
            total_frames_audio = len(x) // 600
            if start_f + F > total_frames_audio:
                start_f = max(0, total_frames_audio - F)
            if start_f + F > total_frames_audio:
                # pad audio
                x = np.pad(x, (0, (start_f + F) * 600 - len(x)))
            a_start = start_f * 600; a_end = a_start + F * 600
            xt = x[a_start:a_end].astype(np.float32)
            if len(xt) < F * 600: xt = np.pad(xt, (0, F * 600 - len(xt)))
            # ids / durations
            chars_flat = [c for chars, _ in token_chars for c in chars]
            fr_flat = [f for dist in char_frames for f in dist]
            assert len(chars_flat) == len(fr_flat)
            ids = [0] + [int(vocab[c]) for c in chars_flat] + [0]
            pred_dur = [2] + fr_flat + [2]
            assert sum(pred_dur) == F, (sum(pred_dur), F)
            # F0 (80 Hz) and N (80 Hz)
            f0c = estimate_f0_curve(xt, sr=24000, fmin=65.0, fmax=500.0, hop_length=300, frame_length=2048)
            f0 = np.asarray(f0c["f0"], dtype=np.float32)
            f0 = np.where(np.isfinite(f0), f0, 0.0)
            if len(f0) < 2 * F: f0 = np.pad(f0, (0, 2 * F - len(f0)), mode="edge")
            f0 = f0[: 2 * F]; f0 = np.where(f0 > 30, f0, 0.0).astype(np.float32)
            nfr = 2 * F
            rms = np.array([np.sqrt(np.mean(xt[i * 300:(i + 1) * 300] ** 2) + 1e-12) for i in range(nfr)], dtype=np.float32)
            lr = 20 * np.log10(rms + 1e-6)
            z = (lr - lr.mean()) / (lr.std() + 1e-6)
            N = np.clip(z * N_STD + N_MEAN, -9.5, 8.5).astype(np.float32)
            # teacher text-encoder content target
            ids_t = torch.tensor([ids], device=dev, dtype=torch.long); L = torch.tensor([len(ids)], device=dev)
            mask = torch.zeros(1, len(ids), dtype=torch.bool, device=dev)
            with torch.no_grad():
                t_en = km.text_encoder(ids_t, L, mask).squeeze(0).cpu().float()
            au16 = (np.clip(xt, -1, 1) * 32767).astype(np.int16)
            rows.append({"target_id": it["id"], "text": it["text"], "ps": "".join(chars_flat), "voice": s,
                         "split": "dev" if s in DEV_SPEAKERS else "train", "duration_s": round(len(xt) / 24000, 3),
                         "ids": torch.tensor(ids, dtype=torch.long), "dur": torch.tensor(pred_dur, dtype=torch.float32),
                         "pred_dur": torch.tensor(pred_dur, dtype=torch.long), "t_en": t_en.half(),
                         "F0": torch.from_numpy(f0), "N": torch.from_numpy(N), "audio": torch.from_numpy(au16)})
            print(f"  {s} {it['id']}: {len(ids)} tok F={F} dur={len(xt)/24000:.2f}s words={len(wwords)} audio={dur_s:.2f}s last_end={wwords[-1]['end']:.2f} ({time.time()-t_item:.1f}s)", flush=True)
        vp = out / "voices" / f"{s}.pt"; vp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"voice": s, "split": "dev" if s in DEV_SPEAKERS else "train", "refs": refs, "targets": rows,
                    "ref_dir": str(rdir)}, vp)
        all_meta[s] = {"n_refs": len(refs), "n_targets": len(rows), "split": "dev" if s in DEV_SPEAKERS else "train"}
        print(f"{s}: {len(refs)} refs {len(rows)} targets ({time.time()-t0:.0f}s)", flush=True)
    if all(x["set"] for x in [
        {"set": len((out / "voices" / f"{s}.pt").exists() and list((out / "voices").glob("*.pt"))) > 0}
    ]):
        pass
    # feature files (compact encoder + descriptors)
    if not args.skip_features:
        print("building ref features (compact encoder) ...", flush=True)
        feat_voices, desc_voices = {}, {}
        for s in all_speakers:
            row = torch.load(out / "voices" / f"{s}.pt", map_location="cpu", weights_only=False)
            fr, dr = [], []
            for r in row["refs"]:
                fr.append({"ref_idx": r["ref_idx"], "ref_id": r["ref_id"], "path": r["path"], "text": r["text"],
                           "duration_s": r["duration_s"], "ecapa": r["ecapa"], "stats": r["stats"]})
                dr.append({"ref_idx": r["ref_idx"], "descriptor": r["descriptor"], "ecapa": r["ecapa"], "stats": r["stats"], "rich": r["rich"]})
            feat_voices[s] = fr; desc_voices[s] = dr
        train_refs = [r for s in splits["train"] for r in desc_voices[s]]
        X = torch.stack([r["rich"] for r in train_refs])
        torch.save({"schema": "paradee-voice/ref-features/v1", "voices": feat_voices,
                    "feature_mean": X.mean(0), "feature_std": X.std(0).clamp_min(1e-6), "train_voices": splits["train"]}, out / "ref_features.pt")
        torch.save({"voices": desc_voices, "descriptor_names": DESCRIPTOR_NAMES}, out / "ref_descriptors.pt")
    meta = {"schema": "paradee-voice/real-pilot-corpus/v1", "sample_rate": 24000, "voices": all_speakers,
            "splits": splits, "provenance": "LibriTTS-R dev.clean (CC BY 4.0): 5 original probe speakers + 12 extra speakers; approximate Whisper/G2P alignment; F0/N from audio; t_en from Kokoro text encoder; research-only",
            "n_targets": {s: all_meta.get(s, {}).get("n_targets") for s in all_speakers}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("done", out, flush=True)

if __name__ == "__main__":
    main()
