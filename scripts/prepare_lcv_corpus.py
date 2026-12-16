#!/usr/bin/env python3
"""Build a large real-speaker corpus from RPGForgeAI/librivox-character-voices.

Each clip (16-30 s, CC0 LibriVox drama, reader-disjoint split) is split into:
  - reference: first 6.0 s, compact-encoder + descriptor features;
  - target: the remaining speech (approx. 8-20 s), transcribed/word-aligned with
    Whisper large-v3 + Kokoro G2P tokens, F0 and N extracted from real audio,
    content target t_en from the Kokoro text encoder.
The reference and target spans are disjoint (different words) within the same
recording, so every clip is a real reference->target pair for one character
voice; readers are held out in dev/test, not clips.

Output: /data/corpus/lcv_real/{meta.json,voices/*.pt,refs/<id>/*.wav,
ref_features.pt,ref_descriptors.pt}
"""
from __future__ import annotations
import argparse, difflib, json, math, re, sys, time
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/app/src")

def norm_words(text):
    return [w for w in re.sub(r"[^a-z0-9]+", " ", text.lower()).split() if w]

def interpolate_times(word_tokens, manifest_word_texts, whisper_words):
    n = len(word_tokens)
    wtexts = [" ".join(norm_words(w.get("word", w.get("text", "")))) for w in whisper_words]
    times = [None] * n
    if n and wtexts:
        sm = difflib.SequenceMatcher(None, manifest_word_texts, wtexts, autojunk=False)
        matched = {}
        for a, b, size in sm.get_matching_blocks():
            for k in range(size):
                if a + k < n and b + k < len(whisper_words):
                    matched[a + k] = (float(whisper_words[b + k]["start"]), float(whisper_words[b + k]["end"]))
        known = sorted(matched)
        for i in known:
            times[i] = matched[i]
        if known:
            for a, b in zip([None] + known, known + [None]):
                lo = 0 if a is None else a + 1
                hi = n - 1 if b is None else b - 1
                if lo > hi:
                    continue
                t_lo = matched[a][1] if a is not None else matched[known[0]][0]
                t_hi = matched[b][0] if b is not None else matched[known[-1]][1]
                for k in range(lo, hi + 1):
                    frac = (k + 1) / (hi - lo + 2)
                    times[k] = (t_lo + frac * (t_hi - t_lo), t_lo + (frac + 1.0 / (hi - lo + 2)) * (t_hi - t_lo))
        if not known:
            for i in range(min(n, len(whisper_words))):
                times[i] = (float(whisper_words[i]["start"]), float(whisper_words[i]["end"]))
    if any(t is None for t in times):
        starts = [t[0] for t in times if t]; ends = [t[1] for t in times if t]
        t0 = min(starts) if starts else 0.0; t1 = max(ends) if ends else 1.0
        for i in range(n):
            if times[i] is None:
                frac = i / max(1, n)
                times[i] = (t0 + frac * (t1 - t0), t0 + (frac + 1.0 / max(1, n)) * (t1 - t0))
    return times

def split_token_chars(tokens, vocab):
    out = []
    for t in tokens:
        ph = getattr(t, "phonemes", "") or ""
        chars = list(ph) + ([" "] if getattr(t, "whitespace", False) else [])
        out.append((chars, getattr(t, "text", "") or ""))
    if out and out[-1][0] and out[-1][0][-1] == " ":
        out[-1] = (out[-1][0][:-1], out[-1][1])
    return out

def allocate_frames(chars, total):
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
    ap.add_argument("--selection", default="/data/runs/lcv/selection.json")
    ap.add_argument("--audio-dir", default="/data/runs/lcv/audio")
    ap.add_argument("--out", default="/data/corpus/lcv_real")
    ap.add_argument("--ref-sec", type=float, default=6.0)
    ap.add_argument("--min-target-sec", type=float, default=6.0)
    ap.add_argument("--max-target-sec", type=float, default=20.0)
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-features", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); (out / "voices").mkdir(parents=True, exist_ok=True)
    from kokoro import KPipeline
    import whisper, librosa, onnxruntime as ort
    from paradee_voice.speaker_features import extract_descriptors, combine_features, DESCRIPTOR_NAMES
    from paradee_voice.mel import logmel16k
    from paradee_voice.eval_metrics import estimate_f0_curve
    dev = torch.device(args.device)
    sel = json.load(open(args.selection))
    rows_by_split = sel["rows"]
    split_map = {"train": "train", "val": "dev", "test": "test"}
    want_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    print("splits", want_splits, "selection readers", sel["readers"], flush=True)
    print("loading kokoro + whisper + encoder ...", flush=True)
    pipe = KPipeline(lang_code="a", device=str(dev), repo_id="hexgrad/Kokoro-82M")
    km = pipe.model.eval(); vocab = km.vocab
    wmodel = whisper.load_model(args.whisper_model, device=str(dev), download_root="/data/hf-cache/whisper")
    enc = ort.InferenceSession("/data/models/encoder/encoder_int8.onnx", providers=["CPUExecutionProvider"])
    N_MEAN, N_STD = 3.16, 5.16
    def feat_for_audio(x, sr):
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        mel = logmel16k(x16.astype(np.float32)); e = enc.run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        d = extract_descriptors(x, sr)
        return e, d
    splits = {"train": [], "dev": [], "test": []}
    all_meta = {}
    n_done = 0
    for sp in want_splits:
        split_out = split_map[sp]
        rows = rows_by_split[sp]
        if args.nshards > 1:
            rows = [r for j, r in enumerate(rows) if j % args.nshards == args.shard]
        if args.limit:
            rows = rows[: args.limit]
        for ri, r in enumerate(rows):
            t0 = time.time(); cid = r["id"]; reader = r["reader"]
            wavp = Path(args.audio_dir) / f"{cid}.wav"
            if not wavp.exists():
                print("missing", wavp, flush=True); continue
            x, sr = sf.read(wavp, dtype="float32")
            if sr != 24000:
                x = librosa.resample(x, orig_sr=sr, target_sr=24000); sr = 24000
            ref_n = int(round(args.ref_sec * 24000))
            if len(x) < ref_n + int(args.min_target_sec * 24000):
                continue
            ref_audio = x[:ref_n].copy()
            # whisper word timestamps on full clip
            x16 = librosa.resample(x, orig_sr=24000, target_sr=16000)
            wres = wmodel.transcribe(x16, language="en", word_timestamps=True, fp16=(dev.type == "cuda"), condition_on_previous_text=False, verbose=None)
            wwords = [w for seg in wres["segments"] for w in seg.get("words", [])]
            if not wwords:
                continue
            wwords.sort(key=lambda w: w["start"])
            meta_words = (r["transcript"] or "").split()
            if len(meta_words) < 6:
                continue
            mtimes = interpolate_times(meta_words, [" ".join(norm_words(mw)) for mw in meta_words], wwords)
            # choose target start: first word whose midpoint is >= ref_sec, leaving enough speech
            cand = [i for i, t in enumerate(mtimes) if t is not None and t[0] >= args.ref_sec + 0.15]
            if not cand:
                continue
            cut = cand[0]
            if len(meta_words) - cut < 5:
                continue
            end_i = len(meta_words) - 1
            t_start = mtimes[cut][0]
            # truncate target to max_target_sec from t_start
            while end_i > cut and mtimes[end_i][1] - t_start > args.max_target_sec:
                end_i -= 1
            if end_i - cut + 1 < 4 or mtimes[end_i][1] - t_start < args.min_target_sec:
                continue
            target_words = meta_words[cut:end_i + 1]
            target_text = " ".join(target_words)
            t_end = mtimes[end_i][1]
            crop_start = max(0.0, t_start - 2.0 / 40.0)
            # target audio buffer (full clip from crop_start; F determined below)
            full_t = crop_start
            # G2P tokens of target
            ps, tokens = pipe.g2p(target_text)
            token_chars = split_token_chars(tokens, vocab)
            word_tok_idx = [i for i, (chars, txt) in enumerate(token_chars) if norm_words(txt)]
            if not word_tok_idx:
                continue
            manifest_word_texts = [w for i in word_tok_idx for w in norm_words(token_chars[i][1])]
            # whisper-like times of target words relative to crop_start
            tw = [{"word": w, "start": max(0.0, mtimes[cut + k][0] - crop_start), "end": max(0.0, mtimes[cut + k][1] - crop_start)}
                  for k, w in enumerate(target_words)]
            wtimes = interpolate_times([token_chars[i][1] for i in word_tok_idx], manifest_word_texts, tw)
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
            char_frames = []; total_chars = 0
            for i, (chars, txt) in enumerate(token_chars):
                if not chars:
                    char_frames.append([]); continue
                dist = allocate_frames(chars, tok_frames[i]); char_frames.append(dist); total_chars += sum(dist)
            F = 4 + total_chars
            a_start = int(round(crop_start * 24000)); a_end = a_start + F * 600
            xt = x[a_start:a_end].astype(np.float32)
            if len(xt) < F * 600:
                xt = np.pad(xt, (0, F * 600 - len(xt)))
            # ids/durations
            chars_flat = [c for chars, _ in token_chars for c in chars]
            fr_flat = [f for dist in char_frames for f in dist]
            if len(chars_flat) != len(fr_flat):
                continue
            ids = [0] + [int(vocab[c]) for c in chars_flat] + [0]
            pred_dur = [2] + fr_flat + [2]
            assert sum(pred_dur) == F, (sum(pred_dur), F)
            f0c = estimate_f0_curve(xt, sr=24000, fmin=65.0, fmax=500.0, hop_length=300, frame_length=2048)
            f0 = np.asarray(f0c["f0"], dtype=np.float32); f0 = np.where(np.isfinite(f0), f0, 0.0)
            if len(f0) < 2 * F: f0 = np.pad(f0, (0, 2 * F - len(f0)), mode="edge")
            f0 = np.where(f0[: 2 * F] > 30, f0[: 2 * F], 0.0).astype(np.float32)
            nfr = 2 * F
            rms = np.array([np.sqrt(np.mean(xt[i * 300:(i + 1) * 300] ** 2) + 1e-12) for i in range(nfr)], dtype=np.float32)
            lr = 20 * np.log10(rms + 1e-6); z = (lr - lr.mean()) / (lr.std() + 1e-6)
            N = np.clip(z * N_STD + N_MEAN, -9.5, 8.5).astype(np.float32)
            # t_en
            ids_t = torch.tensor([ids], device=dev, dtype=torch.long); L = torch.tensor([len(ids)], device=dev)
            mask = torch.zeros(1, len(ids), dtype=torch.bool, device=dev)
            with torch.no_grad():
                t_en = km.text_encoder(ids_t, L, mask).squeeze(0).cpu().float()
            # reference feature + files
            e, d = feat_for_audio(ref_audio, 24000)
            rms_ref = float(np.sqrt(np.mean(ref_audio ** 2) + 1e-12))
            rdir = out / "refs" / cid; rdir.mkdir(parents=True, exist_ok=True)
            sf.write(rdir / "ref_0.wav", ref_audio, 24000, subtype="PCM_16")
            sf.write(rdir / "anchor.wav", xt, 24000, subtype="PCM_16")
            rich = combine_features(e, d)
            ref = {"ref_idx": 0, "ref_id": f"{cid}_ref0", "text": "", "ps": "", "path": str(rdir / "ref_0.wav"),
                   "duration_s": round(len(ref_audio) / 24000, 3), "ecapa": torch.from_numpy(e),
                   "stats": torch.tensor([d[0], d[1], rms_ref, len(ref_audio) / 24000], dtype=torch.float32),
                   "descriptor": torch.from_numpy(d), "rich": torch.from_numpy(rich)}
            au16 = (np.clip(xt, -1, 1) * 32767).astype(np.int16)
            row = {"target_id": cid, "text": target_text, "ps": "".join(chars_flat), "voice": cid,
                   "split": split_out, "reader": reader, "character": r.get("character"), "gender": r.get("gender"),
                   "age": r.get("age"), "delivery": r.get("delivery"), "pitch_hz": r.get("pitch_hz"),
                   "source": r.get("source"), "license": r.get("license"),
                   "duration_s": round(len(xt) / 24000, 3), "target_start_s": round(crop_start, 3),
                   "ids": torch.tensor(ids, dtype=torch.long), "dur": torch.tensor(pred_dur, dtype=torch.float32),
                   "pred_dur": torch.tensor(pred_dur, dtype=torch.long), "t_en": t_en.half(),
                   "F0": torch.from_numpy(f0), "N": torch.from_numpy(N), "audio": torch.from_numpy(au16)}
            torch.save({"voice": cid, "split": split_out, "reader": reader, "refs": [ref], "targets": [row],
                        "ref_dir": str(rdir)}, out / "voices" / f"{cid}.pt")
            splits[split_out].append(cid)
            all_meta[cid] = {"n_refs": 1, "n_targets": 1, "split": split_out, "reader": reader, "gender": r.get("gender"),
                             "age": r.get("age"), "delivery": r.get("delivery"), "duration_s": round(len(xt) / 24000, 3)}
            n_done += 1
            print(f"{cid} {reader} {split_out}: F={F} target={len(xt)/24000:.1f}s ref={args.ref_sec:.1f}s ({time.time()-t0:.1f}s)", flush=True)
    # features
    if not args.skip_features:
        print("building ref features ...", flush=True)
        feat_voices, desc_voices = {}, {}
        for vp in sorted((out / "voices").glob("*.pt")):
            row = torch.load(vp, map_location="cpu", weights_only=False); v = row["voice"]
            fr, dr = [], []
            for rr in row["refs"]:
                fr.append({"ref_idx": rr["ref_idx"], "ref_id": rr["ref_id"], "path": rr["path"], "text": rr["text"],
                           "duration_s": rr["duration_s"], "ecapa": rr["ecapa"], "stats": rr["stats"]})
                dr.append({"ref_idx": rr["ref_idx"], "descriptor": rr["descriptor"], "ecapa": rr["ecapa"], "stats": rr["stats"], "rich": rr["rich"]})
            feat_voices[v] = fr; desc_voices[v] = dr
        train_ids = [v for v in splits["train"] if v in feat_voices]
        if not train_ids:
            train_ids = list(feat_voices)
        X = torch.stack([desc_voices[v][0]["rich"] for v in train_ids])
        torch.save({"schema": "paradee-voice/ref-features/v1", "voices": feat_voices,
                    "feature_mean": X.mean(0), "feature_std": X.std(0).clamp_min(1e-6), "train_voices": splits["train"]}, out / "ref_features.pt")
        torch.save({"voices": desc_voices, "descriptor_names": DESCRIPTOR_NAMES}, out / "ref_descriptors.pt")
    # meta: include existing splits not rebuilt in this run, plus new
    meta_path = out / "meta.json"
    old = json.load(open(meta_path)) if meta_path.exists() else {}
    old_splits = old.get("splits", {"train": [], "dev": [], "test": []})
    for k in splits:
        # merge unique, keep order
        old_splits[k] = list(dict.fromkeys(old_splits.get(k, []) + splits[k]))
    voices = sorted(set(old.get("voices", [])) | set(all_meta))
    old_meta = old.get("voice_meta", {}); old_meta.update(all_meta)
    meta = {"schema": "paradee-voice/lcv-corpus/v1", "sample_rate": 24000, "voices": voices,
            "splits": old_splits, "provenance": "RPGForgeAI/librivox-character-voices CC0 LibriVox drama clips (reader-disjoint); reference=first 6s, target=remaining speech (disjoint words); approximate Whisper/G2P alignment; F0/N from audio; t_en from Kokoro text encoder; research preview. Do not impersonate readers.",
            "n_targets": {v: old_meta.get(v, {}).get("n_targets", 1) for v in voices}, "voice_meta": old_meta}
    meta_path.write_text(json.dumps(meta, indent=2))
    print("done", out, "new", n_done, "splits", {k: len(v) for k, v in meta["splits"].items()}, flush=True)

if __name__ == "__main__":
    main()
