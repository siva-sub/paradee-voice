#!/usr/bin/env python3
"""Compact design/direction + text-driven intonation renderer (controller v2).

Base: our 8M Paradee English ONNX model (4 English voices, timbre untouched).
Controller v2 (~0.6M, from scratch on Breeze reference measurements) predicts
voice choice, pitch, rate, energy, whisper, F0 range (expressiveness) and final
contour.  Text frontend adds emphasis markers (*word*, **word**, [em]word[/em],
ALL CAPS), question/exclamation intonation and comma/exclamation energy.
v3 default: NO F0 resynthesis (WORLD/PSOLA/phase-vocoder caused echo/breakdown);
rate via the base TTS speed input; energy/emphasis/whisper via envelope/filter;
base intonation preserved.  Set use_world=True/--engine only for experiments.
"""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from control_build import features
from control_render import apply_whisper, measure_audio, heuristic_direction, heuristic_design
SR = 24000
VOICES = ["af_heart", "bf_isabella", "am_puck", "bm_fable"]

def parse_text(raw: str):
    """Return spoken text, emphasis word indices, and punctuation cues."""
    parts = re.split(r"(\*\*.*?\*\*|\*.*?\*|\[em\].*?\[/em\])", raw)
    clean_parts = []; em_terms = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) > 4: em_terms.append(p[2:-2]); clean_parts.append(p[2:-2])
        elif p.startswith("*") and p.endswith("*") and len(p) > 2: em_terms.append(p[1:-1]); clean_parts.append(p[1:-1])
        elif p.startswith("[em]") and p.endswith("[/em]"): em_terms.append(p[4:-5]); clean_parts.append(p[4:-5])
        else: clean_parts.append(p)
    clean = "".join(clean_parts)
    words = re.findall(r"[A-Za-z']+", clean)
    lower = [w.lower() for w in words]
    em = set()
    for term in em_terms:
        ts = [w.lower() for w in re.findall(r"[A-Za-z']+", term)]
        for i in range(len(words) - len(ts) + 1):
            if lower[i:i+len(ts)] == ts: em.update(range(i, i+len(ts)))
    for i, w in enumerate(words):
        if len(w) >= 2 and w.isupper() and w not in ("I", "A"): em.add(i)
    return clean, words, sorted(em), raw

STOP = set("the a an and or but of to in on at for with from by is are was were be been it this that these those i you he she we they me him her us them my your his its our their as if so not no do does did have has had will would can could should".split())

def word_spans(y, words, clean):
    """Approximate word time spans by syllable weight and punctuation pauses."""
    rms = np.sqrt(np.convolve(y*y, np.ones(480)/480, mode="same") + 1e-12)
    thr = max(1e-4, 0.08 * np.percentile(rms, 95))
    act = np.where(rms > thr)[0]
    onset = act[0] / SR if len(act) else 0.0; offset = act[-1] / SR if len(act) else len(y) / SR
    # weights: syllables + punctuation pause after word
    weights = []; pos = 0
    for i, w in enumerate(words):
        syl = max(1, len(re.findall(r"[aeiouy]+", w.lower())))
        wt = syl + 0.35
        # look for punctuation following the word in clean
        j = clean.lower().find(w.lower(), pos)
        k = (j + len(w)) if j >= 0 else -1
        pause = 0.0
        if k >= 0:
            rest = clean[k:k+4]
            if rest.startswith("..."): pause = 1.2
            elif rest.startswith("?"): pause = 1.0
            elif rest.startswith("!"): pause = 1.0
            elif rest.startswith("."): pause = 0.9
            elif rest.startswith(","): pause = 0.55
            pos = k
        weights.append(wt + pause)
    tot = sum(weights) or 1.0; acc = 0.0; spans = []
    for wt in weights:
        t0 = onset + (offset - onset) * acc / tot; acc += wt
        t1 = onset + (offset - onset) * acc / tot
        spans.append((t0, t1))
    return spans, onset, offset

def praat_resynth(y, times, f0_new, sr=SR):
    """Praat PSOLA pitch-contour resynthesis (keeps duration/formants; avoids WORLD artifacts)."""
    import tempfile, os, parselmouth
    from scipy.signal import resample_poly
    y = np.asarray(y, dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        inw = os.path.join(td, "in.wav"); outw = os.path.join(td, "out.wav"); sc = os.path.join(td, "s.praat")
        sf.write(inw, y, sr, subtype="PCM_16")
        dur = len(y) / sr
        pts = [(float(t), float(f)) for t, f in zip(times, f0_new) if f > 0 and 0 <= t <= dur]
        L = [f'Read from file: "{inw}"', 'sound = selected("Sound")', 'dur = Get total duration',
             'To Manipulation: 0.01, 60, 500', 'manip = selected("Manipulation")',
             'pt = Extract pitch tier', 'Remove points between: 0, 100',
             'new = Create PitchTier: "new", 0, dur']
        for t, f in pts: L.append(f'Add point: {t:.4f}, {f:.3f}')
        L += ['selectObject: manip, new', 'Replace pitch tier', 'selectObject: manip',
              'res = Get resynthesis (overlap-add)', f'Save as WAV file: "{outw}"']
        Path(sc).write_text("\n".join(L))
        parselmouth.praat.run_file(sc)
        y2, sr2 = sf.read(outw, dtype="float32")
    if sr2 != sr:
        y2 = resample_poly(y2, sr, sr2).astype(np.float32)
    return y2


def instruction_boost(ins: str) -> float:
    s = ins.lower(); b = 0.0
    if re.search(r"excited|cheerful|bright|playful|auntie|dramatic|energetic|lively|theatrical|haughty|storyteller|storybook|old|elderly|young", s): b += 0.32
    if re.search(r"whisper|sad|reflective|serious|restrained|newsreader|crisp|measured|formal|calm", s): b -= 0.25
    return b


def bump(times, t0, t1, amp, power=2.0):
    """Smooth bump over [t0,t1] with soft edges."""
    c = 0.5 * (t0 + t1); half = max(0.04, 0.5 * (t1 - t0)) * 1.15
    return amp * np.exp(-((times - c) / half) ** (2 * power))

def apply_whisper_soft(y, strength, seed=0):
    """Gentle breathiness: less high-pass/noise mix than v2 (avoids echo/heaviness)."""
    if strength <= 0.05: return y
    from scipy.signal import butter, sosfilt
    s = float(np.clip(strength, 0, 1))
    hp = sosfilt(butter(2, 600, "highpass", fs=SR, output="sos"), y)
    rng = np.random.default_rng(seed)
    env = np.convolve(np.abs(y), np.ones(240) / 240, mode="same")
    noise = sosfilt(butter(2, [900, 6500], "bandpass", fs=SR, output="sos"), rng.standard_normal(len(y)))
    noise *= env / (np.sqrt(np.mean(noise**2)) + 1e-9) * (np.sqrt(np.mean(y**2)) + 1e-9) * 0.22
    return ((1 - 0.30 * s) * y + 0.30 * s * hp + 0.16 * s * noise).astype(np.float32)


def analyze_f0(y, engine="harvest"):
    import pyworld
    y64 = np.asarray(y, dtype=np.float64)
    if engine == "dio":
        f0, t = pyworld.dio(y64, SR, f0_floor=60, f0_ceil=500, frame_period=5.0)
        f0 = pyworld.stonemask(y64, f0, t, SR)
    else:
        f0, t = pyworld.harvest(y64, SR, f0_floor=60, f0_ceil=500)
    st = 12 * np.log2(np.maximum(f0, 1.0) / 100.0)
    v = (f0 > 0) & np.isfinite(f0)
    stv = st[v]
    med = float(np.median(stv)) if len(stv) else 0.0
    rng = float(np.std(stv)) if len(stv) else 0.0
    k = max(1, int(0.2 * len(stv)))
    fin = float(np.mean(stv[-k:]) - np.mean(stv)) if len(stv) > 2 else 0.0
    return f0, t, st, v, med, rng, fin

class ProsodyRuntime:
    def __init__(self, model_dir="models/voice_control_v2", assets_dir=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(Path(model_dir) / "controller.onnx"), providers=["CPUExecutionProvider"])
        self.stats = json.load(open("results/control/dataset_v2.json"))["stats"]
        from paradee_voice import ParadeeVoice
        self.tts = ParadeeVoice(backend="baseline", assets_dir=assets_dir)

    def predict(self, instruction, clean, mode):
        feat = features(instruction + " || " + clean)[None, :].astype(np.float32)
        m = np.array([0.0 if mode == "design" else 1.0], dtype=np.float32)
        out = self.sess.run(None, {"features": feat, "mode": m})[0][0]
        if mode == "design":
            logits = out[:4]; voice = VOICES[int(np.argmax(logits))]
            return {"voice": voice, "pitch": float(out[4]), "rate": float(out[5]), "energy_offset": float(out[6]), "range_st": float(out[7]), "final_slope": float(out[8]), "whisper": float(1/(1+np.exp(-out[9])))}
        return {"pitch": float(out[10]), "log_rate_ratio": float(out[11]), "energy_delta": float(out[12]), "range_ratio": float(out[13]), "d_final": float(out[14]), "whisper": float(1/(1+np.exp(-out[15])))}

    def render(self, text, instruction, out, mode="design", voice=None, seed=42, strength=1.0, calibrated=True, safe=True, use_world=False, engine="praat"):
        import pyworld
        clean, words, em_idx, raw = parse_text(text)
        c = self.predict(instruction, clean, mode)
        base_voice = c["voice"] if mode == "design" else (voice or "af_heart")
        # v3: use the base TTS speed input for rate instead of librosa phase-vocoder time-stretch
        y0 = np.asarray(self.tts.speak(clean, voice=base_voice, speed=1.0), dtype=np.float32)
        bm = measure_audio(y0, clean)
        # style targets
        if mode == "design":
            speed = c["rate"] / max(0.2, bm["rate"])
            tgt_range = float(np.clip(c["range_st"], 0.8, 4.5)); tgt_final = float(np.clip(c["final_slope"], -4.0, 4.0))
            gain = (self.stats["rms_db_med"] + c["energy_offset"]) - bm["rms_db"]
            pitch0, wh = c["pitch"], c["whisper"]
            if calibrated:
                hp, hs, hg, hw = heuristic_design(instruction)
                speed = 0.65 * speed + 0.35 * hs; gain = 0.65 * gain + 0.35 * hg; pitch0 = 0.65 * pitch0 + 0.35 * hp; wh = max(wh, hw)
        else:
            speed = float(np.exp(c["log_rate_ratio"])); range_factor = float(np.clip(c["range_ratio"], 0.6, 2.2))
            gain = c["energy_delta"]; pitch0 = c["pitch"]; d_final = c["d_final"]; wh = c["whisper"]; tgt_range = None; tgt_final = None
            if calibrated:
                hp, hs, hg, hw = heuristic_direction(instruction)
                speed = 0.55 * speed + 0.45 * hs; gain = 0.55 * gain + 0.45 * hg; pitch0 = 0.55 * pitch0 + 0.45 * hp; wh = max(wh, hw)
        speed = float(np.clip(speed, 0.78, 1.28)); gain = float(np.clip(gain, -8, 8)); pitch0 = float(np.clip(pitch0, -5, 5))
        q = clean.rstrip().endswith("?"); ex = "!" in clean
        if "..." in clean: speed *= 0.94
        if safe:
            speed = float(np.clip(speed, 0.86, 1.18)); gain = float(np.clip(gain, -6, 6)); pitch0 = float(np.clip(pitch0, -3.0, 3.0))
        speed = float(np.clip(speed, 0.78, 1.28))
        # 1. rate via the base TTS speed input (no phase vocoder); re-render if it differs from 1.0
        if abs(speed - 1.0) > 0.03:
            y = np.asarray(self.tts.speak(clean, voice=base_voice, speed=float(np.clip(speed, 0.8, 1.2))), dtype=np.float32)
            bm = measure_audio(y, clean)
        else:
            y = y0
        f0, t, st, v, med, rng, base_fin = analyze_f0(y, engine=engine)
        # 2. style range/pitch/final contour
        boost = instruction_boost(instruction)
        if calibrated:
            if safe:
                range_factor = float(np.clip(1.05 + 0.22 * boost, 0.94, 1.30))
            else:
                range_factor = float(np.clip(1.14 + 0.42 * boost, 0.92, 1.95))
        elif mode == "design":
            range_factor = float(np.clip(tgt_range / max(0.25, rng), 0.55, 2.4))
        else:
            range_factor = float(np.clip(range_factor, 0.55, 2.4))
        if mode == "design":
            target_final = tgt_final
        else:
            target_final = base_fin + d_final
        if safe:
            target_final = float(np.clip(target_final, base_fin - 1.6, base_fin + 1.6))
        st2 = (med + pitch0) + (st - med) * range_factor
        # current final after style scaling
        stv = st2[v]; k = max(1, int(0.2 * len(stv)))
        cur_fin = float(np.mean(stv[-k:]) - np.mean(stv)) if len(stv) > 2 else 0.0
        dfin = float(target_final - cur_fin)
        if v.any():
            idx = np.where(v)[0]; ramp = np.linspace(0.0, 1.0, len(idx)) ** 2
            st2[idx] += dfin * ramp
        # 3. text-driven intonation / emphasis
        spans, onset, offset = word_spans(y, words, clean)
        times = t; arange = np.arange(len(y)) / SR
        emph_boost = np.zeros_like(times)
        energy_env = np.ones_like(y)
        # word-level marks (following punctuation)
        marks = []; pos = 0
        for w in words:
            j = clean.lower().find(w.lower(), pos); k = (j + len(w)) if j >= 0 else pos; pos = max(pos, k)
            m = ""
            while k < len(clean) and clean[k] in ".,?!": m += clean[k]; k += 1
            marks.append(m)
        for i, w in enumerate(words):
            t0, t1 = spans[i]
            e_amp = 1.8 if safe else 2.8; c_amp = 0.35 if safe else 0.55; e_gain = 0.38 if safe else 0.60
            if i in em_idx:
                emph_boost += bump(times, t0, t1, e_amp)
                energy_env += e_gain * bump(arange, t0, t1, 1.0, power=2.0)
            elif len(w) > 3 and w.lower() not in STOP:
                emph_boost += bump(times, t0, t1, c_amp)
                energy_env += 0.07 * bump(arange, t0, t1, 1.0, power=2.0)
            if "," in marks[i] and i < len(words) - 1:
                emph_boost += bump(times, t0, t1, 0.35 if safe else 0.55)
                energy_env += 0.05 * bump(arange, t0, t1, 1.0, power=2.0)
        st2 += emph_boost
        # clause-level question/exclamation/statement contours (internal punctuation too)
        clauses = []; start = 0
        for i, m in enumerate(marks):
            mk = next((c for c in m if c in ".?!"), "")
            if mk or i == len(words) - 1:
                clauses.append((start, i, mk)); start = i + 1
        for cs, ce, mk in clauses:
            if cs > ce or cs >= len(spans): continue
            t0 = spans[cs][0]; t1 = spans[ce][1]
            sel = v & (t >= t0) & (t <= t1)
            if not sel.any(): continue
            idxs = np.where(sel)[0]; n = max(1, int(0.28 * len(idxs)))
            if mk == "?":
                st2[idxs[-n:]] += np.linspace(0.0, 2.0 if safe else 2.8, n) ** 1.15
                energy_env += 0.14 * bump(arange, max(0.0, t1 - 0.45), t1 + 0.08, 1.0, power=2.0)
            elif mk == "!":
                st2[idxs[-n:]] += np.linspace(0.0, 0.8 if safe else 1.2, n) ** 1.15
                energy_env += 0.26 * bump(arange, max(0.0, t1 - 0.45), t1 + 0.08, 1.0, power=2.0)
            elif mk == "." and ce < len(words) - 1:
                st2[idxs[-n:]] += np.linspace(0.0, -0.55, n)
        if use_world:
            f0_new = (100.0 * (2.0 ** (st2 / 12.0))).astype(np.float64)
            f0_new[~v] = 0.0
            if engine == "praat":
                y2 = praat_resynth(y, t, f0_new, SR)
            else:
                y64 = np.asarray(y, dtype=np.float64)
                sp = pyworld.cheaptrick(y64, f0, t, SR); ap = pyworld.d4c(y64, f0, t, SR)
                y2 = pyworld.synthesize(f0_new, sp, ap, SR).astype(np.float32)
        else:
            y2 = y.copy()
        if len(energy_env) != len(y2):
            energy_env = np.interp(np.linspace(0, 1, len(y2)), np.linspace(0, 1, len(energy_env)), energy_env).astype(np.float32)
        y2 = y2 * energy_env * (10 ** (gain / 20.0))
        if safe:
            y2 = apply_whisper_soft(y2, wh, seed)
        else:
            y2 = apply_whisper(y2, wh, seed)
        pk = float(np.abs(y2).max())
        if pk > 1e-4: y2 = y2 * (0.9 / pk)
        # metrics
        f0n, tn, stn, vn, medn, rngn, finn = analyze_f0(y2)
        base_f0, _, _, _, _, _, _ = analyze_f0(y)
        info = {"mode": mode, "voice": base_voice, "clean_text": clean, "emphasis_words": [words[i] for i in em_idx], "question": q, "exclamation": ex,
                "chosen": {"speed": round(speed,3), "pitch_semi": round(pitch0,2), "range_factor": round(range_factor,2), "target_final": round(target_final,2) if target_final is not None else None, "gain_db": round(gain,2), "whisper": round(wh,2), "calibrated": calibrated, "safe": safe, "world": use_world, "engine": engine},
                "base": {"f0_med": round(float(np.median(base_f0[base_f0>0])) if (base_f0>0).any() else 0.0,1), "range_st": round(rng,2), "final_slope": round(base_fin,2), "duration": round(len(y)/SR,2)},
                "ours": {"f0_med": round(float(np.median(f0n[f0n>0])) if (f0n>0).any() else 0.0,1), "range_st": round(rngn,2), "final_slope": round(finn,2), "duration": round(len(y2)/SR,2)}}
        Path(out).parent.mkdir(parents=True, exist_ok=True); sf.write(out, y2, SR, subtype="PCM_16")
        return info

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--text", required=True); ap.add_argument("--instruction", required=True); ap.add_argument("--mode", default="design", choices=["design","direction"]); ap.add_argument("--voice", default=""); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--raw", action="store_true"); ap.add_argument("--unsafe", action="store_true"); ap.add_argument("--no-world", action="store_true"); ap.add_argument("--engine", default="praat", choices=["praat","harvest","dio"])
    a = ap.parse_args(); rt = ProsodyRuntime(); print(json.dumps(rt.render(a.text, a.instruction, a.out, a.mode, a.voice or None, a.seed, calibrated=not a.raw, safe=not a.unsafe, use_world=not a.no_world, engine=a.engine), indent=1))
