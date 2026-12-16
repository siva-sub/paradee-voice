#!/usr/bin/env python3
"""Paradee Voice on-device voice encoding + local cloning (offline).

Encode a clean reference recording into a compact, reusable voice state on THIS
device; synthesize locally with our 7m-LCV Pocket TTS model.  No audio or text
leaves the device.  A reference quality gate rejects short/echoey/noisy clips
(the echo source we found in Breeze short targets/directions).

Examples:
  python scripts/ondevice_voice.py gate   --reference myvoice.wav
  python scripts/ondevice_voice.py encode --reference myvoice.wav --name myvoice --auto-window
  python scripts/ondevice_voice.py speak  --voice myvoice --text "Hello, this is my voice." --out hello.wav
  python scripts/ondevice_voice.py list
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, shutil, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "local_pocket_weights/ours7m_s250/config.yaml"
DEFAULT_VOICE_DIR = Path.home() / ".paradee_voice" / "voices"
MIN_SECONDS = 8.0       # echo/short-reference evidence: prefer 10-20 s
MAX_SECONDS = 30.0
RECOMMENDED = (10.0, 20.0)


def _read_audio(path: str, sr: int = 24000):
    import soundfile as sf, librosa
    y, orig = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if orig != sr: y = librosa.resample(y, orig_sr=orig, target_sr=sr)
    y = y.astype(np.float32)
    return y, sr


def _features(y, sr=24000):
    import librosa
    try:
        from paradee_voice.eval_metrics import hnr_diagnostic
    except Exception:
        hnr_diagnostic = None
    dur = len(y) / sr
    hop = int(0.02 * sr); n = max(1, len(y) // hop)
    rms = np.sqrt(np.mean(y[:n*hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    p95 = float(np.percentile(rms, 95)) + 1e-9
    speech = float(np.mean(rms > 0.12 * p95))
    clip = float(np.mean(np.abs(y) > 0.98))
    rms_db = float(20 * np.log10(max(1e-9, float(np.sqrt(np.mean(y*y))))))
    flat = float(np.mean(librosa.feature.spectral_flatness(S=np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2 + 1e-12)))
    echo = 0.0
    try:
        e = rms - rms.mean(); ac = np.correlate(e, e, "full")[len(e)-1:]; ac = ac / (ac[0] + 1e-9)
        lo, hi = int(0.04 / 0.02), int(0.30 / 0.02)
        if hi < len(ac): echo = float(np.max(ac[lo:hi]))
    except Exception:
        pass
    hnr = None
    try:
        if hnr_diagnostic is not None:
            hnr = float(hnr_diagnostic(y).get("hnr_2_4khz_db", 0.0))
    except Exception: pass
    return {"duration": round(dur, 2), "speech_ratio": round(speech, 2), "clipping": round(clip, 4), "rms_db": round(rms_db, 1), "spectral_flatness": round(flat, 4), "echo_score": round(echo, 2), "hnr_2_4khz_db": (round(hnr, 2) if hnr is not None else None)}


def gate(y, sr=24000, strict=True, utmos=False, min_seconds=MIN_SECONDS):
    f = _features(y, sr); reasons = []; warnings = []
    if f["duration"] < min_seconds:
        reasons.append(f"reference too short ({f['duration']} s < {min_seconds:.0f} s). Short/expressive references were the echo/identity problem; record 10-20 s clean speech.")
    if f["duration"] > MAX_SECONDS:
        reasons.append(f"reference too long ({f['duration']} s > {MAX_SECONDS:.0f} s); use --auto-window or trim to 10-20 s.")
    if f["clipping"] > 0.005: reasons.append(f"clipping ({f['clipping']*100:.1f}% samples); lower the gain.")
    if f["speech_ratio"] < 0.40: reasons.append(f"little speech ({f['speech_ratio']*100:.0f}% active); trim silence/noise.")
    if f["spectral_flatness"] > (0.30 if strict else 0.45): reasons.append(f"noisy/reverberant spectrum (flatness {f['spectral_flatness']}); record in a quiet, dry room.")
    if f["echo_score"] > 0.85: reasons.append(f"strong echo/reverb signature (echo {f['echo_score']}); record closer to the mic / add soft furnishings.")
    if f["hnr_2_4khz_db"] is not None and f["hnr_2_4khz_db"] < 1.0: warnings.append(f"low harmonicity ({f['hnr_2_4khz_db']} dB) — breathy/whispery or noisy; use a clear neutral voice for enrolment (or override for whisper style).")
    if f["rms_db"] < -35: warnings.append(f"very quiet ({f['rms_db']} dB); increase gain.")
    if f["rms_db"] > -10: warnings.append(f"very hot ({f['rms_db']} dB); risk of clipping.")
    if not (RECOMMENDED[0] <= f["duration"] <= RECOMMENDED[1]) and f["duration"] >= min_seconds:
        warnings.append(f"duration {f['duration']} s outside recommended 10-20 s; 10-20 s dry neutral references are the best identity/echo trade-off.")
    ut = None
    if utmos:
        try:
            from paradee_voice.eval_metrics import UTMOS22StrongScorer
            sc = UTMOS22StrongScorer(device="cuda" if os.environ.get("PARADEE_USE_CUDA") == "1" else "cpu")
            ut = round(float(sc.score_arrays([y], sr=sr)[0]), 2)
            if ut < 3.8: reasons.append(f"UTMOS22 {ut} < 3.8 (naturalness/echo gate).")
        except Exception as e:
            warnings.append(f"UTMOS check unavailable ({type(e).__name__}); heuristic gate used.")
    ok = len(reasons) == 0
    return {"pass": ok, "strict": strict, "features": f, "utmos22": ut, "reasons": reasons, "warnings": warnings}


def _best_window(y, sr, win=(10.0, 20.0)):
    """Slide 10-20 s windows and pick the cleanest (low flatness/echo, high speech)."""
    best = None
    dur = len(y) / sr; w = min(win[1], max(win[0], min(dur, 15.0)))
    if dur <= w: return y, 0.0, dur
    for start in np.arange(0.0, dur - w + 0.01, 1.0):
        seg = y[int(start*sr):int((start+w)*sr)]
        f = _features(seg, sr)
        score = f["speech_ratio"] - 1.2 * f["spectral_flatness"] - 0.8 * max(0.0, f["echo_score"] - 0.6) - 0.3 * f["clipping"]
        if best is None or score > best[0]: best = (score, float(start), seg, f)
    return best[2], best[1], best[1] + w


def _resolve_model_config(config_path: str, out_dir: Path):
    """Make local relative paths absolute so the tool works from any cwd/device."""
    import yaml
    cfg = yaml.safe_load(Path(config_path).read_text())
    cfg_dir = Path(config_path).resolve().parent if config_path else ROOT
    def _abs(p):
        if not p or os.path.isabs(p): return p
        for base in (cfg_dir, ROOT):
            cand = (base / p).resolve()
            if cand.exists(): return str(cand)
        return str((cfg_dir / p).resolve())
    for k in ("weights_path", "weights_path_without_voice_cloning"):
        cfg[k] = _abs(cfg.get(k))
    lt = cfg.get("flow_lm", {}).get("lookup_table", {})
    lt["tokenizer_path"] = _abs(lt.get("tokenizer_path"))
    out_dir.mkdir(parents=True, exist_ok=True); p = out_dir / "_model_config_resolved.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False)); return p


def _load_model(config_path: str, voice_dir: Path):
    from pocket_tts import TTSModel
    cfg = _resolve_model_config(config_path, voice_dir.parent)
    t = time.time(); model = TTSModel.load_model(config=str(cfg))
    return model, round(time.time() - t, 2)


def _voice_paths(voice_dir: Path, name: str):
    return voice_dir / f"{name}.safetensors", voice_dir / f"{name}.json"


def cmd_gate(a):
    y, sr = _read_audio(a.reference)
    g = gate(y, sr, strict=not a.loose, utmos=a.utmos, min_seconds=a.min_seconds)
    print(json.dumps(g, indent=1)); return 0 if g["pass"] else 2


def cmd_encode(a):
    y, sr = _read_audio(a.reference)
    window = None
    if a.auto_window or len(y) / sr > MAX_SECONDS:
        y, st, en = _best_window(y, sr, (a.window_min, a.window_max)); window = [round(st, 2), round(en, 2)]
    g = gate(y, sr, strict=not a.loose, utmos=a.utmos, min_seconds=a.min_seconds)
    if a.auto_window and not g["pass"]:
        print(json.dumps({"selected_window": window, "gate": g}, indent=1))
    if not g["pass"] and not a.force:
        print(json.dumps({"error": "reference rejected by quality gate", "selected_window": window, "gate": g, "hint": "use a quiet, dry 10-20 s recording; --force overrides (not recommended)"}, indent=1)); return 2
    from pocket_tts.models.model_state import export_model_state
    voice_dir = Path(a.voice_dir).expanduser(); voice_dir.mkdir(parents=True, exist_ok=True)
    model, load_s = _load_model(a.model_config, voice_dir)
    with tempfile.TemporaryDirectory() as td:
        refw = Path(td) / "ref.wav"
        import soundfile as sf; sf.write(refw, y, sr, subtype="PCM_16")
        t = time.time(); state = model.get_state_for_audio_prompt(str(refw), truncate=True); enc_s = round(time.time() - t, 2)
    sp, mp = _voice_paths(voice_dir, a.name); t = time.time()
    export_model_state(state, sp)
    digest = hashlib.sha256(open(sp, "rb").read()).hexdigest()[:16]
    meta = {"name": a.name, "state_sha256_16": digest, "reference_sha256_16": hashlib.sha256(open(a.reference, "rb").read()).hexdigest()[:16], "reference_filename": Path(a.reference).name, "encoded_seconds": g["features"]["duration"], "window": window, "gate": g, "model": Path(a.model_config).parent.name, "state_bytes": sp.stat().st_size, "model_load_seconds": load_s, "encode_seconds": enc_s, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    mp.write_text(json.dumps(meta, indent=1))
    print(json.dumps({"ok": True, "voice": a.name, "state": str(sp), "metadata": str(mp), "state_bytes": sp.stat().st_size, "gate_pass": g["pass"], "warnings": g["warnings"], "window": window, "load_seconds": load_s, "encode_seconds": enc_s}, indent=1)); return 0


def cmd_speak(a):
    voice_dir = Path(a.voice_dir).expanduser(); sp, mp = _voice_paths(voice_dir, a.voice)
    if not sp.exists(): raise SystemExit(f"voice {a.voice!r} not found in {voice_dir}; run encode first")
    import torch, soundfile as sf
    model, load_s = _load_model(a.model_config, voice_dir)
    state = model.get_state_for_audio_prompt(str(sp))
    torch.manual_seed(a.seed)
    t = time.time(); audio = model.generate_audio(state, a.text, copy_state=True).detach().cpu().numpy().squeeze(); gen_s = round(time.time() - t, 2)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); sf.write(out, audio, model.sample_rate, subtype="PCM_16")
    print(json.dumps({"ok": True, "voice": a.voice, "out": str(out), "seconds_audio": round(len(audio)/model.sample_rate, 2), "load_seconds": load_s, "generate_seconds": gen_s, "rtf": round(gen_s / max(0.01, len(audio)/model.sample_rate), 2), "offline": True}, indent=1)); return 0


def cmd_list(a):
    voice_dir = Path(a.voice_dir).expanduser(); rows = []
    if voice_dir.exists():
        for mp in sorted(voice_dir.glob("*.json")):
            m = json.loads(mp.read_text()); rows.append({"name": m.get("name"), "state": m.get("state_bytes"), "duration": m.get("encoded_seconds"), "pass": m.get("gate", {}).get("pass"), "created": m.get("created"), "model": m.get("model")})
    print(json.dumps({"voice_dir": str(voice_dir), "voices": rows}, indent=1)); return 0


def cmd_remove(a):
    voice_dir = Path(a.voice_dir).expanduser(); sp, mp = _voice_paths(voice_dir, a.voice)
    for p in (sp, mp):
        if p.exists(): p.unlink()
    print(json.dumps({"removed": a.voice, "voice_dir": str(voice_dir)}, indent=1)); return 0


def main():
    # local-only by default: no Hugging Face network calls for local configs
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice-dir", default=str(DEFAULT_VOICE_DIR))
    ap.add_argument("--model-config", default=str(DEFAULT_MODEL))
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gate"); g.add_argument("--reference", required=True); g.add_argument("--loose", action="store_true"); g.add_argument("--utmos", action="store_true"); g.add_argument("--min-seconds", type=float, default=MIN_SECONDS); g.set_defaults(func=cmd_gate)
    e = sp.add_parser("encode"); e.add_argument("--reference", required=True); e.add_argument("--name", required=True); e.add_argument("--auto-window", action="store_true"); e.add_argument("--window-min", type=float, default=RECOMMENDED[0]); e.add_argument("--window-max", type=float, default=RECOMMENDED[1]); e.add_argument("--loose", action="store_true"); e.add_argument("--utmos", action="store_true"); e.add_argument("--force", action="store_true"); e.add_argument("--min-seconds", type=float, default=MIN_SECONDS); e.set_defaults(func=cmd_encode)
    s = sp.add_parser("speak"); s.add_argument("--voice", required=True); s.add_argument("--text", required=True); s.add_argument("--out", required=True); s.add_argument("--seed", type=int, default=42); s.set_defaults(func=cmd_speak)
    l = sp.add_parser("list"); l.set_defaults(func=cmd_list)
    r = sp.add_parser("remove"); r.add_argument("--voice", required=True); r.set_defaults(func=cmd_remove)
    a = ap.parse_args(); raise SystemExit(a.func(a))


if __name__ == "__main__":
    main()
