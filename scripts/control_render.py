#!/usr/bin/env python3
"""Render compact voice design/direction with the 8M Paradee base + tiny controller.

Modes:
  design    natural-language description -> predicted base voice + prosody controls
  direction natural-language direction on a chosen base voice -> prosody controls
The controller is a ~0.5M hashed-n-gram MLP trained from scratch on Breeze TTS 2
reference measurements.  It does NOT create new timbres; design picks from the
compact base's 4 English voices and applies pitch/rate/energy/whisper controls.
"""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from control_build import features, measure  # same repo scripts dir

ROOT = Path(__file__).resolve().parent.parent
SR = 24000


def apply_whisper(y: np.ndarray, strength: float, seed: int = 0) -> np.ndarray:
    if strength <= 0.05: return y
    from scipy.signal import butter, sosfilt
    s = float(np.clip(strength, 0, 1))
    hp = sosfilt(butter(2, 700, "highpass", fs=SR, output="sos"), y)
    rng = np.random.default_rng(seed)
    env = np.convolve(np.abs(y), np.ones(240) / 240, mode="same")
    noise = rng.standard_normal(len(y))
    noise = sosfilt(butter(2, [900, 7000], "bandpass", fs=SR, output="sos"), noise)
    noise *= env / (np.sqrt(np.mean(noise**2)) + 1e-9) * (np.sqrt(np.mean(y**2)) + 1e-9) * 0.55
    out = (1 - 0.55 * s) * y + 0.55 * s * hp + 0.45 * s * noise
    return out


def apply_controls(y: np.ndarray, pitch_semi: float, speed: float, gain_db: float, whisper: float, seed: int = 0) -> np.ndarray:
    import librosa
    y = np.asarray(y, dtype=np.float32)
    pitch_semi = float(np.clip(pitch_semi, -5.0, 5.0))
    speed = float(np.clip(speed, 0.78, 1.28))
    gain_db = float(np.clip(gain_db, -8.0, 8.0))
    if abs(speed - 1.0) > 0.03:
        y = librosa.effects.time_stretch(y=y, rate=speed)
    if abs(pitch_semi) > 0.1:
        y = librosa.effects.pitch_shift(y=y, sr=SR, n_steps=pitch_semi)
    y = apply_whisper(y, whisper, seed)
    y = y * (10 ** (gain_db / 20.0))
    peak = float(np.abs(y).max())
    if peak > 0.97: y = y * (0.97 / peak)
    return y.astype(np.float32)


class ControlRuntime:
    def __init__(self, model_dir="models/voice_control", assets_dir=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(Path(model_dir) / "controller.onnx"), providers=["CPUExecutionProvider"])
        meta = json.load(open(Path(model_dir) / "controller.pt.meta.json")) if Path(model_dir, "controller.pt.meta.json").exists() else {}
        self.voices = ["af_heart", "bf_isabella", "am_puck", "bm_fable"]
        self.stats = json.load(open("results/control/dataset.json"))["stats"]
        from paradee_voice import ParadeeVoice
        self.tts = ParadeeVoice(backend="baseline", assets_dir=assets_dir)

    def predict(self, instruction: str, mode: str):
        feat = features(instruction)[None, :].astype(np.float32)
        m = np.array([0.0 if mode == "design" else 1.0], dtype=np.float32)
        out = self.sess.run(None, {"features": feat, "mode": m})[0][0]
        if mode == "design":
            logits = out[:4]; voice = self.voices[int(np.argmax(logits))]
            return {"voice": voice, "pitch": float(out[4]), "rate": float(out[5]), "energy_offset": float(out[6]), "whisper": float(1 / (1 + np.exp(-out[7])))}
        return {"pitch": float(out[8]), "log_rate_ratio": float(out[9]), "energy_delta": float(out[10]), "whisper": float(1 / (1 + np.exp(-out[11])))}

    def render(self, text: str, instruction: str, out: str, mode="design", voice=None, seed=42, calibrated=True):
        c = self.predict(instruction, mode)
        base_voice = c["voice"] if mode == "design" else (voice or "af_heart")
        y = self.tts.speak(text, voice=base_voice, speed=1.0)
        bm = measure_audio(y, text)
        if mode == "design":
            speed = c["rate"] / max(0.2, bm["rate"])
            gain = (self.stats["rms_db_med"] + c["energy_offset"]) - bm["rms_db"]
            pitch, wh = c["pitch"], c["whisper"]
            if calibrated:
                hp, hs, hg, hw = heuristic_design(instruction)
                speed = 0.6 * speed + 0.4 * hs
                gain = 0.6 * gain + 0.4 * hg
                pitch = 0.6 * pitch + 0.4 * hp
                wh = max(wh, hw)
            y2 = apply_controls(y, pitch, speed, gain, wh, seed)
            info = {"mode": "design", "voice": base_voice, "target_rate": round(c["rate"], 2), "speed": round(float(np.clip(speed, 0.78, 1.28)), 3), "pitch_semi": round(float(np.clip(pitch, -5, 5)), 2), "gain_db": round(float(np.clip(gain, -8, 8)), 2), "whisper": round(float(wh), 2), "base": bm, "calibrated": calibrated}
        else:
            speed = float(np.exp(c["log_rate_ratio"]))
            pitch, gain, wh = c["pitch"], c["energy_delta"], c["whisper"]
            if calibrated:
                hp, hs, hg, hw = heuristic_direction(instruction)
                speed = 0.5 * speed + 0.5 * hs
                pitch = 0.5 * pitch + 0.5 * hp
                gain = 0.5 * gain + 0.5 * hg
                wh = max(wh, hw)
            y2 = apply_controls(y, pitch, speed, gain, wh, seed)
            info = {"mode": "direction", "voice": base_voice, "speed": round(float(np.clip(speed, 0.78, 1.28)), 3), "pitch_semi": round(float(np.clip(pitch, -5, 5)), 2), "gain_db": round(float(np.clip(gain, -8, 8)), 2), "whisper": round(float(wh), 2), "base": bm, "calibrated": calibrated}
        # common playback level for A/B listening (also keeps quiet whisper clips audible)
        pk = float(np.abs(y2).max())
        if pk > 1e-4: y2 = y2 * (0.85 / pk)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, y2, SR, subtype="PCM_16")
        info["out"] = out; info["duration"] = round(len(y2) / SR, 2)
        return info


def heuristic_direction(ins: str):
    s = ins.lower(); pitch = 0.0; speed = 1.0; gain = 0.0; wh = 0.0
    if re.search(r"whisper|耳语", s): wh = 0.9; speed = min(speed, 0.92); pitch -= 1.5; gain -= 2.0
    if re.search(r"sad|reflective|悲伤", s): pitch -= 1.2; speed = min(speed, 0.88); gain -= 1.5
    if re.search(r"serious|restrained|solemn|严肃", s): speed = min(speed, 0.9); gain -= 1.0; pitch -= 0.3
    if re.search(r"excited|cheerful|bright|energetic|兴奋|轻快", s): speed = max(speed, 1.12); pitch += 1.0; gain += 1.0
    if re.search(r"playful|auntie|dramatic|俏皮", s): speed = max(speed, 1.08); pitch += 1.5; gain += 1.0
    if re.search(r"angry|forceful|怒", s): speed = max(speed, 1.05); pitch += 1.0; gain += 1.5
    if re.search(r"newsreader|crisp|confident|主播", s): speed = min(speed, 0.96); pitch += 0.3; gain += 0.3
    if re.search(r"slowly|slow|缓慢", s): speed = min(speed, 0.86)
    if re.search(r"quickly|fast|稍快", s): speed = max(speed, 1.16)
    return pitch, speed, gain, wh


def heuristic_design(ins: str):
    s = ins.lower(); pitch = 0.0; speed = 1.0; gain = 0.0; wh = 0.0
    if re.search(r"old|elderly|老年|沧桑", s): pitch -= 2.0; speed *= 0.92
    if re.search(r"deep|gravelly|low|低沉|沙哑", s): pitch -= 2.0
    if re.search(r"child|young|teen|年轻|女孩|男孩", s): pitch += 0.8; speed *= 1.05
    if re.search(r"high|bright|cheerful|活泼|明亮|轻快", s): pitch += 1.0; gain += 0.8
    if re.search(r"whisper|耳语", s): wh = 0.85; speed *= 0.92; gain -= 1.5
    if re.search(r"sad|悲伤", s): pitch -= 1.0; speed *= 0.9; gain -= 1.0
    if re.search(r"angry|怒", s): pitch += 0.8; gain += 1.5; speed *= 1.05
    if re.search(r"newsreader|主播", s): speed *= 0.95
    if re.search(r"singapore|auntie", s): speed *= 1.05; pitch += 0.8; gain += 0.8
    return pitch, speed, gain, wh


def measure_audio(y: np.ndarray, text: str) -> dict:
    import librosa
    y = np.asarray(y, dtype=np.float32); dur = len(y) / SR
    f0, vflag, vprob = librosa.pyin(y, fmin=60, fmax=500, sr=SR, frame_length=2048, hop_length=256)
    f0v = f0[vflag & np.isfinite(f0)]
    words = len(re.findall(r"[A-Za-z']+", text))
    return {"duration": round(dur, 2), "f0_med": round(float(np.median(f0v)) if len(f0v) else 0.0, 2), "rate": round(words / max(dur, 0.1), 2), "rms_db": round(float(20 * np.log10(max(1e-9, float(np.sqrt(np.mean(y*y)))))), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True); ap.add_argument("--instruction", required=True)
    ap.add_argument("--mode", default="design", choices=["design", "direction"]); ap.add_argument("--voice", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rt = ControlRuntime()
    print(json.dumps(rt.render(a.text, a.instruction, a.out, a.mode, a.voice or None, a.seed), indent=1))
