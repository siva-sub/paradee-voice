"""Public API for Paradee Voice (Phase 1).

The released Paradee-8M v1.3 backend is available now and fully offline. The
continuous reference/design backend is experimental and loads only when its
exported bundle is present; unsupported capabilities raise explicit errors
rather than silently ignoring controls.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .tags import TagError, parse_expressive_text, required_capabilities, plain_text
from .voice import Voice, load_voice, save_voice, file_sha256

SAMPLE_RATE = 24000
FIXED_VOICES_13 = ["af_heart", "bf_isabella", "am_puck", "bm_fable", "hf_alpha", "hm_omega", "ff_siwis", "em_alex"]


class UnsupportedControlError(NotImplementedError):
    """The loaded backend/model does not support a requested control."""


class BackendError(RuntimeError):
    pass


def _read_wav(path: str | Path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    return x, sr


class BaselineBackend:
    """Upstream Paradee-8M v1.3 ONNX backend (fixed voices, offline)."""

    name = "baseline"
    capabilities = {"speed", "pause"}

    def __init__(self, assets_dir: str | Path | None = None, quantized: bool = True, threads: int = 1,
                 g2p: str = "paradee"):
        from paradee import Paradee
        if assets_dir is None:
            assets_dir = Path(__file__).resolve().parents[2] / "assets/paradee_v13"
        assets_dir = Path(assets_dir)
        self.assets_dir = assets_dir
        name = "onnx/paradee_int8.onnx" if quantized else "onnx/paradee.onnx"
        self.model_path = assets_dir / name
        self.config_path = assets_dir / "config.json"
        self.cfg = json.load(open(self.config_path, encoding="utf-8"))
        self.tts = Paradee(version="1.3", quantized=quantized, model_path=str(self.model_path),
                           config_path=str(self.config_path), threads=threads, g2p=g2p)
        self.voices = list(self.cfg["voices"])

    def resolve_voice(self, voice) -> str:
        if isinstance(voice, Voice):
            if voice.kind != "fixed":
                raise BackendError("baseline backend only supports fixed Paradee voices; load the continuous backend for cloned/designed voices")
            vid = voice.voice_id
        else:
            vid = str(voice)
        if vid not in self.voices:
            raise ValueError(f"unknown voice {vid!r}; available: {', '.join(self.voices)}")
        return vid

    def speak(self, text: str | None = None, voice="af_heart", speed: float = 1.0,
              phonemes: str | None = None, direction: str | None = None, **kw) -> np.ndarray:
        vid = self.resolve_voice(voice)
        if direction:
            raise UnsupportedControlError(
                "natural-language direction is not trained in the baseline backend; "
                "use explicit speed/pause or load a direction-capable checkpoint")
        if phonemes is not None:
            return self.tts.generate_from_phonemes(phonemes, speed=speed, voice=vid)
        if text is None:
            raise ValueError("provide text or phonemes")
        if "[" not in text:
            return self.tts(text, speed=speed, voice=vid)
        segs = parse_expressive_text(text)
        caps = required_capabilities(segs)
        bad = caps - self.capabilities
        if bad:
            raise UnsupportedControlError(
                f"baseline backend cannot synthesise controls {sorted(bad)}; supported: {sorted(self.capabilities)}. "
                "Emotion, emphasis and paralinguistic events require a trained extension.")
        parts = []
        for seg in segs:
            if seg.kind == "speech":
                s = seg.controls.get("speed", speed)
                if seg.text:
                    parts.append(self.tts(seg.text, speed=s, voice=vid))
            elif seg.kind == "pause":
                parts.append(np.zeros(int(round(seg.pause_ms * SAMPLE_RATE / 1000)), dtype=np.float32))
            else:
                raise UnsupportedControlError(f"event {seg.event!r} is not supported by the baseline backend")
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class ParadeeVoice:
    """Unified high-level interface.

    Example (baseline, fully offline):
        model = ParadeeVoice()
        audio = model.speak("Hello, how are you today?", voice="af_heart")
        voice = model.load_voice("custom.paradee")     # fixed or exported continuous voice
    """

    def __init__(self, backend: str = "baseline", assets_dir=None, model_dir=None, quantized: bool = True,
                 threads: int = 1, g2p: str = "paradee"):
        self.backend_name = backend
        self.sample_rate = SAMPLE_RATE
        if backend == "baseline":
            self.backend = BaselineBackend(assets_dir=assets_dir, quantized=quantized, threads=threads, g2p=g2p)
        elif backend in ("continuous", "prototype"):
            from .continuous_runtime import ContinuousBackend
            self.backend = ContinuousBackend(model_dir=model_dir, assets_dir=assets_dir, threads=threads,
                                             g2p=g2p, quantized=quantized)
        else:
            raise ValueError(f"unknown backend {backend!r}; choose 'baseline' or 'continuous'")
        self.capabilities = set(self.backend.capabilities)

    # -- capability helpers ------------------------------------------------
    @property
    def voices(self):
        return getattr(self.backend, "voices", [])

    def capabilities_for_text(self, text: str) -> set[str]:
        segs = parse_expressive_text(text)
        return required_capabilities(segs)

    def check_supported(self, text: str, direction: str | None = None):
        caps = self.capabilities_for_text(text)
        if direction and "direction" not in self.capabilities:
            caps.add("direction")
        bad = caps - self.capabilities
        if bad:
            raise UnsupportedControlError(
                f"this checkpoint does not support {sorted(bad)}; supported: {sorted(self.capabilities)}. "
                "See docs/KNOWN_LIMITATIONS.md for the capability status.")

    # -- voice enrolment / design -----------------------------------------
    def clone_voice(self, reference_audio: str | Path, name: str = "", **metadata) -> Voice:
        if "clone" not in self.capabilities:
            raise UnsupportedControlError(
                "this backend/checkpoint does not support reference-audio cloning. "
                "Use backend='continuous' with an exported encoder bundle.")
        return self.backend.clone_voice(reference_audio, name=name, **metadata)

    def design_voice(self, description: str, seed: int = 42, name: str = "", **metadata) -> Voice:
        if "design" not in self.capabilities:
            raise UnsupportedControlError(
                "this backend/checkpoint does not support natural-language voice design yet. "
                "See docs/KNOWN_LIMITATIONS.md; design requires a trained description encoder.")
        return self.backend.design_voice(description, seed=seed, name=name, **metadata)

    # -- synthesis ---------------------------------------------------------
    def speak(self, text: str | None = None, voice="af_heart", direction: str | None = None, speed: float = 1.0,
              phonemes: str | None = None, **kw) -> np.ndarray:
        if direction:
            if "direction" not in self.capabilities:
                raise UnsupportedControlError(
                    "natural-language direction is not trained in this checkpoint. "
                    "Use explicit speed/pause or a direction-capable model.")
        if text is None and phonemes is None:
            raise ValueError("provide text or phonemes")
        if phonemes is None:
            self.check_supported(text, direction=direction)
        return self.backend.speak(text=text, voice=voice, speed=speed, phonemes=phonemes,
                                  direction=direction, **kw)

    # -- saving/loading ----------------------------------------------------
    def save_voice(self, voice: Voice, path: str | Path) -> Path:
        return save_voice(voice, path)

    def load_voice(self, path: str | Path) -> Voice:
        v = load_voice(path)
        if v.kind != "fixed" and self.backend_name == "baseline":
            raise BackendError("this voice file describes a cloned/designed voice; load the continuous backend")
        if v.kind == "fixed":
            self.backend.resolve_voice(v)
        return v
