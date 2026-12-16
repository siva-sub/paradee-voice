"""ONNX runtime for the continuous-conditioning pilot backend.

Bundle layout (`model_dir`):
  meta.json                 {feature_dim, encoder_id, ...}
  synthesis[_int8].onnx     inputs: input_ids[1,T], speed[1], features[1,D]; output: waveform
  encoder[_int8].onnx       input: mel[1,80,T]; output: L2-normalised embedding[1,192]
  (plus `encoder_meta.json` or meta fields for the encoder)

Capabilities: reference cloning (compact log-mel encoder + explicit acoustic
descriptors), deterministic speed, pauses. Design/direction/emotion/events are
not trained; requesting them raises UnsupportedControlError.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .voice import Voice, file_sha256
from .tags import parse_expressive_text, required_capabilities, plain_text

SR = 24000


class ContinuousBackend:
    name = "continuous"
    capabilities = {"clone", "speed", "pause"}

    def __init__(self, model_dir, assets_dir=None, threads: int = 1, g2p: str = "paradee", quantized: bool = True):
        if model_dir is None:
            raise RuntimeError("continuous backend requires model_dir pointing to the exported bundle (models/continuous_pilot)")
        self.model_dir = Path(model_dir)
        self.encoder_dir = self.model_dir.parent / "encoder"
        if not ((self.encoder_dir / "encoder.onnx").exists() or (self.encoder_dir / "encoder_int8.onnx").exists()):
            self.encoder_dir = self.model_dir  # flat bundle fallback
        meta_p = self.model_dir / "meta.json"
        if not meta_p.exists():
            raise RuntimeError(f"missing {meta_p}")
        self.meta = json.load(open(meta_p, encoding="utf-8"))
        self.feature_dim = int(self.meta.get("feature_dim", 290))
        self.threads = threads
        self.quantized = quantized
        self.assets_dir = Path(assets_dir) if assets_dir else Path(__file__).resolve().parents[2] / "assets/paradee_v13"
        self.cfg = json.load(open(self.assets_dir / "config.json", encoding="utf-8"))
        self.vocab = self.cfg["vocab"]
        self.voices = []
        self._sessions = {}
        self._g2p = None
        self._enc_meta = {}
        em = self.encoder_dir / "meta.json"
        if em.exists():
            self._enc_meta = json.load(open(em, encoding="utf-8"))

    # -- ONNX helpers ------------------------------------------------------
    def _session(self, key: str):
        import onnxruntime as ort
        if key in self._sessions:
            return self._sessions[key]
        if key == "synthesis":
            candidates = [self.model_dir / "synthesis_int8.onnx", self.model_dir / "synthesis.onnx"]
        elif key == "encoder":
            candidates = [self.encoder_dir / "encoder_int8.onnx", self.encoder_dir / "encoder.onnx"]
        else:
            raise ValueError(key)
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise RuntimeError(f"missing ONNX graph {key!r} under {self.model_dir} / {self.encoder_dir}")
        so = ort.SessionOptions(); so.intra_op_num_threads = self.threads; so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self._sessions[key] = sess
        return sess

    def _g2p_model(self):
        """English G2P only (misaki + Paradee's own fallback); no upstream baseline ONNX needed."""
        if self._g2p is None:
            from misaki import en
            from paradee.g2p import G2P
            own = G2P()
            self._g2p = en.G2P(trf=False, british=False, fallback=own.english_fallback(False), unk="")
        return self._g2p

    # -- enrolment ---------------------------------------------------------
    def encode_reference(self, reference_audio) -> np.ndarray:
        from .mel import logmel16k
        from .speaker_features import extract_descriptors, combine_features
        import soundfile as sf
        import librosa
        x, sr = sf.read(str(reference_audio), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        dur = len(x) / sr
        if dur < 1.0:
            raise ValueError(f"reference audio too short: {dur:.2f} s (need >= 2–3 s)")
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        mel = logmel16k(x16.astype(np.float32))
        emb = self._session("encoder").run(None, {"mel": mel[None].astype(np.float32)})[0][0]
        desc = extract_descriptors(x, sr=sr, fast_f0=False)
        return combine_features(emb, desc).astype(np.float32)

    def clone_voice(self, reference_audio, name: str = "", **metadata) -> Voice:
        feat = self.encode_reference(reference_audio)
        ref_hash = file_sha256(reference_audio)
        import soundfile as sf
        x, sr = sf.read(str(reference_audio), dtype="float32", always_2d=False)
        return Voice(kind="cloned", name=name or Path(reference_audio).stem, backend="continuous",
                     latent=feat.tolist(), reference_hashes=[ref_hash], reference_duration_s=len(x) / sr,
                     encoder_id=self._enc_meta.get("ckpt", "compact_encoder"), adapter_id="in-graph",
                     metadata={"source": "reference_audio", **metadata})

    def design_voice(self, *a, **kw):
        raise NotImplementedError("voice design is not trained/exported in the Phase-1 pilot; see docs/KNOWN_LIMITATIONS.md")

    # -- synthesis ---------------------------------------------------------
    def resolve_voice(self, voice) -> Voice:
        if isinstance(voice, Voice):
            if voice.kind == "fixed":
                raise RuntimeError("continuous backend requires a cloned/designed Voice; fixed voices use backend='baseline'")
            if voice.latent is None:
                raise RuntimeError("voice has no latent feature vector; re-enrol or use a compatible voice file")
            if len(voice.latent) != self.feature_dim:
                raise RuntimeError(f"voice latent dim {len(voice.latent)} != model feature_dim {self.feature_dim}")
            return voice
        raise ValueError("continuous backend requires a Voice object from clone_voice/load_voice")

    def _chunks(self, text: str):
        for s in re.split(r"(?<=[.!?…])\s+|\n+", text.strip()):
            if not s.strip():
                continue
            ps, _tokens = self._g2p_model()(s)
            while len(ps) > 510:
                cut = ps.rfind(" ", 0, 510); cut = cut if cut > 0 else 510
                yield ps[:cut]; ps = ps[cut:].lstrip()
            if ps:
                yield ps

    def _synth_ps(self, ps: str, feat: np.ndarray, speed: float) -> np.ndarray:
        ids = [0] + [self.vocab[c] for c in ps if c in self.vocab] + [0]
        feed = {"input_ids": np.array([ids], dtype=np.int64), "speed": np.array([speed], dtype=np.float32),
                "features": feat.reshape(1, -1).astype(np.float32)}
        return self._session("synthesis").run(None, feed)[0][0].astype(np.float32)

    def speak(self, text=None, voice=None, speed: float = 1.0, phonemes=None, direction=None, **kw):
        v = self.resolve_voice(voice)
        if direction:
            raise NotImplementedError("natural-language direction is not trained in the Phase-1 pilot")
        feat = np.asarray(v.latent, dtype=np.float32)
        if phonemes is not None:
            return self._synth_ps(phonemes, feat, speed)
        if text is None:
            raise ValueError("provide text or phonemes")
        if "[" not in text:
            return np.concatenate([self._synth_ps(ps, feat, speed) for ps in self._chunks(text)] or [np.zeros(0, np.float32)])
        segs = parse_expressive_text(text)
        bad = required_capabilities(segs) - self.capabilities
        if bad:
            from .api import UnsupportedControlError
            raise UnsupportedControlError(f"continuous pilot cannot synthesise {sorted(bad)}; supported: {sorted(self.capabilities)}")
        parts = []
        for seg in segs:
            if seg.kind == "speech":
                parts += [self._synth_ps(ps, feat, seg.controls.get("speed", speed)) for ps in self._chunks(seg.text)]
            elif seg.kind == "pause":
                parts.append(np.zeros(int(round(seg.pause_ms * SR / 1000)), dtype=np.float32))
            else:
                from .api import UnsupportedControlError
                raise UnsupportedControlError(f"event {seg.event!r} is not supported")
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
