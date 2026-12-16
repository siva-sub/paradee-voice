"""Serialisable voice representations for Paradee Voice.

A `Voice` is either:
  - `fixed`: one of the released Paradee voices (voice index/name), or
  - `cloned`: a speaker latent + native styles enrolled from reference audio, or
  - `designed`: a speaker latent + native styles sampled from a description.

`save_voice`/`load_voice` use plain JSON (no pickle) so a voice file is small,
auditable and portable. The file is versioned; style dimensions and encoder
identities are checked on load.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

VOICE_FORMAT = "paradee-voice/v1"


class VoiceFormatError(ValueError):
    pass


@dataclass
class Voice:
    kind: str                                  # fixed | cloned | designed
    name: str = ""
    backend: str = "baseline"                  # baseline | continuous
    voice_id: str | None = None                # for fixed voices
    style_text: list[float] | None = None      # 32-d native text style
    style_dec: list[float] | None = None       # 16-d native decoder style
    latent: list[float] | None = None          # feature/z vector (optional)
    description: str | None = None
    seed: int | None = None
    reference_hashes: list[str] = field(default_factory=list)
    reference_duration_s: float | None = None
    encoder_id: str | None = None
    adapter_id: str | None = None
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    version: str = VOICE_FORMAT
    metadata: dict = field(default_factory=dict)

    def validate(self):
        if self.kind not in ("fixed", "cloned", "designed"):
            raise VoiceFormatError(f"unknown voice kind {self.kind!r}")
        if self.kind == "fixed":
            if not self.voice_id:
                raise VoiceFormatError("fixed voice needs voice_id")
            return
        if self.latent is None:
            if self.style_text is None or len(self.style_text) != 32:
                raise VoiceFormatError("cloned/designed voice needs style_text[32] or latent")
            if self.style_dec is None or len(self.style_dec) != 16:
                raise VoiceFormatError("cloned/designed voice needs style_dec[16] or latent")
        else:
            if not self.latent:
                raise VoiceFormatError("empty latent")
            if self.style_text is not None and len(self.style_text) != 32:
                raise VoiceFormatError("style_text must be 32-d if present")
            if self.style_dec is not None and len(self.style_dec) != 16:
                raise VoiceFormatError("style_dec must be 16-d if present")
        if self.kind == "designed" and not self.description:
            raise VoiceFormatError("designed voice needs description")

    def to_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        obj = cls(**{k: v for k, v in d.items() if k in known})
        if extra:
            obj.metadata = {**obj.metadata, **extra}
        obj.validate()
        return obj


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_voice(voice: Voice, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": VOICE_FORMAT, "voice": voice.to_dict()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def load_voice(path: str | Path) -> Voice:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != VOICE_FORMAT:
        raise VoiceFormatError(f"unsupported voice file format {payload.get('format')!r}")
    return Voice.from_dict(payload["voice"])
