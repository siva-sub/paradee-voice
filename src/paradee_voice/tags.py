"""Inline expressive-tag parser for Paradee Voice.

The parser is deliberately separate from the acoustic model. It turns text with
inline controls into ordered segments and reports which capabilities a segment
requires, so a backend without trained support can reject the request instead
of silently reading tags aloud or pretending they worked.

Supported syntax (Phase-1 parser):
  [emotion=happy intensity=0.7] ... [/emotion]
  [happy] ... [/happy]                     shorthand emotion spans
  [calm] At first ... [/calm]
  [speed=slow] ... [/speed]                or speed=1.2 / 0.8
  [emphasis] ... [/emphasis]
  [pause=500ms] / [pause=0.5s]
  [laugh], [chuckle], [sigh], [breath], [gasp], [cough], [clears_throat],
  [whisper], [hesitation]                  standalone acoustic events

Events and emotion spans are *declared* capabilities; whether the loaded model
can synthesise them is decided by the backend.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

EMOTION_SHORTHANDS = {
    "happy", "sad", "calm", "angry", "excited", "surprised", "nervous",
    "whisper", "neutral", "tender", "reassuring", "cheerful",
}
EVENT_TAGS = {
    "laugh", "chuckle", "sigh", "breath", "gasp", "cough", "clears_throat",
    "whisper", "hesitation",
}
SPEED_WORDS = {"slow": 0.82, "slower": 0.82, "fast": 1.2, "faster": 1.2, "normal": 1.0}
_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_PAUSE_RE = re.compile(r"^(?:pause\s*=\s*)?(\d+(?:\.\d+)?)\s*(ms|s)$", re.I)
_SPEED_RE = re.compile(r"^(?:speed\s*=\s*)?([a-zA-Z]+|\d+(?:\.\d+)?)$")


class TagError(ValueError):
    """Malformed inline tag."""


def _clean(active):
    return {k: v for k, v in active.items() if v not in (None, False)}


@dataclass
class Segment:
    kind: str                     # "speech" | "event" | "pause"
    text: str = ""
    controls: dict = field(default_factory=dict)
    event: str | None = None
    pause_ms: int = 0

    def required_capabilities(self) -> set[str]:
        caps = set()
        if self.kind == "event":
            caps.add(f"event:{self.event}")
        if self.kind == "pause":
            caps.add("pause")
        if self.controls.get("speed") is not None:
            caps.add("speed")
        if self.controls.get("emotion") is not None:
            caps.add("emotion")
        if self.controls.get("emphasis"):
            caps.add("emphasis")
        return caps


def _parse_controls(arg: str):
    """Parse the inside of a tag. Returns (kind, payload)."""
    raw = arg.strip()
    low = raw.lower().replace("-", "_")
    # pause
    m = _PAUSE_RE.match(low)
    if m:
        val = float(m.group(1)); unit = m.group(2).lower()
        ms = int(round(val if unit == "ms" else val * 1000))
        return "pause", {"ms": ms}
    # event
    if low in EVENT_TAGS:
        return "event", {"name": low}
    # emotion=... [intensity=...]
    if low.startswith("emotion"):
        body = raw[len("emotion"):].lstrip("= ")
        parts = body.split()
        if not parts:
            raise TagError(f"empty emotion tag: [{arg}]")
        emo = parts[0].strip().lower()
        ctrl = {"emotion": emo}
        for p in parts[1:]:
            if "=" in p:
                k, v = p.split("=", 1)
                k = k.strip().lower(); v = v.strip()
                if k == "intensity":
                    try:
                        iv = float(v)
                    except ValueError:
                        raise TagError(f"bad intensity in [{arg}]")
                    if not 0.0 <= iv <= 1.0:
                        raise TagError(f"intensity out of range in [{arg}]")
                    ctrl["intensity"] = iv
                elif k == "speed":
                    ctrl["speed"] = _speed_value(v)
                elif k == "style":
                    ctrl["style"] = v
        return "open_emotion", ctrl
    # closing tag
    if low.startswith("/"):
        return "close", {"name": low[1:]}
    # speed
    if low.startswith("speed"):
        body = raw[len("speed"):].lstrip("= ")
        return "speed", {"speed": _speed_value(body)}
    # emphasis
    if low == "emphasis":
        return "open_emphasis", {}
    if low == "/emphasis":
        return "close_emphasis", {}
    # shorthand emotion
    if low in EMOTION_SHORTHANDS:
        if low == "whisper":
            # whisper can be a direction or an event; treat as an event only if standalone
            return "event", {"name": "whisper"}
        return "open_emotion", {"emotion": low}
    raise TagError(f"unknown inline tag [{arg}]")


def _speed_value(v: str) -> float:
    s = str(v).strip().lower()
    if s in SPEED_WORDS:
        return SPEED_WORDS[s]
    try:
        f = float(s)
    except ValueError:
        raise TagError(f"unknown speed value {v!r}")
    if not 0.25 <= f <= 2.5:
        raise TagError(f"speed out of range: {f}")
    return f


def parse_expressive_text(text: str) -> list[Segment]:
    """Parse text with inline tags into ordered segments.

    Speech outside tags becomes `speech` segments with active controls; tags
    themselves are never included in spoken text. Nested/overlapping emotion
    tags are rejected to keep span semantics unambiguous.
    """
    segments: list[Segment] = []
    active = {"emotion": None, "intensity": None, "speed": None, "emphasis": False}
    emotion_depth = 0
    emphasis_depth = 0
    pos = 0
    buf = []

    def flush():
        nonlocal buf
        s = "".join(buf).strip()
        if s:
            segments.append(Segment(kind="speech", text=s, controls=_clean(active)))
        buf = []

    for m in _TAG_RE.finditer(text):
        before = text[pos:m.start()]
        if before:
            buf.append(before)
        kind, payload = _parse_controls(m.group(1))
        if kind == "event":
            flush()
            segments.append(Segment(kind="event", event=payload["name"], controls=_clean(active)))
        elif kind == "pause":
            flush()
            segments.append(Segment(kind="pause", pause_ms=payload["ms"], controls=_clean(active)))
        elif kind == "open_emotion":
            flush()
            if emotion_depth:
                raise TagError("nested emotion spans are not supported")
            emotion_depth = 1
            active["emotion"] = payload["emotion"]
            active["intensity"] = payload.get("intensity", 0.7)
            if "speed" in payload:
                active["speed"] = payload["speed"]
        elif kind == "close":
            name = payload["name"]
            if name in ("emotion", active.get("emotion")):
                if not emotion_depth:
                    raise TagError(f"unmatched closing tag [{m.group(0)}]")
                flush(); emotion_depth = 0
                active["emotion"] = None; active["intensity"] = None
            elif name == "speed":
                flush(); active["speed"] = None
            elif name == "emphasis":
                if not emphasis_depth:
                    raise TagError("closing [/emphasis] without opening [emphasis]")
                flush(); emphasis_depth = 0; active["emphasis"] = False
            else:
                raise TagError(f"unmatched closing tag [{m.group(0)}]")
        elif kind == "open_emphasis":
            flush()
            if emphasis_depth:
                raise TagError("nested emphasis spans are not supported")
            emphasis_depth = 1; active["emphasis"] = True
        elif kind == "speed":
            flush()
            # [speed=...] acts as a persistent control until [/speed] or end;
            # this matches the global "speak faster" use in the API examples.
            active["speed"] = payload["speed"]
        else:
            raise TagError(f"unhandled tag [{m.group(0)}]")
        pos = m.end()
    tail = text[pos:]
    if tail:
        buf.append(tail)
    flush()
    if emotion_depth:
        raise TagError("unclosed emotion span")
    if emphasis_depth:
        raise TagError("unclosed emphasis span")
    # Merge adjacent speech segments with identical controls to avoid tiny chunks.
    merged = []
    for seg in segments:
        if merged and seg.kind == "speech" and merged[-1].kind == "speech" and merged[-1].controls == seg.controls:
            merged[-1].text = (merged[-1].text + " " + seg.text).strip()
        else:
            merged.append(seg)
    return merged


def required_capabilities(segments: list[Segment]) -> set[str]:
    caps = set()
    for s in segments:
        caps |= s.required_capabilities()
    return caps


def plain_text(segments: list[Segment]) -> str:
    """Join only linguistic speech segments (for validation/debugging)."""
    return " ".join(s.text for s in segments if s.kind == "speech").strip()
