"""Paradee Voice: compact, controllable, offline TTS built from Paradee."""
from .api import ParadeeVoice, UnsupportedControlError, BackendError, SAMPLE_RATE, FIXED_VOICES_13
from .voice import Voice, save_voice, load_voice, VoiceFormatError, VOICE_FORMAT
from .tags import parse_expressive_text, Segment, TagError, required_capabilities, plain_text

__all__ = [
    "ParadeeVoice", "Voice", "save_voice", "load_voice", "VoiceFormatError", "VOICE_FORMAT",
    "UnsupportedControlError", "BackendError", "SAMPLE_RATE", "FIXED_VOICES_13",
    "parse_expressive_text", "Segment", "TagError", "required_capabilities", "plain_text",
]
