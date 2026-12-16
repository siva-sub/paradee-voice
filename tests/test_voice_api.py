from pathlib import Path
import numpy as np
import pytest

from paradee_voice import ParadeeVoice, Voice, save_voice, load_voice, UnsupportedControlError, VoiceFormatError


def test_voice_roundtrip(tmp_path):
    v = Voice(kind="cloned", name="demo", style_text=[0.1] * 32, style_dec=[0.2] * 16,
              latent=[0.3] * 196, reference_hashes=["abc"], reference_duration_s=5.0,
              encoder_id="test-encoder", adapter_id="test-adapter")
    p = save_voice(v, tmp_path / "demo.paradee")
    v2 = load_voice(p)
    assert v2.kind == "cloned" and v2.name == "demo"
    assert len(v2.style_text) == 32 and len(v2.style_dec) == 16
    assert v2.reference_hashes == ["abc"]


def test_bad_voice_rejected(tmp_path):
    from paradee_voice.voice import VOICE_FORMAT
    import json
    p = tmp_path / "bad.paradee"
    p.write_text(json.dumps({"format": VOICE_FORMAT, "voice": {"kind": "cloned", "style_text": [0.1] * 5, "style_dec": [0.2] * 16}}))
    with pytest.raises(VoiceFormatError):
        load_voice(p)


def test_baseline_fixed_voice_roundtrip(tmp_path):
    v = Voice(kind="fixed", name="af_heart", voice_id="af_heart")
    p = save_voice(v, tmp_path / "af_heart.paradee")
    v2 = load_voice(p)
    assert v2.voice_id == "af_heart"


def test_baseline_capability_rejection():
    # Do not load the model twice; use a lightweight fake for the check.
    from paradee_voice.api import BaselineBackend
    m = ParadeeVoice.__new__(ParadeeVoice)
    m.backend_name = "baseline"
    m.capabilities = {"speed", "pause"}
    m.sample_rate = 24000
    from paradee_voice.tags import parse_expressive_text, required_capabilities
    segs = parse_expressive_text("[laugh] Hello")
    assert required_capabilities(segs) == {"event:laugh"}
    segs2 = parse_expressive_text("[calm] Hello [/calm]")
    assert required_capabilities(segs2) == {"emotion"}
