import pytest
from paradee_voice.tags import parse_expressive_text, required_capabilities, plain_text, TagError


def test_plain_text_no_tags():
    segs = parse_expressive_text("Hello, how are you?")
    assert len(segs) == 1 and segs[0].kind == "speech"
    assert segs[0].text == "Hello, how are you?"
    assert required_capabilities(segs) == set()


def test_emotion_spans():
    segs = parse_expressive_text("[calm] At first, I did not think much of it. [/calm] [surprised] But then everything changed! [/surprised]")
    assert [s.text for s in segs] == ["At first, I did not think much of it.", "But then everything changed!"]
    assert segs[0].controls == {"emotion": "calm", "intensity": 0.7}
    assert segs[1].controls == {"emotion": "surprised", "intensity": 0.7}
    assert required_capabilities(segs) == {"emotion"}
    assert plain_text(segs) == "At first, I did not think much of it. But then everything changed!"


def test_intensity_and_speed_pause():
    segs = parse_expressive_text("[emotion=happy intensity=0.7] Hi there. [/emotion] [speed=slow] Wait. [pause=500ms] Done.")
    assert segs[0].controls["emotion"] == "happy" and segs[0].controls["intensity"] == pytest.approx(0.7)
    assert segs[1].kind == "speech" and segs[1].controls["speed"] == pytest.approx(0.82)
    assert segs[2].kind == "pause" and segs[2].pause_ms == 500
    assert "pause" in required_capabilities(segs) and "speed" in required_capabilities(segs)


def test_event_tags_are_not_spoken():
    segs = parse_expressive_text("[laugh] Wait, you actually did it?")
    assert segs[0].kind == "event" and segs[0].event == "laugh"
    assert segs[1].text == "Wait, you actually did it?"
    assert required_capabilities(segs) == {"event:laugh"}
    assert plain_text(segs) == "Wait, you actually did it?"


def test_emphasis():
    segs = parse_expressive_text("[emphasis] this is really important [/emphasis]")
    assert segs[0].text == "this is really important"
    assert segs[0].controls == {"emphasis": True}
    assert required_capabilities(segs) == {"emphasis"}


@pytest.mark.parametrize("bad", [
    "[emotion=happy] a [sad]b[/sad] [/emotion]",
    "[speed=99] x",
    "[unknown] x",
    "[emphasis] x",
    "[calm] x",
    "[pause=abc]",
])
def test_bad_tags_rejected(bad):
    with pytest.raises(TagError):
        parse_expressive_text(bad)
