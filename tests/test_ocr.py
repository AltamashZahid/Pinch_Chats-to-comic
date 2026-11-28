import pytest

from pinch.ocr import clean_text, extract_dialogue, tesseract_available
from tests.synth import THEMES, render_chat

needs_tesseract = pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")

CHAT = [
    ("left", "did you finish the report"),
    ("right", "not yet, almost done"),
    ("left", "the deadline is today"),
]


@pytest.mark.parametrize("raw, expected", [
    ("hello there 10:42 pm", "hello there"),
    ("see you\nsoon 9:05 ✓✓", "see you soon"),
    ("meet at 5:30 then?", "meet at 5:30 then?"),
    ("  lots   of\n\nspace ", "lots of space"),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


@needs_tesseract
@pytest.mark.parametrize("theme", list(THEMES))
def test_extracts_speakers_and_text(theme):
    messages = extract_dialogue(render_chat(CHAT, theme))
    assert [m.speaker for m in messages] == ["them", "me", "them"]
    assert [m.text.lower() for m in messages] == [t for _, t in CHAT]


# --- replies: the quote is found by how it looks, not by matching earlier messages ---------

@needs_tesseract
@pytest.mark.parametrize("theme", list(THEMES))
def test_reply_quote_is_split_off_when_original_is_on_screen(theme):
    chat = [("left", "the deadline is today"),
            ("right", "which one", ("Rahul", "the deadline is today"))]
    messages = extract_dialogue(render_chat(chat, theme))
    assert [m.text.lower() for m in messages] == ["the deadline is today", "which one"]
    assert messages[1].reply_to == "Rahul"
    assert messages[1].quoted.lower() == "the deadline is today"


@needs_tesseract
@pytest.mark.parametrize("theme", list(THEMES))
def test_reply_quote_is_split_off_when_original_is_scrolled_away(theme):
    chat = [("left", "lunch at two?", ("You", "are you free tomorrow")), ("right", "sure")]
    messages = extract_dialogue(render_chat(chat, theme))
    assert [m.text.lower() for m in messages] == ["lunch at two?", "sure"]
    assert messages[0].reply_to == "You"
    assert messages[0].quoted.lower() == "are you free tomorrow"


@needs_tesseract
def test_faded_quote_without_accent_bar_is_still_split_off():
    chat = [("right", "which one", ("Rahul", "the deadline is today"))]
    [m] = extract_dialogue(render_chat(chat, "whatsapp_dark", quote_bar=False))
    assert m.text.lower() == "which one"
    assert m.quoted.lower() == "the deadline is today"


@needs_tesseract
def test_message_repeating_earlier_text_is_not_cut():
    """The old rule cut any message containing an earlier one: this became "then?"."""
    chat = [("left", "see you at the station"), ("right", "see you at the station then?")]
    messages = extract_dialogue(render_chat(chat))
    assert [m.text.lower() for m in messages] == ["see you at the station", "see you at the station then?"]
    assert not any(m.quoted for m in messages)
