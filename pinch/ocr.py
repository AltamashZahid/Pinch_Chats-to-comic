"""OCR each detected bubble with Tesseract and turn the screenshot into a dialogue."""
import os
import re
import shutil
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

from . import emoji as E
from .bubbles import _dominant_color, background_color, detect_bubbles
from .models import Box, Bubble, Message

SPEAKER_BY_SIDE = {"left": "them", "right": "me"}


def emoji_enabled() -> bool:
    """Emoji reading is parked (off by default) while the core comic builder is finished.
    PINCH_EMOJI=on turns it back on."""
    return os.environ.get("PINCH_EMOJI", "off").lower() in ("on", "1", "true", "yes")
MIN_CONFIDENCE = 60

_TIMESTAMP = re.compile(r"\s*\d{1,2}[:.]\d{2}\s*([ap]\.?m\.?)?\s*[✓✔vV/]*\s*$", re.IGNORECASE)
# WhatsApp prints the time inside each bubble and OCR garbles it: "1:05 am ✓✓" came out as
# "4.95 am yw", "1-06 am", "10h am YW". A time token must contain a digit ("Yes I am" stays).
# A time inside the text (two bubbles merged into one region) marks where one message ends.
_TIME_TOKEN = r"(?=\S*\d)[\dOoIl|]{1,2}\s?[:.\-h]?\s?[\dOoIl|]{0,2}\s*[ap]\.?[mn]\b\.?"
_GARBLED_TIME = re.compile(r"\s+" + _TIME_TOKEN + r"\s*[\u2713\u2714/a-zA-Z]{0,3}\s*$", re.IGNORECASE)
_SAID_TIME = re.compile(r"\b(at|by|till|until|around|before|after|from|to|@)\s*$", re.IGNORECASE)
_INNER_TIME = re.compile(r"\s+" + _TIME_TOKEN + r"\s*[\u2713\u2714/]*\s+(?=[A-Z])", re.IGNORECASE)
_WS = re.compile(r"\s+")


def _configure_tesseract() -> None:
    cmd = os.environ.get("PINCH_TESSERACT_CMD")
    if not cmd and not shutil.which("tesseract"):
        for candidate in (r"D:\Tesseract-OCR\tesseract.exe",
                          r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
            if os.path.exists(candidate):
                cmd = candidate
                break
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def tesseract_available() -> bool:
    _configure_tesseract()
    try:
        pytesseract.get_tesseract_version()
        return True
    except (pytesseract.TesseractNotFoundError, OSError):
        return False


def preprocess(crop: np.ndarray) -> np.ndarray:
    """Grayscale, upscale, binarise, and force dark text on a white background."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (binary == 0).mean() > 0.5:  # the bubble fill is the majority colour
        binary = 255 - binary
    return cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


def clean_text(raw: str) -> str:
    text = _WS.sub(" ", raw).strip()
    text = " ".join("I" if w == "|" else w for w in text.split())  # Tesseract reads a lone "I" as "|"
    for pattern in (_GARBLED_TIME, _TIMESTAMP):
        m = pattern.search(text)
        if m and not _SAID_TIME.search(text[:m.start()]):  # "see you at 5 pm" keeps its time
            text = text[:m.start()]
    return text.strip()


def split_merged(text: str) -> list[str]:
    """Two stacked bubbles that merged into one region read as "first 1:07 am Second": the
    time printed inside the first bubble marks the boundary."""
    return [t.strip() for t in _INNER_TIME.split(text) if t.strip()]


def bubble_emoji(crop: np.ndarray, fill) -> tuple[np.ndarray, list[str]]:
    """Recognise emoji in a bubble crop and paint them out so Tesseract doesn't read junk."""
    boxes = E.find_in_bubble(crop, fill)
    if not boxes:
        return crop, []
    crops = [E.crop_on_gray(crop, box, fill, pad=2) for box in boxes]
    found = [hit.char for hit in E.recognizer().recognise(crops) if hit]
    clean = crop.copy()
    for x, y, w, h in boxes:
        clean[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = fill
    return clean, found


@dataclass
class OcrLine:
    words: list[str]
    confs: list[float]
    top: int              # in bubble coordinates
    bottom: int
    contrast: float       # how far the strongest ink is from the line's own background

    @property
    def text(self) -> str:
        return " ".join(self.words)


@dataclass
class Quote:
    name: str
    text: str


def _ocr_lines(crop: np.ndarray, inset: int) -> list[OcrLine]:
    """Tesseract words grouped into lines, each with its position and ink contrast."""
    data = pytesseract.image_to_data(preprocess(crop), config="--psm 6",
                                     output_type=pytesseract.Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, w in enumerate(data["text"]):
        if w.strip() and float(data["conf"][i]) >= 0:
            groups.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(i)
    lines = []
    for idx in groups.values():
        # preprocess() upscaled 2x and added a 10 px border
        x0 = max(0, (min(data["left"][i] for i in idx) - 10) // 2)
        y0 = max(0, (min(data["top"][i] for i in idx) - 10) // 2)
        x1 = (max(data["left"][i] + data["width"][i] for i in idx) - 10) // 2 + 1
        y1 = (max(data["top"][i] + data["height"][i] for i in idx) - 10) // 2 + 1
        region = crop[y0:y1, x0:x1].reshape(-1, 3).astype(np.int16)
        contrast = 0.0
        if len(region):
            bg = _dominant_color(region)[0]
            contrast = float(np.percentile(np.abs(region - bg).max(axis=1), 97))
        lines.append(OcrLine([data["text"][i] for i in idx], [float(data["conf"][i]) for i in idx],
                             y0 + inset, y1 + inset, contrast))
    lines.sort(key=lambda ln: ln.top)
    return lines


def _quote_bar(bubble_img: np.ndarray, fill, line_h: float) -> tuple[int, int] | None:
    """Rows spanned by a reply's accent bar, if any.

    WhatsApp (and Telegram, Signal) draw a quoted message as a panel with a thin coloured bar
    down its left side. A column of the bar is one unbroken run of non-fill pixels taller than
    two text lines; letters are never that tall. Measured: 6 px wide, 90 px tall, beside 25 px
    lines on a 590 px wide screenshot."""
    h, w = bubble_img.shape[:2]
    far = np.abs(bubble_img.astype(np.int16) - np.asarray(fill, np.int16)).max(axis=2) > 35
    best = None
    for x in range(min(w, max(12, w // 6))):
        col = np.concatenate([[False], far[:, x], [False]])
        edges = np.flatnonzero(np.diff(col.astype(np.int8)))
        for r0, r1 in zip(edges[::2], edges[1::2]):
            if r0 >= 3 and r1 <= h - 3 and r1 - r0 >= 2.2 * line_h:  # not the bubble outline
                if best is None or r1 - r0 > best[1] - best[0]:
                    best = (int(r0), int(r1))
    return best


def _read_by_colour(strip: np.ndarray) -> str:
    """OCR a strip whose text differs from its background by hue more than by brightness: a
    reply's coloured sender name (purple on dark green or on blue keeps nearly the same
    luminance, so Otsu on grayscale erases it). Ink = pixels far from the strip's dominant
    colour; the accent bar (a column that is all ink) is blanked out."""
    if strip.size == 0:
        return ""
    bg = _dominant_color(strip.reshape(-1, 3))[0]
    ink = np.abs(strip.astype(np.int16) - bg.astype(np.int16)).max(axis=2) > 40
    ink[:, ink.mean(axis=0) > 0.8] = False
    binary = np.where(ink, 0, 255).astype(np.uint8)
    binary = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    binary = cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    data = pytesseract.image_to_data(binary, config="--psm 7", output_type=pytesseract.Output.DICT)
    words = [w for w, c in zip(data["text"], data["conf"]) if w.strip() and float(c) >= MIN_CONFIDENCE]
    return " ".join(words)


QUOTE_FADE = 0.75  # quoted text measured 0.63x the contrast of message text


def _is_time(text: str) -> bool:
    """A timestamp line ("1:05 am", garbled "4.95 am yw"): faded, but not a quote."""
    return clean_text("x " + text) == "x"


def _is_name(text: str) -> bool:
    return len(text) <= 30 and len(text.split()) <= 4 and not re.search(r"\d", text)


def split_quote(lines: list[OcrLine], bar: tuple[int, int] | None) -> tuple[list[OcrLine], Quote | None]:
    """Separate a reply's quote (sender name + quoted text) from the message itself.

    The quote always sits at the top of the bubble. Evidence, strongest first:
    1. lines beside the accent bar;
    2. otherwise, leading lines drawn in faded ink (quoted text is grey, the message is not),
       optionally after one short name line. Timestamps are faded too, but they end a bubble.
    Matching against earlier messages is not used: a message may repeat earlier text, and
    the quoted original is often scrolled off the screenshot."""
    if bar:
        r0, r1 = bar
        quoted = [ln for ln in lines if r0 - 4 <= (ln.top + ln.bottom) / 2 <= r1 + 4]
        body = [ln for ln in lines if (ln.top + ln.bottom) / 2 > r1 + 4]
    else:
        strong = max((ln.contrast for ln in lines), default=0.0)
        faded = [ln.contrast < QUOTE_FADE * strong and not _is_time(ln.text) for ln in lines]
        start = 1 if len(lines) > 2 and not faded[0] and _is_name(lines[0].text) and faded[1] else 0
        end = start
        while end < len(lines) and faded[end]:
            end += 1
        if end == start:
            return lines, None
        quoted, body = lines[:end], lines[end:]
    if not quoted or not body:
        return lines, None  # all of it is the message
    if len(quoted) == 1:
        return body, Quote("", clean_text(quoted[0].text))
    return body, Quote(clean_text(quoted[0].text), clean_text(" ".join(ln.text for ln in quoted[1:])))


def read_bubble(img: np.ndarray, bubble: Bubble) -> tuple[str, float, list[str], Quote | None]:
    """OCR one bubble. Returns (text, mean word confidence 0-100, emoji, quote of a reply)."""
    b = bubble.box
    inset = max(2, min(b.w, b.h) // 12)  # skip the rounded corners / outline
    crop = img[b.y + inset:b.bottom - inset, b.x + inset:b.right - inset]
    crop, emojis = bubble_emoji(crop, bubble.fill) if emoji_enabled() else (crop, [])
    lines = _ocr_lines(crop, inset)
    if not lines:
        return "", 0.0, emojis, None
    line_h = float(np.median([ln.bottom - ln.top for ln in lines]))
    whole = img[b.y:b.bottom, b.x:b.right]
    bar = None if bubble.fill_map is not None else _quote_bar(whole, bubble.fill, line_h)
    if bar:
        beside = [ln for ln in lines if bar[0] - 4 <= (ln.top + ln.bottom) / 2 <= bar[1] + 4]
        first = beside[0].top if beside else bar[1]
        if first - bar[0] >= 0.8 * line_h:  # the name line was lost in binarisation
            name = _read_by_colour(whole[bar[0]:first])
            if name:
                lines.insert(lines.index(beside[0]) if beside else len(lines),
                             OcrLine([name], [100.0], bar[0], first, 0.0))
    lines, quote = split_quote(lines, bar)
    confs = [c for ln in lines for c in ln.confs]
    text = clean_text(" ".join(ln.text for ln in lines))
    return text, sum(confs) / len(confs), emojis, quote


# Standalone emoji have no bubble vouching for them, and a false one invents a message.
# Measured: real big emoji matched the gallery at 0.96; profile pictures at 0.73-0.84.
LOOSE_MIN_SIMILARITY = 0.90


def loose_emoji(img: np.ndarray, bubbles: list[Bubble]) -> list[Message]:
    """Big emoji sent on their own (no bubble). Emoji on one row form one message.

    Only below the first bubble's top and above the last bubble's bottom, with some margin:
    above the chat is the app's header (its profile picture was "recognised" as 😃). With no
    bubbles there is no chat at all: a screenshot the detector failed on became a comic made
    of avatars read as emoji."""
    if not bubbles:
        return []
    bg = background_color(img)
    lefts = [b.box.x for b in bubbles if b.side == "left"]
    top = min(b.box.y for b in bubbles) - 3 * max(b.box.h for b in bubbles)
    bottom = max(b.box.bottom for b in bubbles) + 3 * max(b.box.h for b in bubbles)
    boxes = [b for b in E.find_loose(img, bg, [b.box for b in bubbles], min(lefts) if lefts else 0)
             if top <= b[1] and b[1] + b[3] <= bottom]
    if not boxes:
        return []
    fill = tuple(int(v) for v in bg)
    crops = [E.crop_on_gray(img, box, fill) for box in boxes]
    rows: list[list[tuple]] = []
    for box, hit in zip(boxes, E.recognizer().recognise(crops)):
        if not hit or hit.similarity < LOOSE_MIN_SIMILARITY:
            continue
        x, y, w, h = box
        row = next((r for r in rows if abs(r[0][0][1] - y) < h / 2), None)
        (row.append((box, hit)) if row is not None else rows.append([(box, hit)]))
    W = img.shape[1]
    out = []
    for row in rows:
        x0 = min(b[0] for b, _ in row); y0 = min(b[1] for b, _ in row)
        x1 = max(b[0] + b[2] for b, _ in row); y1 = max(b[1] + b[3] for b, _ in row)
        side = "right" if (W - x1) < x0 else "left"
        out.append(Message(SPEAKER_BY_SIDE[side], "", Box(x0, y0, x1 - x0, y1 - y0),
                           [hit.char for _, hit in sorted(row, key=lambda r: r[0][0])]))
    return out


def extract_dialogue(img: np.ndarray) -> list[Message]:
    """BGR screenshot -> ordered list of messages with speakers."""
    _configure_tesseract()
    messages = []
    bubbles = detect_bubbles(img)
    for bubble in bubbles:
        text, conf, emojis, quote = read_bubble(img, bubble)
        if conf < MIN_CONFIDENCE:  # kaomoji and leftovers OCR as low-confidence junk
            text = ""
        parts = split_merged(text) if text else [""]
        b = bubble.box
        for k, part in enumerate(parts):  # a merged pair becomes two messages, stacked
            box = Box(b.x, b.y + b.h * k // len(parts), b.w, b.h // len(parts))
            if part or emojis:
                m = Message(SPEAKER_BY_SIDE[bubble.side], part, box, emojis if k == len(parts) - 1 else [])
                if quote and k == 0:
                    m.reply_to, m.quoted = quote.name, quote.text
                messages.append(m)
    if emoji_enabled():
        messages += loose_emoji(img, bubbles)
    messages.sort(key=lambda m: (m.box.y, m.box.x))
    return messages


def load_image(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read image: {path}")
    return img
