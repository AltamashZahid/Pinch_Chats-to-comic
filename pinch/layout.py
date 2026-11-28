"""Assemble panel images into a comic page with emotion-shaped speech bubbles.

Bubble outlines are drawn as polygons around a superellipse (a rounded rectangle that
hugs the text better than an ellipse), with a radius modulation per bubble style:
spikes for anger, a starburst for surprise, a shaky edge for fear, a sagging bottom
for sadness.

Replies. When a message quotes an earlier one, its panel points back at it: a small inset
(1/4 of the width, 1/16 of the area) of the earlier panel when that message is in the comic,
or else a faded quote bubble sliding in from beyond the frame edge, because the original
was scrolled off the screenshot.
"""
import difflib
import math
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .render import RenderedPanel

PANEL = 512
GUTTER = 22
BORDER = 5
COLUMNS = 2
FONT_PATHS = [r"C:\Windows\Fonts\comicbd.ttf", r"C:\Windows\Fonts\comic.ttf", r"C:\Windows\Fonts\arial.ttf"]


def _font(size: int):
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _superellipse(t: float, a: float, b: float, n: float = 3.0) -> tuple[float, float]:
    c, s = math.cos(t), math.sin(t)
    return (a * math.copysign(abs(c) ** (2 / n), c), b * math.copysign(abs(s) ** (2 / n), s))


def bubble_outline(style: str, cx: float, cy: float, a: float, b: float) -> list[tuple[float, float]]:
    """Polygon for a bubble of the given style centred on (cx, cy) with semi-axes a, b."""
    spikes = {"jagged": (32, 1.16), "burst": (22, 1.42)}
    if style in spikes:
        count, out = spikes[style]
        pts = []
        for i in range(count * 2):
            t = math.pi * i / count
            x, y = _superellipse(t, a, b)
            k = out if i % 2 else 1.0
            pts.append((cx + x * k, cy + y * k))
        return pts

    pts = []
    for i in range(160):
        t = 2 * math.pi * i / 160
        x, y = _superellipse(t, a, b)
        k = 1.0
        if style == "wobbly":
            k = 1 + 0.045 * math.sin(9 * t) + 0.03 * math.sin(17 * t + 1)
        elif style == "wavy":
            k = 1 + 0.05 * math.sin(14 * t)
        elif style == "droopy" and y > 0:
            y *= 1 + 0.35 * (y / b) ** 4      # bottom edge sags
        pts.append((cx + x * k, cy + y * k))
    return pts


def _wrap(text: str, font, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    for width in range(28, 6, -2):
        lines = textwrap.wrap(text, width) or [text]
        if max(draw.textlength(l, font=font) for l in lines) <= max_width:
            return lines
    return textwrap.wrap(text, 6)


EMOJI_FONT = r"C:\Windows\Fonts\seguiemj.ttf"


def _emoji_font(size: int):
    try:
        return ImageFont.truetype(EMOJI_FONT, size)
    except OSError:
        return None


def draw_bubble(img: Image.Image, text: str, style: str, side: str, top: int, scale: int = 1,
                emoji: list[str] | None = None) -> int:
    """Draw one bubble near the top of a panel. Returns the y where the next bubble may start.
    `scale` > 1 when drawing on a supersampled canvas (PIL polygons aren't anti-aliased).
    Emoji are drawn in colour on their own row under the text."""
    draw = ImageDraw.Draw(img)
    font = _font(22 * scale)
    lines = _wrap(text, font, int(img.width * 0.5), draw) if text else []
    line_h = font.getbbox("Ag")[3] + 4 * scale
    efont = _emoji_font(26 * scale) if emoji else None
    erow = "".join(emoji[:6]) if efont else ""
    ew = draw.textlength(erow, font=efont, embedded_color=True) if erow else 0
    eh = efont.getbbox("😀")[3] + 4 * scale if erow else 0
    tw = max([draw.textlength(l, font=font) for l in lines] + [ew, 20 * scale])
    th = line_h * len(lines) + eh
    a, b = tw / 2 * 1.18 + 16 * scale, th / 2 * 1.3 + 12 * scale
    reach = 1.42 if style == "burst" else 1.16 if style == "jagged" else 1.1
    cx = 14 * scale + a * reach if side == "left" else img.width - 14 * scale - a * reach
    cy = top + b * reach
    stroke = 3 * scale

    # Tail points down toward the speaker's side of the panel.
    tail_x = cx - a * 0.3 if side == "left" else cx + a * 0.3
    tail = [(tail_x - 12 * scale, cy + b * 0.7), (tail_x + 12 * scale, cy + b * 0.7),
            (tail_x + (-30 if side == "left" else 30) * scale, cy + b + 34 * scale)]
    outline = bubble_outline(style, cx, cy, a, b)
    draw.polygon(tail, fill="white", outline="black", width=stroke)
    draw.polygon(outline, fill="white", outline="black", width=stroke)
    draw.polygon([(x, y - stroke) for x, y in tail[:2]] + [tail[2]], fill="white")  # hide seam

    y = cy - th / 2
    for line in lines:
        draw.text((cx - draw.textlength(line, font=font) / 2, y), line, font=font, fill="black")
        y += line_h
    if erow:
        draw.text((cx - ew / 2, y), erow, font=efont, embedded_color=True)
    return int(cy + b * reach + 34 * scale)


def two_beats(first: Image.Image, second: Image.Image, scale: int = 1) -> Image.Image:
    """One frame split down the middle: the centre half of each image (characters are drawn
    centred), first beat left, the reveal right, with a gutter between."""
    w, h = first.size
    q, gap = w // 4, 5 * scale
    out = Image.new("RGB", (w, h), "white")
    out.paste(first.crop((q, 0, q + w // 2, h)), (0, 0))
    out.paste(second.crop((q, 0, q + w // 2, h)), (w // 2, 0))
    d = ImageDraw.Draw(out)
    d.rectangle([w // 2 - gap, 0, w // 2 + gap, h], fill="white")
    for x in (w // 2 - gap, w // 2 + gap):
        d.line([(x, 0), (x, h)], fill="black", width=2 * scale)
    return out


INSET = PANEL // 4


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def same_message(quoted: str, text: str) -> bool:
    """The quote OCR'd from a reply vs. the original message. Quoted text is faded and small,
    so OCR differs by a letter or two; a long quote may also be cut off with an ellipsis."""
    q, t = _norm(quoted), _norm(text)
    if not q or not t:
        return False
    if len(q) >= 8 and (t.startswith(q) or q.startswith(t) and len(t) >= 8):
        return True
    return difflib.SequenceMatcher(None, q, t).ratio() >= 0.8


def replied_panel(panels: list[RenderedPanel], i: int, quoted: str) -> int | None:
    """Index of the latest earlier panel containing the quoted message."""
    for j in range(i - 1, -1, -1):
        if any(same_message(quoted, line.text) for line in panels[j].panel.lines):
            return j
    return None


def draw_inset(art: Image.Image, source: Image.Image, side: str) -> None:
    """The replied-to panel, small, in a bottom corner: on the side away from the speaker's
    bubbles, so the quote sits where the eye ends up."""
    m = 12
    thumb = source.resize((INSET, INSET), Image.LANCZOS)
    x = m if side == "left" else art.width - INSET - m
    y = art.height - INSET - m
    d = ImageDraw.Draw(art)
    d.rectangle([x - 4, y - 4, x + INSET + 3, y + INSET + 3], fill="white", outline="black", width=3)
    art.paste(thumb, (x, y))


def draw_offscreen_quote(art: Image.Image, quoted: str, name: str, side: str) -> None:
    """A faded bubble cut off by the frame edge on `side`: it comes from outside the panel,
    like the original came from outside the screenshot."""
    d = ImageDraw.Draw(art)
    font = _font(17)
    label = _font(14)
    text = quoted if len(quoted) <= 70 else quoted[:67].rsplit(" ", 1)[0] + "..."
    lines = _wrap(f"“{text}”", font, int(art.width * 0.5), d)[:3]
    line_h = font.getbbox("Ag")[3] + 3
    tw = max(d.textlength(l, font=font) for l in lines)
    head = name if name and name.lower() != "you" else ""
    h = line_h * len(lines) + 18 + (16 if head else 0)
    w = int(tw) + 60
    y1 = art.height - 14
    y0 = y1 - h
    x0, x1 = (-30, w - 30) if side == "left" else (art.width - w + 30, art.width + 30)
    d.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=(236, 236, 236), outline=(120, 120, 120), width=2)
    tx = (x0 + 44) if side == "left" else (x0 + 16)
    ty = y0 + 9
    if head:
        d.text((tx, ty), head, font=label, fill=(90, 90, 90))
        ty += 16
    for l in lines:
        d.text((tx, ty), l, font=font, fill=(100, 100, 100))
        ty += line_h


def compose_page(panels: list[RenderedPanel], out_path: Path) -> Path:
    rows = math.ceil(len(panels) / COLUMNS)
    cols = min(COLUMNS, len(panels))
    W = cols * PANEL + (cols + 1) * GUTTER
    H = rows * PANEL + (rows + 1) * GUTTER
    page = Image.new("RGB", (W, H), "white")
    done: list[Image.Image] = []  # finished panels, for reply insets
    for i, rp in enumerate(panels):
        ss = 2  # supersample for smooth bubble outlines
        art = Image.open(rp.image).convert("RGB").resize((PANEL * ss, PANEL * ss), Image.LANCZOS)
        if rp.reveal_image is not None:
            art = two_beats(art, Image.open(rp.reveal_image).convert("RGB").resize(art.size, Image.LANCZOS), ss)
        top = 10 * ss
        for line in rp.panel.lines:
            # A two-beat panel shows only the speaker: the words go over beat one.
            side = "left" if rp.reveal_image is not None else "right" if line.speaker == "me" else "left"
            top = draw_bubble(art, line.text, line.bubble, side, top, scale=ss, emoji=line.emoji)
        art = art.resize((PANEL, PANEL), Image.LANCZOS)
        clean = art.copy()
        reply = next((l for l in rp.panel.lines if l.quoted), None)
        if reply is not None:
            # Opposite the speaker's bubbles; an off-screen original enters from its own side.
            away = "left" if reply.speaker == "me" else "right"
            j = replied_panel(panels, i, reply.quoted)
            if j is not None:
                draw_inset(art, done[j], away)
            else:
                origin = "right" if reply.reply_to.lower() == "you" else away
                draw_offscreen_quote(art, reply.quoted, reply.reply_to, origin)
        done.append(clean)
        r, c = divmod(i, COLUMNS)
        in_row = min(COLUMNS, len(panels) - r * COLUMNS)
        offset = (cols - in_row) * (PANEL + GUTTER) // 2  # centre a short last row
        x, y = offset + GUTTER + c * (PANEL + GUTTER), GUTTER + r * (PANEL + GUTTER)
        page.paste(art, (x, y))
        ImageDraw.Draw(page).rectangle([x - BORDER // 2, y - BORDER // 2, x + PANEL + BORDER // 2,
                                        y + PANEL + BORDER // 2], outline="black", width=BORDER)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    page.save(out_path)
    return out_path
