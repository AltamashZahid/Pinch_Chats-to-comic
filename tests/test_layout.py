import math

import numpy as np
from PIL import Image

from pinch.layout import COLUMNS, GUTTER, PANEL, bubble_outline, compose_page, draw_bubble
from pinch.render import RenderedPanel
from pinch.scenes import Line, Panel


def _radii(style):
    pts = bubble_outline(style, 0, 0, 100, 50)
    return [math.hypot(x, y) for x, y in pts]


def test_burst_reaches_further_than_round():
    assert max(_radii("burst")) > max(_radii("jagged")) > max(_radii("round"))


def test_droopy_sags_below_round():
    low = lambda style: max(y for _, y in bubble_outline(style, 0, 0, 100, 50))
    assert low("droopy") > low("round")
    top = lambda style: min(y for _, y in bubble_outline(style, 0, 0, 100, 50))
    assert top("droopy") == top("round")  # only the bottom changes


def test_bubbles_stack_downward_and_stay_inside():
    img = Image.new("RGB", (512, 512), "gray")
    y1 = draw_bubble(img, "first message here", "round", "left", 10)
    y2 = draw_bubble(img, "a much longer second message that has to wrap onto lines", "jagged", "right", y1)
    assert 10 < y1 < y2 < 512
    arr = np.array(img)
    assert (arr[:, :8] == 128).all() and (arr[:, -8:] == 128).all()  # margins untouched


def _panel(tmp_path, i):
    path = tmp_path / f"p{i}.png"
    Image.new("RGB", (512, 512), (40 * i, 90, 140)).save(path)
    return RenderedPanel(Panel([Line("me", "hi", "surprise", 1.0)], "me"), path, "generated", 0.0)


def test_page_size_and_centred_last_row(tmp_path):
    panels = [_panel(tmp_path, i) for i in range(3)]
    out = compose_page(panels, tmp_path / "page.png")
    page = np.array(Image.open(out))
    assert page.shape[1] == COLUMNS * PANEL + (COLUMNS + 1) * GUTTER
    assert page.shape[0] == 2 * PANEL + 3 * GUTTER
    # Third panel sits in the middle of the second row, so the row's left edge is blank.
    row2_y = 2 * GUTTER + PANEL + PANEL // 2
    assert (page[row2_y, :GUTTER + PANEL // 4] == 255).all()


# --- replies -------------------------------------------------------------------------------

from pinch.layout import INSET, replied_panel, same_message  # noqa: E402


def _solid(tmp_path, name, colour):
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (PANEL, PANEL), colour).save(path)
    return path


def test_same_message_tolerates_ocr_slips_and_cut_quotes():
    assert same_message("Jab hum bags and zines denge tab", "Jab hum bags and zines denge tab stickers bhi de denge.")
    assert same_message("the deadIine is today", "the deadline is today")
    assert not same_message("see you", "the deadline is today")


def test_reply_points_at_latest_earlier_panel_with_the_quote(tmp_path):
    img = _solid(tmp_path, "a", "white")
    panels = [RenderedPanel(Panel([Line("them", t)], focus="them"), img, "generated", 0.0)
              for t in ("the deadline is today", "ok", "the deadline is today")]
    panels.append(RenderedPanel(Panel([Line("me", "which one", quoted="the deadline is today")]), img, "generated", 0.0))
    assert replied_panel(panels, 3, "the deadline is today") == 2
    assert replied_panel(panels, 3, "something never said") is None


def test_reply_panel_gets_inset_of_the_replied_panel(tmp_path):
    red, blue = _solid(tmp_path, "red", (255, 0, 0)), _solid(tmp_path, "blue", (0, 0, 255))
    panels = [RenderedPanel(Panel([Line("them", "the deadline is today")], focus="them"), red, "generated", 0.0),
              RenderedPanel(Panel([Line("me", "which one", reply_to="Rahul", quoted="the deadline is today")]),
                            blue, "generated", 0.0)]
    page = np.array(Image.open(compose_page(panels, tmp_path / "page.png")).convert("RGB")).astype(int)
    # second panel, bottom-left corner (away from "me" bubbles on the right): red inset
    x0 = GUTTER + PANEL + GUTTER
    y = GUTTER + PANEL - 12 - INSET // 2
    assert tuple(page[y, x0 + 12 + INSET // 2]) == (255, 0, 0)
    assert tuple(page[y, x0 + PANEL - 30]) == (0, 0, 255)


def test_reply_to_offscreen_message_draws_grey_quote_at_frame_edge(tmp_path):
    blue = _solid(tmp_path, "blue", (0, 0, 255))
    panels = [RenderedPanel(Panel([Line("me", "which one", reply_to="Rahul", quoted="scrolled away")]),
                            blue, "generated", 0.0)]
    page = np.array(Image.open(compose_page(panels, tmp_path / "page.png")).convert("RGB")).astype(int)
    left_edge = page[GUTTER + PANEL - 40, GUTTER + 4]       # bubble enters from the left edge
    assert abs(left_edge[0] - left_edge[2]) < 10 and left_edge[0] > 200  # light grey, not blue
