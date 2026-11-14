"""Floating overlay widgets for the Blocks tab (peek card today; menus/tooltips later)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from textual.geometry import Region
from textual.widgets import Static

from context_palace.inspector import InspectorContent, inspector_height, render_inspector
from context_palace.tui_view import DARK_BG, DARK_INK, LIGHT_BG, LIGHT_INK, get_theme

PEEK_WIDTH = 54

BLOCKS_OVERLAY_CSS = f"""
BlocksScreen {{
    layers: base peek menu;
}}
#blocks-window {{
    layer: base;
}}
PeekCard {{
    layer: peek;
    overlay: screen;
    constrain: inside inflect;
    display: none;
    position: absolute;
    width: {PEEK_WIDTH};
    height: 8;
    padding: 0;
    border: none;
    background: {DARK_BG};
}}
BlocksScreen.theme-light PeekCard {{
    background: {LIGHT_BG};
}}
HoverTip {{
    layer: menu;
    overlay: screen;
    constrain: inside inflect;
    display: none;
    position: absolute;
    width: auto;
    height: auto;
    max-width: 60;
    padding: 0 1;
    border: none;
    color: {DARK_INK};
    background: {DARK_BG};
}}
BlocksScreen.theme-light HoverTip {{
    color: {LIGHT_INK};
    background: {LIGHT_BG};
}}
"""


def place_card(
    brick: Region, card_w: int, card_h: int, screen_w: int, screen_h: int, bounds: Optional[Region] = None
) -> Tuple[int, int]:
    """Screen (x, y) for a card beside `brick`: right of it, else left, else below/above; clamped on screen.

    With `bounds` (the brick's pane) a side that keeps the card inside the pane is preferred, so it doesn't cover the
    neighbouring pane.
    """
    max_x, max_y = max(0, screen_w - card_w), max(0, screen_h - card_h)
    y = max(0, min(brick.y, max_y))
    if bounds is not None:
        if brick.right + 1 + card_w <= bounds.right:
            return brick.right + 1, y
        if brick.x - card_w - 1 >= bounds.x:
            return brick.x - card_w - 1, y
    if brick.right + 1 + card_w <= screen_w:
        return brick.right + 1, y
    if brick.x - card_w - 1 >= 0:
        return brick.x - card_w - 1, y
    x = max(0, min(brick.x, max_x))  # no room at either side (narrow terminal): sit under / over the brick
    below = brick.bottom
    if below + card_h <= screen_h:
        return x, below
    return x, max(0, brick.y - card_h)


class PeekCard(Static):
    """Small floating inspector shown beside the selected brick. Never takes focus."""

    can_focus = False
    ALLOW_SELECT = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self.auto_links = False
        self.content_key: Optional[str] = None

    def show_for(
        self,
        content: InspectorContent,
        brick: Region,
        mode: str,
        screen_size: Tuple[int, int],
        origin: Tuple[int, int] = (0, 0),
        bounds: Optional[Region] = None,
    ) -> Region:
        """Render `content` and place the card next to `brick` (screen coords). Returns its screen region."""
        sw, sh = screen_size
        width = max(30, min(PEEK_WIDTH, sw - 2))
        height = min(inspector_height(content, width, compact=True), max(6, sh - 2))
        th = get_theme(mode)
        self.update(render_inspector(content, width, height, mode, th.bg, th.ink, th.ink_45, th.ink_16, compact=True))
        x, y = place_card(brick, width, height, sw, sh, bounds)
        self.styles.width = width
        self.styles.height = height
        self.styles.offset = (x - origin[0], y - origin[1])
        self.content_key = content.key
        self.display = True
        return Region(x, y, width, height)

    def hide(self) -> None:
        self.display = False
        self.content_key = None


class HoverTip(Static):
    """One-line tooltip shown near the pointer (full brick name / stratum size). Never takes focus."""

    can_focus = False
    ALLOW_SELECT = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", markup=False, **kwargs)
        self.text = ""

    def show_at(self, text: str, x: int, y: int, origin: Tuple[int, int] = (0, 0)) -> None:
        self.text = text
        self.update(text)
        self.styles.offset = (x - origin[0], y - origin[1])
        self.display = True

    def hide(self) -> None:
        self.display = False
        self.text = ""
