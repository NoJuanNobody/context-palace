"""Floating overlay widgets for the Blocks tab (peek card today; menus/tooltips later)."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from rich.text import Text
from textual.geometry import Region, Size
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Static

from context_palace.blocks import lake_geometry, render_lake, render_lake_line_segments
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
        size_unchanged = (
            self.styles.width is not None
            and self.styles.width.value == width
            and self.styles.height is not None
            and self.styles.height.value == height
        )
        self.update(
            render_inspector(content, width, height, mode, th.bg, th.ink, th.ink_45, th.ink_16, compact=True),
            layout=not size_unchanged,
        )
        x, y = place_card(brick, width, height, sw, sh, bounds)
        if self.styles.width is None or self.styles.width.value != width:
            self.styles.width = width
        if self.styles.height is None or self.styles.height.value != height:
            self.styles.height = height
        new_offset = (x - origin[0], y - origin[1])
        cur_off = self.styles.offset
        if cur_off is None or (cur_off.x.value, cur_off.y.value) != new_offset:
            self.styles.offset = new_offset
        self.content_key = content.key
        if not self.display:
            self.display = True
        return Region(x, y, width, height)

    def hide(self) -> None:
        self.display = False
        self.content_key = None


class LakeWallWidget(Widget):
    """Virtualized line-by-line renderer for the Blocks lake wall.

    Textual only calls `render_line(y)` for visible rows in the scroll viewport, and
    selection/lift changes invalidate only the 1-2 affected courses (3-6 lines) via
    `refresh(Region(...))` instead of rebuilding a 1,500+ line Rich Text on every keypress.
    """

    can_focus = False
    ALLOW_SELECT = False

    DEFAULT_CSS = f"""
    LakeWallWidget {{
        width: 1fr;
        height: auto;
        background: {DARK_BG};
    }}
    BlocksScreen.theme-light LakeWallWidget {{
        background: {LIGHT_BG};
    }}
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_links = False
        self._courses: Sequence[Sequence[Any]] = []
        self._wall_w: int = 30
        self._view_h: int = 6
        self._wall_h: int = 6
        self._mode: str = "dark"
        self._bg: str = DARK_BG
        self._ink: str = DARK_INK
        self._ink45: str = "#7a9086"
        self._ink16: str = "#232e29"
        self._selected: Optional[Tuple[int, int]] = None
        self._lifted_node_id: Optional[str] = None
        self._now: Optional[float] = None
        self._lifted_course: Optional[int] = None

    def get_content_width(self, container: Size, viewport: Size) -> int:
        return max(1, self._wall_w)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        return max(1, self._wall_h)

    def _find_course_for_node(self, node_id: Optional[str]) -> Optional[int]:
        if not node_id:
            return None
        for ci, course in enumerate(self._courses):
            for p in course:
                if p.block.node_id == node_id:
                    return ci
        return None

    def set_state(
        self,
        courses: Sequence[Sequence[Any]],
        width: int,
        height: int,
        mode: str,
        bg: str,
        ink: str,
        ink45: str,
        ink16: str,
        selected: Optional[Tuple[int, int]] = None,
        lifted_node_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        import time as _time

        w = max(1, int(width))
        vh = max(1, int(height))
        new_h, top = lake_geometry(courses, vh)

        same_structure = (
            courses is self._courses
            and w == self._wall_w
            and vh == self._view_h
            and new_h == self._wall_h
            and mode == self._mode
            and bg == self._bg
            and ink == self._ink
        )
        old_sel = self._selected
        old_lifted = self._lifted_node_id
        old_lifted_ci = self._lifted_course

        old_w = self._wall_w
        old_h = self._wall_h
        self._courses = courses
        self._wall_w = w
        self._view_h = vh
        dims_changed = (new_h != old_h) or (w != old_w) or (self.size.height != new_h)
        self._wall_h = new_h
        self._mode = mode
        self._bg = bg
        self._ink = ink
        self._ink45 = ink45
        self._ink16 = ink16
        self._selected = selected
        self._lifted_node_id = lifted_node_id
        self._now = _time.time() if now is None else now
        self._lifted_course = (
            old_lifted_ci
            if (same_structure and lifted_node_id == old_lifted)
            else self._find_course_for_node(lifted_node_id)
        )

        if same_structure and not dims_changed:
            dirty_courses = set()
            if old_sel != selected:
                if old_sel is not None:
                    dirty_courses.add(old_sel[0])
                if selected is not None:
                    dirty_courses.add(selected[0])
            if old_lifted != lifted_node_id:
                if old_lifted_ci is not None:
                    dirty_courses.add(old_lifted_ci)
                if self._lifted_course is not None:
                    dirty_courses.add(self._lifted_course)
            for ci in dirty_courses:
                if 0 <= ci < len(self._courses):
                    self.refresh(Region(0, top + ci * 3, w, 3))
            return

        if dims_changed:
            self.refresh(layout=True)
        else:
            self.refresh()

    def set_selection(
        self,
        selected: Optional[Tuple[int, int]],
        lifted_node_id: Optional[str] = None,
    ) -> None:
        """Fast-path update when only selection or lifted brick changed (invalidates 1-2 courses)."""
        old_sel = self._selected
        old_lifted = self._lifted_node_id
        old_lifted_ci = self._lifted_course
        self._selected = selected
        self._lifted_node_id = lifted_node_id
        if lifted_node_id != old_lifted:
            self._lifted_course = self._find_course_for_node(lifted_node_id)
        _, top = lake_geometry(self._courses, self._view_h)
        dirty = set()
        if old_sel != selected:
            if old_sel is not None:
                dirty.add(old_sel[0])
            if selected is not None:
                dirty.add(selected[0])
        if old_lifted != lifted_node_id:
            if old_lifted_ci is not None:
                dirty.add(old_lifted_ci)
            if self._lifted_course is not None:
                dirty.add(self._lifted_course)
        w = max(1, self._wall_w)
        for ci in dirty:
            if 0 <= ci < len(self._courses):
                self.refresh(Region(0, top + ci * 3, w, 3))

    def render_line(self, y: int) -> Strip:
        segs = render_lake_line_segments(
            y,
            self._courses,
            self._wall_w,
            self._view_h,
            self._mode,
            self._bg,
            self._ink,
            self._ink45,
            self._ink16,
            selected=self._selected,
            lifted_node_id=self._lifted_node_id,
            now=self._now,
        )
        return Strip(segs, self._wall_w)

    @property
    def content(self) -> Text:
        """Full Rich Text representation (computed lazily for tests/inspectors)."""
        return render_lake(
            self._courses,
            self._wall_w,
            self._view_h,
            self._mode,
            self._bg,
            self._ink,
            self._ink45,
            self._ink16,
            selected=self._selected,
            lifted_node_id=self._lifted_node_id,
            now=self._now,
        )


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
