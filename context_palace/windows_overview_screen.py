"""All-windows overview modal for the Blocks tab: one row per live context window, sortable and filterable."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.geometry import Region, Size
from textual.screen import ModalScreen
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Input, Static

from context_palace.blocks import WARN, _blend, fmt_tokens
from context_palace.tui_view import (
    DARK_BG,
    DARK_INK,
    DARK_INK_45,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_INK_45,
    get_theme,
)

SORT_MODES: Tuple[str, ...] = ("heat", "name", "recent")
SORT_LABELS = {"heat": "utilisation, hottest first", "name": "name A-Z", "recent": "last activity, newest first"}
BAR_W = 10
STRATA_W = 12


def _click(action: str, *args: Any) -> Style:
    return Style(meta={"@click": (f"screen.{action}", tuple(args)) if args else f"screen.{action}"})


def _fit(text: str, width: int) -> str:
    """Pad or truncate (with an ellipsis) to exactly `width` cells."""
    text = text or ""
    if width <= 0:
        return ""
    if len(text) > width:
        return text[: max(0, width - 1)] + "…" if width > 1 else text[:1]
    return text.ljust(width)


def fmt_age(updated_at: float, now: Optional[float] = None) -> str:
    """Compact age of the last activity (`now`, `5m`, `3h`, `2d`; `—` when unknown)."""
    if not updated_at:
        return "—"
    delta = max(0.0, (time.time() if now is None else now) - float(updated_at))
    if delta < 60:
        return "now"
    if delta < 3600:
        return f"{int(delta // 60)}m"
    if delta < 86400:
        return f"{int(delta // 3600)}h"
    return f"{int(delta // 86400)}d"


def window_haystack(wl: Any) -> str:
    return " ".join(
        str(x) for x in (wl.key, wl.label, wl.agent_id, wl.location, wl.model_label, wl.model_id) if x
    ).lower()


def sort_windows(wells: List[Any], mode: str) -> List[Any]:
    if mode == "name":
        return sorted(wells, key=lambda w: ((w.label or w.agent_id).lower(), w.agent_id))
    if mode == "recent":
        return sorted(wells, key=lambda w: (-float(getattr(w, "updated_at", 0.0) or 0.0), w.agent_id))
    return sorted(wells, key=lambda w: (-w.pct, w.agent_id))


def filter_windows(wells: List[Any], query: str) -> List[Any]:
    terms = [t for t in (query or "").lower().split() if t]
    return [w for w in wells if all(t in window_haystack(w) for t in terms)]


class _WindowsListWidget(Widget):
    """Virtualized row-by-row list for WindowsOverviewScreen.

    Moving the cursor invalidates only the 2 affected rows (old + new) via
    `refresh(Region(0, y, w, 1))` instead of rebuilding and re-compositing all N rows.
    """

    can_focus = False
    ALLOW_SELECT = False

    DEFAULT_CSS = f"""
    _WindowsListWidget {{
        width: 1fr;
        height: auto;
        background: {DARK_BG};
    }}
    WindowsOverviewScreen.theme-light _WindowsListWidget {{
        background: {LIGHT_BG};
    }}
    """

    def __init__(self, owner_screen: "WindowsOverviewScreen", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_links = False
        self._owner = owner_screen
        self._rows: List[Any] = []
        self._cols: Dict[str, int] = {}
        self._width: int = 120
        self._th: Any = None
        self._mode: str = "dark"
        self._cursor_id: Optional[str] = None
        self._now: float = 0.0
        self._empty_msg: str = ""

    def get_content_width(self, container: Size, viewport: Size) -> int:
        return max(1, self._width)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        return max(1, len(self._rows))

    def set_state(
        self,
        rows: List[Any],
        cols: Dict[str, int],
        width: int,
        th: Any,
        mode: str,
        cursor_id: Optional[str],
        now: float,
        empty_msg: str,
    ) -> None:
        old_len = len(self._rows)
        old_w = self._width
        self._rows = rows
        self._cols = cols
        self._width = max(1, width)
        self._th = th
        self._mode = mode
        self._cursor_id = cursor_id
        self._now = now
        self._empty_msg = empty_msg
        if len(rows) != old_len or self._width != old_w or self.size.height != max(1, len(rows)):
            self.refresh(layout=True)
        else:
            self.refresh()

    def move_cursor(self, old_idx: int, new_idx: int, new_cursor_id: Optional[str]) -> None:
        self._cursor_id = new_cursor_id
        w = max(1, self._width)
        if 0 <= old_idx < len(self._rows):
            self.refresh(Region(0, old_idx, w, 1))
        if 0 <= new_idx < len(self._rows) and new_idx != old_idx:
            self.refresh(Region(0, new_idx, w, 1))

    def render_line(self, y: int) -> Strip:
        w = max(1, self._width)
        th = self._th or get_theme(self._mode)
        if not self._rows:
            if y == 0:
                t = Text("  " + self._empty_msg, style=th.s_45, no_wrap=True, overflow="crop")
                segs = list(t.render(self.app.console))
                return Strip(segs, w).adjust_cell_length(w, Style(color=th.ink, bgcolor=th.bg))
            return Strip.blank(w, Style(color=th.ink, bgcolor=th.bg))
        if not 0 <= y < len(self._rows):
            return Strip.blank(w, Style(color=th.ink, bgcolor=th.bg))
        wl = self._rows[y]
        t = self._owner._row_text(wl, self._cols, th, self._mode, wl.agent_id == self._cursor_id, self._now)
        segs = list(t.render(self.app.console))
        return Strip(segs, w).adjust_cell_length(w, Style(color=th.ink, bgcolor=th.bg))

    @property
    def content(self) -> Text:
        th = self._th or get_theme(self._mode)
        lines = Text(no_wrap=True, overflow="crop")
        if not self._rows:
            lines.append("  " + self._empty_msg, style=th.s_45)
            return lines
        for i, wl in enumerate(self._rows):
            if i:
                lines.append("\n")
            lines.append_text(
                self._owner._row_text(wl, self._cols, th, self._mode, wl.agent_id == self._cursor_id, self._now)
            )
        return lines


class WindowsOverviewScreen(ModalScreen[Optional[str]]):
    """Every context window on one screen. Dismisses with the targeted agent id (or None)."""

    ALLOW_SELECT = False
    AUTO_FOCUS = ""   # the filter box only takes focus on `/`

    BINDINGS = [
        Binding("escape", "back", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("up", "move(-1)", show=False),
        Binding("k", "move(-1)", show=False),
        Binding("down", "move(1)", show=False),
        Binding("j", "move(1)", show=False),
        Binding("pageup", "move(-10)", show=False),
        Binding("pagedown", "move(10)", show=False),
        Binding("home", "move(-9999)", show=False),
        Binding("end", "move(9999)", show=False),
        Binding("enter", "pick_cursor", "Target", show=False),
        Binding("v", "xray_cursor", "X-Ray", show=False),
        Binding("z", "compact_cursor", "Compact", show=False),
        Binding("o", "cycle_sort", "Sort", show=False),
        Binding("slash", "filter", "Filter", show=False),
    ]
    _TEXT_ACTIONS = {"close", "move", "pick_cursor", "xray_cursor", "compact_cursor", "cycle_sort", "filter"}

    DEFAULT_CSS = f"""
    WindowsOverviewScreen {{
        align: center middle;
        background: {DARK_BG} 72%;
    }}
    WindowsOverviewScreen.theme-light {{
        background: {LIGHT_BG} 72%;
    }}
    #win-panel {{
        width: 92%;
        height: 86%;
        max-width: 156;
        max-height: 46;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 0 1;
    }}
    WindowsOverviewScreen.theme-light #win-panel {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    #win-header {{ height: 3; background: {DARK_BG}; }}
    #win-scroll {{
        height: 1fr;
        background: {DARK_BG};
        scrollbar-size-vertical: 1;
        scrollbar-color: {DARK_INK_45};
        scrollbar-background: {DARK_BG};
    }}
    #win-list {{ background: {DARK_BG}; }}
    #win-filter {{
        display: none;
        height: 3;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK_45};
        padding: 0 1;
    }}
    #win-filter:focus {{ border: round {DARK_INK}; }}
    #win-footer {{ height: 1; background: {DARK_BG}; color: {DARK_INK_45}; }}
    WindowsOverviewScreen.theme-light #win-header,
    WindowsOverviewScreen.theme-light #win-list,
    WindowsOverviewScreen.theme-light #win-footer {{ background: {LIGHT_BG}; }}
    WindowsOverviewScreen.theme-light #win-footer {{ color: {LIGHT_INK_45}; }}
    WindowsOverviewScreen.theme-light #win-scroll {{
        background: {LIGHT_BG};
        scrollbar-color: {LIGHT_INK_45};
        scrollbar-background: {LIGHT_BG};
    }}
    WindowsOverviewScreen.theme-light #win-filter {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK_45};
    }}
    WindowsOverviewScreen.theme-light #win-filter:focus {{ border: round {LIGHT_INK}; }}
    """

    def __init__(self, tui: Any, owner: Any) -> None:
        super().__init__()
        self.tui = tui
        self.owner = owner  # the BlocksScreen: windows, xray cache, targeting and compaction live there
        self.sort_mode = "heat"
        self.filter_text = ""
        self.cursor_id: Optional[str] = getattr(owner.target_well(), "agent_id", None)
        self._last_button = 1
        self._report_paint_pending: bool = False
        self._cached_cols: Optional[Dict[str, int]] = None
        self._cached_width: int = 0

    # ------------------------------------------------------------------ data
    @property
    def theme_name(self) -> str:
        return getattr(self.owner, "theme_name", None) or getattr(self.tui, "theme_mode", "dark")

    @property
    def rows(self) -> List[Any]:
        return sort_windows(filter_windows(list(self.owner.wells), self.filter_text), self.sort_mode)

    @property
    def row_ids(self) -> List[str]:
        return [w.agent_id for w in self.rows]

    def _cursor_index(self, rows: List[Any]) -> int:
        for i, w in enumerate(rows):
            if w.agent_id == self.cursor_id:
                return i
        return 0

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with Vertical(id="win-panel"):
            yield Static(id="win-header")
            yield Input(placeholder="filter windows (name, host, model, key)…", id="win-filter")
            with VerticalScroll(id="win-scroll"):
                yield _WindowsListWidget(self, id="win-list")
            yield Static(id="win-footer")

    def on_mount(self) -> None:
        self.set_class(self.theme_name == "light", "theme-light")
        for wid in ("#win-header", "#win-list", "#win-footer"):
            self.query_one(wid).auto_links = False  # @click rows must not render as underlined links
        cache = getattr(self.owner, "_xray_cache", None)
        if cache is not None:
            for wl in list(self.owner.wells)[:15]:
                if wl.used > 0:
                    cache.request(wl.agent_id, self._on_report)
        self.call_after_refresh(self._paint)

    def on_resize(self, event: Any) -> None:
        self.call_after_refresh(self._paint)

    def _on_report(self, _report: Dict[str, Any]) -> None:
        if not self.is_mounted or self._report_paint_pending:
            return
        self._report_paint_pending = True
        self.set_timer(0.15, self._flush_report_paint)

    def _flush_report_paint(self) -> None:
        self._report_paint_pending = False
        if self.is_mounted:
            self._paint_list_only()

    def check_action(self, action: str, parameters: Tuple[Any, ...]) -> Optional[bool]:
        """While the filter box has focus, letters belong to the box (esc/enter still work)."""
        if action in self._TEXT_ACTIONS and self.query_one("#win-filter", Input).has_focus:
            return False
        return True

    # ------------------------------------------------------------------ render
    def _columns(self, width: int) -> Dict[str, int]:
        """Pick the columns that fit `width`; the name column absorbs what is left (dropped in this order)."""
        fixed = {"mark": 1, "key": 5, "used": 15, "bar": BAR_W + 5}
        optional = [
            ("acts", 8), ("strata", STRATA_W), ("age", 5), ("inj", 4), ("model", 18), ("loc", 16),
        ]
        keep = list(optional)
        gaps = lambda n: n  # noqa: E731  one space per column
        while keep:
            need = sum(fixed.values()) + sum(w for _, w in keep) + 16 + gaps(len(fixed) + len(keep) + 1)
            if need <= width:
                break
            # drop the least important optional column first (last in `optional` is kept longest)
            keep.pop(0)
        cols = dict(fixed)
        cols.update(dict(keep))
        used = sum(cols.values()) + (len(cols) - 0)
        cols["name"] = max(14, min(30, width - used))
        return cols

    def _row_text(self, wl: Any, cols: Dict[str, int], th: Any, mode: str, is_cur: bool, now: float) -> Text:
        bg = th.bg
        row_bg = _blend(th.ink_16, bg, 0.5) if is_cur else bg
        warn = WARN[mode]
        pick = _click("pick", wl.agent_id)
        t = Text(no_wrap=True, overflow="crop")

        def put(s: str, fg: str, bold: bool = False, extra: Optional[Style] = None, pad_bg: Optional[str] = None) -> None:
            st = Style(color=fg, bgcolor=pad_bg or row_bg, bold=bold) + (extra or pick)
            t.append(s, style=st)

        put("▌" if is_cur else " ", th.ink if is_cur else th.ink_45, True)
        put(" ", th.ink)  # gap
        key_s = f"[{wl.key}]"
        put(_fit(key_s, cols["key"]) + " ", th.ink, True)
        put(_fit(wl.label or wl.agent_id, cols["name"]) + " ", th.ink, is_cur)
        if "loc" in cols:
            put(_fit(wl.location or "—", cols["loc"]) + " ", th.ink_45)
        if "model" in cols:
            put(_fit(wl.model_label or wl.model_id, cols["model"]) + " ", th.ink_45)
        hot = wl.hot
        fg = warn if hot else th.ink
        put(_fit(f"{fmt_tokens(wl.used)}/{fmt_tokens(wl.max_tokens)}", cols["used"]) + " ", fg)
        filled = round(BAR_W * min(1.0, wl.pct))
        put("━" * filled, fg)
        put("━" * (BAR_W - filled), th.ink_28)
        put(f"{wl.pct * 100:>4.0f}% ", fg, hot)
        if "inj" in cols:
            n = len(wl.injected or [])
            put(_fit(str(n) if n else "·", cols["inj"]) + " ", th.ink if n else th.ink_45)
        if "strata" in cols:
            self._put_strata(t, wl, th, row_bg, pick, cols["strata"])
            put(" ", th.ink)
        if "age" in cols:
            put(_fit(fmt_age(getattr(wl, "updated_at", 0.0), now), cols["age"]) + " ", th.ink_45)
        if "acts" in cols:
            put(" v ", th.ink, True, _click("xray", wl.agent_id), _blend(th.ink_16, bg, 0.5))
            put(" ", th.ink)
            if hot:
                put(" z ", bg, True, _click("compact", wl.agent_id), warn)
            else:
                put(" z ", th.ink, True, _click("compact", wl.agent_id), _blend(th.ink_16, bg, 0.5))
        # fill the rest of the row with the row background so the cursor band spans the panel
        pad_n = max(1, (self._cached_width or 120) - t.cell_len)
        t.append(" " * pad_n, style=Style(bgcolor=row_bg) + pick)
        return t

    def _put_strata(self, t: Text, wl: Any, th: Any, row_bg: str, pick: Style, width: int) -> None:
        cache = getattr(self.owner, "_xray_cache", None)
        layers = cache.layers(wl.agent_id) if cache is not None else None
        segs = [(l.tokens, i) for i, l in enumerate(layers or []) if l.present and l.tokens > 0]
        total = sum(n for n, _ in segs)
        if not segs or total <= 0:
            msg = "loading…" if (layers is None and wl.used > 0) else "—"
            t.append(_fit(msg, width), style=Style(color=th.ink_45, bgcolor=row_bg) + pick)
            return
        cells = [max(1, round(n / total * width)) for n, _ in segs]
        while sum(cells) > width:
            cells[cells.index(max(cells))] -= 1
        cells[-1] += width - sum(cells)
        for (_, i), c in zip(segs, cells):
            t.append("█" * max(0, c), style=Style(color=_blend(th.ink, th.bg, 0.1 + 0.13 * (i % 5)), bgcolor=row_bg) + pick)

    def _paint(self) -> None:
        if not self.is_mounted:
            return
        th = get_theme(self.theme_name)
        mode = self.theme_name
        rows = self.rows
        if rows and self.cursor_id not in {w.agent_id for w in rows}:
            self.cursor_id = rows[0].agent_id
        total = len(self.owner.wells)
        n_hot = sum(1 for w in self.owner.wells if w.hot)

        head = Text(no_wrap=True, overflow="ellipsis")
        head.append("ALL CONTEXT WINDOWS", style=th.s_strong)
        head.append(f"   {len(rows)}" + (f"/{total}" if len(rows) != total else "") + " windows", style=th.s_45)
        if n_hot:
            head.append(f"  ·  {n_hot} need compaction", style=Style(color=WARN[mode], bold=True))
        sub = Text(no_wrap=True, overflow="ellipsis")
        sub.append(f"sort: {SORT_LABELS[self.sort_mode]}", style=th.s_45)
        if self.filter_text:
            sub.append(f"  ·  filter: “{self.filter_text}”", style=th.s_45)
        width = max(
            60,
            self.query_one("#win-scroll", VerticalScroll).content_size.width
            or self.query_one("#win-header", Static).size.width
            or 120,
        )
        cols = self._columns(width)
        self._cached_width = width
        self._cached_cols = cols
        titles = Text(no_wrap=True, overflow="crop")
        titles.append("  " + _fit("KEY", cols["key"]) + " " + _fit("WINDOW", cols["name"]) + " ", style=th.s_45)
        if "loc" in cols:
            titles.append(_fit("HOST:TTY", cols["loc"]) + " ", style=th.s_45)
        if "model" in cols:
            titles.append(_fit("MODEL", cols["model"]) + " ", style=th.s_45)
        titles.append(_fit("USED / MAX", cols["used"]) + " ", style=th.s_45)
        titles.append(_fit("FILL", cols["bar"]) + " ", style=th.s_45)
        if "inj" in cols:
            titles.append(_fit("INJ", cols["inj"]) + " ", style=th.s_45)
        if "strata" in cols:
            titles.append(_fit("STRATA", cols["strata"]) + " ", style=th.s_45)
        if "age" in cols:
            titles.append(_fit("AGE", cols["age"]) + " ", style=th.s_45)
        if "acts" in cols:
            titles.append("ACTIONS", style=th.s_45)
        self.query_one("#win-header", Static).update(Text.assemble(head, "\n", sub, "\n", titles))

        now = time.time()
        empty_msg = (
            "no windows match the filter"
            if self.filter_text
            else "(no live agent windows — launch `agy` or `claude`)"
        )
        self.query_one("#win-list", _WindowsListWidget).set_state(
            rows, cols, width, th, mode, self.cursor_id, now, empty_msg
        )
        keys = "↑↓/jk move · ⏎ target · v x-ray · z compact · / filter · o sort · esc close"
        self.query_one("#win-footer", Static).update(Text(keys, style=th.s_45, no_wrap=True, overflow="ellipsis"))
        self._scroll_to_cursor(rows)

    def _scroll_to_cursor(self, rows: Optional[List[Any]] = None) -> None:
        rows = self.rows if rows is None else rows
        try:
            sc = self.query_one("#win-scroll", VerticalScroll)
        except Exception:
            return
        idx = self._cursor_index(rows)
        h = max(1, sc.size.height)
        if idx < sc.scroll_y:
            sc.scroll_to(y=idx, animate=False)
        elif idx >= sc.scroll_y + h:
            sc.scroll_to(y=idx - h + 1, animate=False)

    def _paint_list_only(self) -> None:
        if not self.is_mounted:
            return
        th = get_theme(self.theme_name)
        mode = self.theme_name
        rows = self.rows
        if rows and self.cursor_id not in {w.agent_id for w in rows}:
            self.cursor_id = rows[0].agent_id
        width = self._cached_width or max(
            60,
            self.query_one("#win-scroll", VerticalScroll).content_size.width
            or self.query_one("#win-header", Static).size.width
            or 120,
        )
        cols = self._cached_cols or self._columns(width)
        self._cached_width = width
        self._cached_cols = cols
        empty_msg = (
            "no windows match the filter"
            if self.filter_text
            else "(no live agent windows — launch `agy` or `claude`)"
        )
        self.query_one("#win-list", _WindowsListWidget).set_state(
            rows, cols, width, th, mode, self.cursor_id, time.time(), empty_msg
        )
        self._scroll_to_cursor(rows)

    # ------------------------------------------------------------------ mouse
    def on_mouse_down(self, event: Any) -> None:
        self._last_button = int(getattr(event, "button", 1) or 1)

    # ------------------------------------------------------------------ actions
    def action_move(self, delta: int) -> None:
        rows = self.rows
        if not rows:
            return
        i = self._cursor_index(rows)
        new_i = max(0, min(len(rows) - 1, i + int(delta)))
        new_id = rows[new_i].agent_id
        if new_id != self.cursor_id:
            self.cursor_id = new_id
            lst = self.query_one("#win-list", _WindowsListWidget)
            if len(lst._rows) == len(rows):
                lst.move_cursor(i, new_i, new_id)
                self._scroll_to_cursor(rows)
            else:
                self._paint_list_only()

    def action_pick_cursor(self) -> None:
        if self.cursor_id and any(w.agent_id == self.cursor_id for w in self.rows):
            self.action_pick(self.cursor_id)

    def action_pick(self, agent_id: str) -> None:
        """Target this window in the Blocks tab and close."""
        if self._last_button != 1:
            return
        if self.owner.set_target(agent_id):
            self.dismiss(agent_id)

    def action_xray_cursor(self) -> None:
        if self.cursor_id:
            self.action_xray(self.cursor_id)

    def action_xray(self, agent_id: str) -> None:
        if self._last_button != 1:
            return
        self.cursor_id = agent_id
        self.owner._open_xray(agent_id)

    def action_compact_cursor(self) -> None:
        if self.cursor_id:
            self.action_compact(self.cursor_id)

    def action_compact(self, agent_id: str) -> None:
        if self._last_button != 1:
            return
        self.cursor_id = agent_id
        self.owner._compaction("compact_window", agent_id)
        self._paint()

    def action_cycle_sort(self) -> None:
        self.sort_mode = SORT_MODES[(SORT_MODES.index(self.sort_mode) + 1) % len(SORT_MODES)]
        self._paint()

    def action_filter(self) -> None:
        box = self.query_one("#win-filter", Input)
        box.display = True
        box.focus()
        self._paint()

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.filter_text = event.value.strip()
        self._paint()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.set_focus(None)  # keep the filter, hand the keys back to the list
        self._paint()

    def action_back(self) -> None:
        """esc: leave the filter box, then clear the filter, then close."""
        box = self.query_one("#win-filter", Input)
        if box.has_focus:
            self.set_focus(None)
            if not self.filter_text:
                box.display = False
            self._paint()
            return
        if self.filter_text:
            box.value = ""
            self.filter_text = ""
            box.display = False
            self._paint()
            return
        self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)
