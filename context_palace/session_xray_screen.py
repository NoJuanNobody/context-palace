"""Session X-Ray modal: a window's context split into strata, each opened in the shared inspector."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from context_palace.blocks import _blend, fmt_tokens
from context_palace.inspector import inspector_from_session_layer, inspector_scroll_max, render_inspector
from context_palace.session_cache import SessionReportCache
from context_palace.session_xray import LAYER_ORDER, Layer, build_layers, split_utilisation
from context_palace.tui_view import (
    DARK_BG,
    DARK_INK,
    DARK_INK_45,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_INK_45,
    get_theme,
)


def _click(action: str, *args: Any) -> Style:
    return Style(meta={"@click": (f"screen.{action}", tuple(args)) if args else f"screen.{action}"})


class SessionXRayScreen(ModalScreen[Optional[str]]):
    """Header (strata bar) + layer list + inspector pane. Dismisses with `"chat:<turn_id>"` to open the chat log."""

    ALLOW_SELECT = False

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("up", "layer(-1)", show=False),
        Binding("k", "layer(-1)", show=False),
        Binding("down", "layer(1)", show=False),
        Binding("j", "layer(1)", show=False),
        Binding("pageup", "scroll(-8)", show=False),
        Binding("pagedown", "scroll(8)", show=False),
        Binding("y", "copy", "Copy", show=False),
        Binding("enter", "open_turn", "Open turn", show=False),
    ]

    DEFAULT_CSS = f"""
    SessionXRayScreen {{
        align: center middle;
        background: {DARK_BG} 72%;
    }}
    SessionXRayScreen.theme-light {{
        background: {LIGHT_BG} 72%;
    }}
    #xray-panel {{
        width: 90%;
        height: 86%;
        max-width: 150;
        max-height: 44;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 0 1;
    }}
    SessionXRayScreen.theme-light #xray-panel {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    #xray-header {{ height: 3; }}
    #xray-body {{ height: 1fr; }}
    #xray-layers {{ width: 36; height: 100%; }}
    #xray-detail {{ width: 1fr; height: 100%; }}
    #xray-footer {{ height: 1; color: {DARK_INK_45}; }}
    SessionXRayScreen.theme-light #xray-footer {{ color: {LIGHT_INK_45}; }}
    """

    def __init__(
        self,
        tui: Any,
        agent_id: str,
        report: Optional[Dict[str, Any]] = None,
        cache: Optional[SessionReportCache] = None,
        initial_layer: str = "capsule",
        theme_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.tui = tui
        self.agent_id = agent_id
        self._cache = cache
        self.report: Optional[Dict[str, Any]] = report or (cache.peek(agent_id) if cache else None)
        self.layer_key = initial_layer if initial_layer in LAYER_ORDER else "capsule"
        self._scroll = 0
        self._loading = self.report is None
        self._explicit_theme = theme_mode

    @property
    def theme_name(self) -> str:
        return self._explicit_theme or getattr(self.tui, "theme_mode", "dark")

    def compose(self) -> ComposeResult:
        with Vertical(id="xray-panel"):
            yield Static(id="xray-header")
            with Horizontal(id="xray-body"):
                yield Static(id="xray-layers")
                yield Static(id="xray-detail")
            yield Static(id="xray-footer")

    def on_mount(self) -> None:
        self.set_class(self.theme_name == "light", "theme-light")
        for wid in ("#xray-header", "#xray-layers", "#xray-detail", "#xray-footer"):
            self.query_one(wid).auto_links = False  # @click layers must not render as underlined links
        if self._cache is None:
            self._cache = SessionReportCache(lambda: self.tui.lake, post=self.app.call_from_thread)
        # Refresh with the deeper (40-turn) view; the cached sizing report keeps the modal instant meanwhile.
        self._cache.request(self.agent_id, self._ready, force=True, turn_limit=40)
        self.call_after_refresh(self._paint)

    def on_resize(self, event: Any) -> None:
        self.call_after_refresh(self._paint)

    def _ready(self, report: Dict[str, Any]) -> None:
        self.report = report
        self._loading = False
        if self.is_mounted:
            self._paint()

    # ------------------------------------------------------------------ render
    def layer_list(self) -> List[Layer]:
        return build_layers(self.report) if self.report else []

    def _current(self) -> Optional[Layer]:
        return next((l for l in self.layer_list() if l.key == self.layer_key), None)

    def _paint(self) -> None:
        if not self.is_mounted:
            return
        th = get_theme(self.theme_name)
        mode = self.theme_name
        header = self.query_one("#xray-header", Static)
        lay_w = self.query_one("#xray-layers", Static)
        detail = self.query_one("#xray-detail", Static)
        footer = self.query_one("#xray-footer", Static)
        footer.update(Text("↑↓/jk layer · pgup/pgdn scroll · y copy markdown · ⏎ open turns · esc close", style=th.s_45))
        if self.report is None:
            header.update(Text(f"SESSION X-RAY · {self.agent_id}", style=th.s_strong))
            detail.update(Text("loading session context…", style=th.s_45))
            lay_w.update(Text(""))
            return
        s = self.report.get("session", {})
        win = s.get("window", {})
        split = split_utilisation(self.report)
        w = max(20, header.size.width or 80)

        t = Text(no_wrap=True, overflow="ellipsis")
        t.append("SESSION X-RAY · ", style=th.s_strong)
        t.append(str(win.get("display_label") or self.agent_id), style=th.s_ink)
        t.append(f"  [{s.get('model_id', '?')}]", style=th.s_60)
        t.append(
            f"  {fmt_tokens(int(s.get('used_tokens') or 0))}/{fmt_tokens(int(s.get('max_context_tokens') or 0))}"
            f" ({float(s.get('utilization_pct') or 0):.1f}%)",
            style=th.s_45,
        )
        if self._loading:
            t.append("  refreshing…", style=th.s_45)
        bar = Text(no_wrap=True)
        layers = self.layer_list()
        used_frac = sum(split[l.key]["fraction"] for l in layers)
        total_cells = w
        cells_used = 0
        for i, l in enumerate(layers):
            n = round(split[l.key]["fraction"] * total_cells)
            if n <= 0 and l.present and split[l.key]["tokens"] > 0:
                n = 1
            n = min(n, total_cells - cells_used)
            cells_used += n
            bar.append("█" * n, style=Style(color=_layer_color(mode, th, i)))
        bar.append("░" * max(0, total_cells - cells_used), style=th.s_28)
        header.update(Text.assemble(t, "\n", bar, "\n", Text(f"strata fill {used_frac * 100:.1f}% of window", style=th.s_45)))

        lt = Text(no_wrap=True)
        for i, l in enumerate(layers):
            sel = l.key == self.layer_key
            line = Text(no_wrap=True, overflow="ellipsis")
            style = _click("select_layer", l.key)
            mark = "▌" if sel else " "
            line.append(mark, style=Style(color=_layer_color(mode, th, i)) + style)
            body = f" {l.label:<11}{fmt_tokens(l.tokens):>6} "
            line.append(body, style=Style.parse(th.s_strong if sel else (th.s_ink if l.present else th.s_45)) + style)
            if i:
                lt.append("\n")
            lt.append_text(line)
            lt.append("\n")
            lt.append_text(Text(f"   {l.summary}"[:35], style=Style.parse(th.s_45) + style))
        lay_w.update(lt)

        cur = self._current()
        dw, dh = max(20, detail.size.width), max(8, detail.size.height)
        if cur is not None:
            c = inspector_from_session_layer(self.report, cur)
            self._scroll = max(0, min(self._scroll, inspector_scroll_max(c, dw, dh)))
            detail.update(render_inspector(c, dw, dh, mode, th.bg, th.ink, th.ink_45, th.ink_16, scroll=self._scroll))

    # ------------------------------------------------------------------ actions
    def action_select_layer(self, key: str) -> None:
        if key in LAYER_ORDER:
            self.layer_key = key
            self._scroll = 0
            self._paint()

    def action_layer(self, delta: int) -> None:
        i = LAYER_ORDER.index(self.layer_key) if self.layer_key in LAYER_ORDER else 0
        self.action_select_layer(LAYER_ORDER[(i + delta) % len(LAYER_ORDER)])

    def action_scroll(self, delta: int) -> None:
        self._scroll = max(0, self._scroll + delta)
        self._paint()

    def action_copy(self) -> None:
        if not self.report:
            return
        from context_palace.transcript_context import format_session_context_markdown

        try:
            self.app.copy_to_clipboard(format_session_context_markdown(self.report))
            self.notify("Session context copied as markdown", timeout=3)
        except Exception as exc:
            self.notify(f"Copy failed: {exc}", timeout=4)

    def action_open_turn(self) -> None:
        if self.layer_key != "turns" or not self.report:
            return
        turns = self.report.get("turns") or []
        tid = int(turns[-1].get("turn_id") or 0) if turns else 0
        self.dismiss(f"chat:{tid}")

    def action_close(self) -> None:
        self.dismiss(None)


def _layer_color(mode: str, th: Any, i: int) -> str:
    return _blend(th.ink, th.bg, 0.25 + 0.15 * (i % 5))
