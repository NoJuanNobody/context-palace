"""
Interactive Textual front-end for the Context Palace v2 TUI.

Features:
- Dual-mode Dark ("Obsidian Mint" #0d1210 / #d8e6df) & Light ("Sage Mint" #e8efe6 / #1c1c1c) themes
  with live toggle via `[k] Theme` or clicking `[ ☾ DARK ]` / `[ ☀ LIGHT ]`.
- Mouse-clickable elements across all four panes (WINDOWS, LAKE, GRAPH, AUDIT), Header, and Status Bar.
- Full interactive CRUD modals (`ConceptCrudScreen`, `AgentCrudScreen`, `CrudHubScreen`) plus
  keyboard-driven `PromptScreen` for `[c] Create`, `[r] Read`, `[u] Update`, `[d] Delete`,
  `[l] List All`, `[a] Ask`, `[p] Pin & Inject`, `[m] Models`, `[t] Time-Travel`, `[k] Theme`, `[q] Quit`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from time import monotonic as time_monotonic
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rich.console import Group
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual._context import active_app
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.color import Color
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.css.query import NoMatches
from textual.strip import Strip
from textual.visual import RichVisual, Visual
from textual.widgets import Button, Input, Label, Static

from context_palace.blocks_commands import BlocksCommands
from context_palace.blocks_widgets import BLOCKS_OVERLAY_CSS, HoverTip, LakeWallWidget, PeekCard
from context_palace.context_menu import CONTEXT_MENU_CSS, ContextMenu
from context_palace.compaction_banner import COMPACTION_BANNER_CSS, CompactionBanner
from context_palace.summarizer import (
    clean_sentence_preview,
    explain_concept_node,
    get_category_shape,
    summarize_3_to_5_words,
    summarize_concept,
)
from context_palace.tui_view import (
    BG,
    DARK_BG,
    DARK_INK,
    DARK_INK_16,
    DARK_INK_28,
    DARK_INK_45,
    DARK_INK_60,
    DashboardData,
    INK,
    INK_16,
    INK_45,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_INK_16,
    LIGHT_INK_28,
    LIGHT_INK_45,
    LIGHT_INK_60,
    STACK_BELOW_COLUMNS,
    ThemePalette,
    build_audit_pane,
    build_graph_pane,
    build_header,
    build_lake_pane,
    build_status_bar,
    build_windows_pane,
    get_theme,
)

_THEME_COLOR_PAIRS: Tuple[Tuple[Color, Color], ...] = (
    (Color.parse(DARK_BG), Color.parse(LIGHT_BG)),
    (Color.parse(DARK_INK), Color.parse(LIGHT_INK)),
    (Color.parse(DARK_INK_60), Color.parse(LIGHT_INK_60)),
    (Color.parse(DARK_INK_45), Color.parse(LIGHT_INK_45)),
    (Color.parse(DARK_INK_28), Color.parse(LIGHT_INK_28)),
    (Color.parse(DARK_INK_16), Color.parse(LIGHT_INK_16)),
)
_DARK_TO_LIGHT_COLORS: Dict[Color, Color] = {d: l for d, l in _THEME_COLOR_PAIRS}
_LIGHT_TO_DARK_COLORS: Dict[Color, Color] = {l: d for d, l in _THEME_COLOR_PAIRS}
_THEME_COLOR_KEYS: Tuple[str, ...] = (
    "background",
    "color",
    "border_title_color",
    "border_subtitle_color",
    "scrollbar_color",
    "scrollbar_color_hover",
    "scrollbar_color_active",
    "scrollbar_background",
    "scrollbar_background_hover",
    "scrollbar_background_active",
)
_THEME_BORDER_KEYS: Tuple[str, ...] = ("border_top", "border_right", "border_bottom", "border_left")
_DARK_TO_LIGHT_HEX: Dict[str, str] = {
    DARK_BG: LIGHT_BG,
    DARK_INK: LIGHT_INK,
    DARK_INK_60: LIGHT_INK_60,
    DARK_INK_45: LIGHT_INK_45,
    DARK_INK_28: LIGHT_INK_28,
    DARK_INK_16: LIGHT_INK_16,
}
_LIGHT_TO_DARK_HEX: Dict[str, str] = {v: k for k, v in _DARK_TO_LIGHT_HEX.items()}


def _recolor_strips(strips: List[Strip], is_light: bool) -> List[Strip]:
    """Recolor cached Strips from dark->light or light->dark in <1ms without Rich Console.render()."""
    hex_map = _DARK_TO_LIGHT_HEX if is_light else _LIGHT_TO_DARK_HEX
    style_cache: Dict[Style, Style] = {}
    out: List[Strip] = []
    for st in strips:
        new_segs: List[Segment] = []
        for seg in st._segments:
            s = seg.style
            if s is None:
                new_segs.append(seg)
                continue
            ns = style_cache.get(s)
            if ns is None:
                c_name = s.color.name if s.color else None
                b_name = s.bgcolor.name if s.bgcolor else None
                nc = hex_map.get(c_name, c_name) if c_name else None
                nb = hex_map.get(b_name, b_name) if b_name else None
                if nc != c_name or nb != b_name:
                    ns = s + Style(color=nc, bgcolor=nb)
                else:
                    ns = s
                style_cache[s] = ns
            new_segs.append(Segment(seg.text, ns, seg.control))
        out.append(Strip(new_segs, st.cell_length))
    return out


def _fast_swap_theme_rules(screen: Screen[Any], is_light: bool) -> None:
    """Swap theme palette colors in-place when toggling light/dark after mount (no full stylesheet re-walk/reflow)."""
    if not screen.is_mounted:
        screen.set_class(is_light, "theme-light")
        return
    if screen.has_class("theme-light") == is_light:
        return
    cmap = _DARK_TO_LIGHT_COLORS if is_light else _LIGHT_TO_DARK_COLORS
    screen.set_class(is_light, "theme-light", update=False)

    def _swap_node(node: Any) -> None:
        base = node.styles.base
        rules = base._rules
        changed = False
        for k in _THEME_COLOR_KEYS:
            val = rules.get(k)
            if val is not None:
                mapped = cmap.get(val)
                if mapped is not None:
                    rules[k] = mapped
                    changed = True
        for k in _THEME_BORDER_KEYS:
            val = rules.get(k)
            if isinstance(val, tuple) and len(val) == 2:
                mapped = cmap.get(val[1])
                if mapped is not None:
                    rules[k] = (val[0], mapped)
                    changed = True
        if changed:
            base._updates += 1
        node.notify_style_update()
        sc = getattr(node, "_styles_cache", None)
        if sc is not None:
            sc.clear()

    for node in screen.walk_children(with_self=True):
        _swap_node(node)
        if getattr(node, "is_scrollable", False):
            for sb_attr in ("_vertical_scrollbar", "_horizontal_scrollbar", "_scrollbar_corner"):
                sb = getattr(node, sb_attr, None)
                if sb is not None:
                    _swap_node(sb)
    screen.refresh(layout=False)

class _StripListVisual(Visual):
    """Lightweight Textual Visual backed directly by pre-built Strip rows."""

    def __init__(self, strips: List[Strip], width: int) -> None:
        self._strips = strips
        self._width = max(1, width)
        self._height = len(strips)

    def get_optimal_width(self, rules: Any, container_width: int) -> int:
        return self._width

    def get_height(self, rules: Any, width: int) -> int:
        return self._height

    def render_strips(
        self, width: int, height: int | None, style: Any, options: Any
    ) -> List[Strip]:
        return self._strips[:height] if height is not None else self._strips

    def __rich_console__(self, console: Any, options: Any) -> Any:
        newline = Segment.line()
        for strip in self._strips:
            yield from strip
            yield newline


class _WellsStatic(Static):
    """Static subclass for `#blocks-windows` that renders pre-built Strips without Text/Console."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self._lazy_text: Optional[Callable[[], Text]] = None
        self._cached_text: Optional[Text] = None

    def set_strips(
        self,
        strips: List[Strip],
        width: int,
        text_factory: Callable[[], Text],
        *,
        layout: Optional[bool] = None,
    ) -> None:
        self._lazy_text = text_factory
        self._cached_text = None
        need_layout = (len(strips) != self.size.height or width != self.size.width) if layout is None else layout
        self.update(_StripListVisual(strips, width), layout=need_layout)

    @property
    def content(self) -> Any:
        if self._cached_text is None and self._lazy_text is not None:
            self._cached_text = self._lazy_text()
        return self._cached_text if self._cached_text is not None else super().content


class _LazyRichRenderable:
    """Lazy proxy for a Rich renderable, built only when inspected or re-rendered."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._resolved: Any = None

    def resolve(self) -> Any:
        if self._resolved is None:
            self._resolved = self._factory()
        return self._resolved

    def __rich__(self) -> Any:
        return self.resolve()


class _CachedRichVisual(RichVisual):
    """Cache Rich line-strip rendering across Textual's get_height() and render_strips()."""

    def __init__(
        self,
        widget: Static,
        renderable: Any,
        *,
        cached_strips: Optional[List[Strip]] = None,
        cached_width: Optional[int] = None,
        renderable_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        super().__init__(widget, renderable)
        self._cached_width: Optional[int] = cached_width
        self._cached_style: Any = None
        self._cached_strips: Optional[List[Strip]] = cached_strips
        self._precolored: bool = cached_strips is not None
        self._renderable_factory: Optional[Callable[[], Any]] = renderable_factory

    def _get_renderable(self) -> Any:
        if isinstance(self._renderable, _LazyRichRenderable):
            self._renderable = self._renderable.resolve()
            self._renderable_factory = None
        elif self._renderable_factory is not None:
            self._renderable = self._renderable_factory()
            self._renderable_factory = None
        return self._renderable

    def _build_strips(self, width: int, rich_style: Any) -> List[Strip]:
        if self._cached_strips is not None and self._cached_width == width:
            if self._precolored or self._cached_style == rich_style:
                return self._cached_strips
        app = active_app.get()
        console = app.console
        opts = app.console_options.update(highlight=False, width=width, height=None)
        post = self._widget.post_render(self._get_renderable(), rich_style)
        segments = console.render(post, opts.update_width(width))
        strips = [
            Strip(line)
            for line in Segment.split_and_crop_lines(
                segments, width, include_new_lines=False, pad=False
            )
        ]
        self._cached_width = width
        self._cached_style = rich_style
        self._cached_strips = strips
        self._precolored = False
        return strips

    def get_height(self, rules: Any, width: int) -> int:
        vstyle = getattr(self._widget, "visual_style", None)
        rich_style = vstyle.rich_style if vstyle is not None else self._widget.rich_style
        strips = self._build_strips(width, rich_style)
        if self._precolored:
            self._cached_style = rich_style
            self._precolored = False
        return len(strips)

    def render_strips(
        self, width: int, height: Optional[int], style: Any, options: Any
    ) -> List[Strip]:
        strips = self._build_strips(width, style.rich_style)
        if self._precolored:
            self._cached_style = style.rich_style
            self._precolored = False
        return strips[:height] if height is not None else strips

    def __rich__(self) -> Any:
        return self._get_renderable()


Field = Tuple[str, str, str]  # (key, label, default)


def _modal_click(base_style: str, action: str, *args: Any) -> Style:
    meta = {"@click": (f"screen.{action}", tuple(args)) if args else f"screen.{action}"}
    return Style.parse(base_style) + Style(meta=meta)


def _compact_dispatch_clause(res: Dict[str, Any]) -> Optional[str]:
    """Return a concise dispatch phrase for a compact result, or None if dispatch wasn't requested."""
    disp = res.get("dispatch")
    if not isinstance(disp, dict):
        return None
    if disp.get("dispatched"):
        backend = disp.get("backend") or "terminal"
        target = disp.get("target") or ""
        return f"Dispatched /compact -> {backend} ({target})"
    reason = str(disp.get("reason") or disp.get("status") or "skipped")
    status = str(disp.get("status") or "skipped")
    if reason == "dry_run":
        backend = disp.get("backend") or "terminal"
        target = disp.get("target") or ""
        return f"/compact dry_run -> {backend} ({target})"
    if status == "error":
        return f"/compact failed ({reason})"
    return f"/compact skipped ({reason})"


def _format_compact_audit_lines(agent_id: str, res: Dict[str, Any]) -> List[str]:
    """Build concise audit lines for a completed compact/inject action."""
    fused = int(res.get("fused_count") or 0)
    cap = res.get("capsule")
    sidecar = res.get("sidecar_path") or ""
    if fused >= 2:
        lines = [
            f"palace$ compact {agent_id} (fused {fused} blocks -> {cap})",
            f"  ~{res.get('tokens_before', 0):,} -> ~{res.get('tokens_after', 0):,} tok",
        ]
    else:
        tok = (cap.get("capsule_tokens", 0) if isinstance(cap, dict) else 0)
        lines = [
            f"palace$ compact {agent_id}",
            f"  capsule {tok:,} tok -> {agent_id}",
        ]
    if sidecar:
        lines.append(f"  sidecar {sidecar} (queued for next turn)")
    clause = _compact_dispatch_clause(res)
    if clause is not None:
        disp = res.get("dispatch") or {}
        if disp.get("dispatched"):
            lines.append(f"  {clause}")
        else:
            lines.append(f"  capsule queued; {clause}")
    return lines


def _apply_agent_crud_result(tui: Any, res: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Apply an `AgentCrudScreen` result (`upsert`, `compact`, `delete`) uniformly."""
    op = str(res.get("op") or "")
    if op == "upsert":
        out = tui.execute_key_action("s", {"op": "upsert", **res["payload"]})
        return f"Saved session '{res['payload']['agent_id']}'", out
    if op == "compact":
        pl = res["payload"]
        tui.execute_key_action("s", {"op": "upsert", **pl})
        out = tui.execute_key_action(
            "compact",
            {"agent_id": pl["agent_id"], "query": "context compaction", "dispatch": True},
        )
        clause = _compact_dispatch_clause(out)
        if clause is None:
            note = f"Compacted & queued capsule for '{pl['agent_id']}'"
        elif (out.get("dispatch") or {}).get("dispatched"):
            note = f"{clause}; capsule queued for '{pl['agent_id']}'"
        else:
            note = f"Queued compact capsule for '{pl['agent_id']}'; {clause}"
        return note, out
    if op == "delete":
        out = tui.execute_key_action("s", {"op": "delete", "agent_id": res["agent_id"]})
        return f"Deleted session '{res['agent_id']}'", out
    raise ValueError(f"Unsupported agent CRUD operation: {op!r}")


class PromptScreen(ModalScreen[Optional[Dict[str, str]]]):
    """Hairline modal that collects the arguments for one hotkey action (with clickable buttons)."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    DEFAULT_CSS = f"""
    PromptScreen {{
        align: center middle;
        background: {DARK_BG} 70%;
    }}
    PromptScreen.theme-light {{
        background: {LIGHT_BG} 70%;
    }}
    PromptScreen > Vertical {{
        width: 76;
        height: auto;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 1 2;
    }}
    PromptScreen.theme-light > Vertical {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    PromptScreen .prompt-title {{
        color: {DARK_INK};
        text-style: bold;
        margin-bottom: 1;
    }}
    PromptScreen.theme-light .prompt-title {{
        color: {LIGHT_INK};
    }}
    PromptScreen .prompt-label {{
        color: {DARK_INK_45};
    }}
    PromptScreen.theme-light .prompt-label {{
        color: {LIGHT_INK_45};
    }}
    PromptScreen .prompt-hint {{
        color: {DARK_INK_45};
        margin-top: 1;
    }}
    PromptScreen.theme-light .prompt-hint {{
        color: {LIGHT_INK_45};
    }}
    PromptScreen Input {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK_45};
        padding: 0 1;
    }}
    PromptScreen.theme-light Input {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK_45};
    }}
    PromptScreen Input:focus {{
        border: round {DARK_INK};
    }}
    PromptScreen.theme-light Input:focus {{
        border: round {LIGHT_INK};
    }}
    PromptScreen .prompt-actions {{
        height: auto;
        margin-top: 1;
    }}
    """

    def __init__(self, title: str, fields: Sequence[Field], hint: str = "", theme_mode: str = "dark") -> None:
        super().__init__()
        self.title_text = title
        self.fields = list(fields)
        self.hint = hint
        self.theme_mode = theme_mode

    def compose(self) -> ComposeResult:
        th = get_theme(self.theme_mode)
        with Vertical():
            yield Label(self.title_text, classes="prompt-title")
            for key, label, default in self.fields:
                yield Label(label.upper(), classes="prompt-label")
                yield Input(value=default, id=f"field-{key}")
            btn_line = Text()
            btn_line.append("[ Submit (Enter) ]", style=_modal_click(th.s_pill_on, "submit_now"))
            btn_line.append("   ")
            btn_line.append("[ Cancel (Esc) ]", style=_modal_click(th.s_ink, "cancel"))
            yield Static(btn_line, classes="prompt-actions")
            yield Label(
                (self.hint + "\n" if self.hint else "") + "enter = next / submit · esc or click = cancel",
                classes="prompt-hint",
            )

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")
        for st in self.query(Static):
            st.auto_links = False
        first = self.query(Input).first()
        if first:
            first.focus()

    def _collect(self) -> Dict[str, str]:
        return {key: self.query_one(f"#field-{key}", Input).value.strip() for key, _, _ in self.fields}

    def on_input_submitted(self, event: Input.Submitted) -> None:
        inputs = list(self.query(Input))
        idx = inputs.index(event.input)
        if idx < len(inputs) - 1:
            inputs[idx + 1].focus()
            return
        self.dismiss(self._collect())

    def action_submit_now(self) -> None:
        self.dismiss(self._collect())

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConceptCrudScreen(ModalScreen[Optional[Dict[str, Any]]]):
    """
    Full interactive CRUD Inspector & Editor for a ConceptNode (plus its BeliefRevisions and RelationEdges).
    Supports mouse clicks on every action button, revision row, and edge row.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("ctrl+s", "save", "Save", show=False),
    ]

    DEFAULT_CSS = f"""
    ConceptCrudScreen {{
        align: center middle;
        background: {DARK_BG} 75%;
    }}
    ConceptCrudScreen.theme-light {{
        background: {LIGHT_BG} 75%;
    }}
    ConceptCrudScreen > VerticalScroll {{
        width: 92%;
        max-width: 132;
        max-height: 46;
        height: auto;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 1 2;
    }}
    ConceptCrudScreen.theme-light > VerticalScroll {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    ConceptCrudScreen .crud-label {{
        color: {DARK_INK_45};
        margin-top: 0;
    }}
    ConceptCrudScreen.theme-light .crud-label {{
        color: {LIGHT_INK_45};
    }}
    ConceptCrudScreen Input {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK_45};
        padding: 0 1;
    }}
    ConceptCrudScreen.theme-light Input {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK_45};
    }}
    ConceptCrudScreen Input:focus {{
        border: round {DARK_INK};
    }}
    ConceptCrudScreen.theme-light Input:focus {{
        border: round {LIGHT_INK};
    }}
    """

    def __init__(
        self,
        tui: Any,
        node_id_or_name: str = "",
        is_create: bool = False,
        theme_mode: str = "dark",
    ) -> None:
        super().__init__()
        self.tui = tui
        self.target = node_id_or_name.strip()
        self.is_create = is_create or not self.target
        self.theme_mode = theme_mode
        self.node_obj: Any = None
        if not self.is_create and hasattr(self.tui.lake, "get_concept"):
            self.node_obj = self.tui.lake.get_concept(self.target, include_tombstoned=True)
            if self.node_obj is None:
                self.is_create = True
        self.pinned_state: bool = bool(getattr(self.node_obj, "pinned", False)) if self.node_obj else False

    def compose(self) -> ComposeResult:
        th = get_theme(self.theme_mode)
        name_val = getattr(self.node_obj, "canonical_name", self.target) if self.node_obj else self.target
        cat_val = getattr(self.node_obj, "category", "architecture") if self.node_obj else "architecture"
        val_val = getattr(self.node_obj, "active_value", "") if self.node_obj else ""
        conf_val = f"{float(getattr(self.node_obj, 'confidence', 0.95)):.2f}" if self.node_obj else "0.95"
        sum_val = getattr(self.node_obj, "summary", "") if self.node_obj else ""

        with VerticalScroll(id="crud-modal-scroll"):
            yield Static(id="crud-header-bar")
            yield Static(id="crud-explanation-box")
            yield Label(
                "1. UPDATE IN PLAIN ENGLISH (TERMINAL AGENT — NO FORM FILLING NEEDED)",
                classes="crud-label",
            )
            yield Input(
                value="",
                placeholder='e.g. "Change belief to support Homebrew + curl, set confidence to 99%, and link to context_palace_cli"',
                id="crud-nl-input",
            )
            yield Static(id="crud-nl-actions")
            yield Label(
                "2. AUTO-POPULATED FORM FIELDS (PRE-FILLED FROM SELECTED NODE — EDIT IF NEEDED)",
                classes="crud-label",
            )
            yield Label("CANONICAL NAME  (unique concept key in the memory lake · ~10 words / up to 120 chars)", classes="crud-label")
            yield Input(
                value=name_val,
                max_length=120,
                placeholder="e.g. continuing work on task after losing full conversation history",
                id="crud-name",
            )
            yield Label("CATEGORY & SHAPE  (▲ architecture · ● config · ★ tool · ■ decision · ◆ general)", classes="crud-label")
            yield Input(value=cat_val, id="crud-category")
            yield Label("ACTIVE BELIEF VALUE  (full text is shown in WHAT THIS NODE REPRESENTS above)", classes="crud-label")
            yield Input(value=val_val, id="crud-value")
            yield Label("CONFIDENCE SCORE (0.00 - 1.00)  &  SHORT TOPIC SUMMARY", classes="crud-label")
            yield Input(value=conf_val, id="crud-confidence")
            yield Input(value=sum_val, placeholder="Auto-generated 3-5 word summary if left blank", id="crud-summary")
            yield Label("ADD GRAPH CONNECTION  (target concept name  &  relationship type)", classes="crud-label")
            yield Input(value="", placeholder="Target concept name (e.g. ed25519_key_rotation)", id="crud-edge-target")
            yield Input(value="related_to", placeholder="Relation type (e.g. configures, depends_on)", id="crud-edge-rel")
            yield Static(id="crud-buttons-bar")
            yield Static(id="crud-relations-history")

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")
        for st in self.query(Static):
            st.auto_links = False
        self._refresh_chrome()
        if self.is_create:
            self.query_one("#crud-name", Input).focus()
        else:
            self.query_one("#crud-nl-input", Input).focus()

    def _refresh_chrome(self) -> None:
        from rich import box
        from rich.panel import Panel

        th = get_theme(self.theme_mode)
        cname = getattr(self.node_obj, "canonical_name", self.target) if self.node_obj else self.target
        cat = getattr(self.node_obj, "category", "architecture") if self.node_obj else "architecture"
        shape, _cat_lbl = get_category_shape(cat)
        mode_title = (
            "CREATE NEW CONCEPT NODE"
            if self.is_create
            else f"{shape} SELECTED NODE EXPLANATION & INSPECTOR · {cname}"
        )
        head = Table.grid(expand=True)
        head.add_column(justify="left")
        head.add_column(justify="right")
        pin_lbl = "★ PINNED: YES" if self.pinned_state else "☆ PINNED: NO"
        right = Text()
        right.append(f"[ {pin_lbl} ]", style=_modal_click(th.s_pill_on if self.pinned_state else th.s_ink, "toggle_pin"))
        right.append("  ")
        right.append("[ × Close (Esc) ]", style=_modal_click(th.s_ink, "cancel"))
        head.add_row(Text(mode_title, style=th.s_strong), right)
        self.query_one("#crud-header-bar", Static).update(head)

        # Build plain-English explanation box
        if not self.is_create and self.node_obj is not None:
            edges = (
                list(self.tui.lake.list_edges(node_id=self.node_obj.node_id, active_only=True))
                if hasattr(self.tui.lake, "list_edges")
                else []
            )
            revs = (
                list(self.tui.lake.get_belief_history(self.node_obj.node_id))
                if hasattr(self.tui.lake, "get_belief_history")
                else []
            )
            node_map = {
                n.node_id: n
                for n in (
                    self.tui.lake.list_concepts(include_tombstoned=True)
                    if hasattr(self.tui.lake, "list_concepts")
                    else []
                )
            }
            prov = revs[-1].provenance_type if revs else "agent_turn"
            expl = explain_concept_node(
                node=self.node_obj,
                provenance=prov,
                revision_count=max(1, len(revs)),
                edges=edges,
                node_by_id=node_map,
            )
            exp_lines = [
                Text.assemble(
                    (f"{expl['shape']} {expl['title']}  ", th.s_strong),
                    (f"[{self.node_obj.category.upper()} · {int(round(self.node_obj.confidence * 100))}% confidence]", th.s_60),
                    overflow="fold",
                ),
                Text.assemble(("• What this node represents:\n  ", th.s_strong), (expl["what_it_is"].replace("\n", "\n  "), th.s_ink), overflow="fold"),
                Text.assemble(("• Why it matters: ", th.s_strong), (expl["why_it_matters"], th.s_60), overflow="fold"),
                Text.assemble(("• Recorded by:    ", th.s_strong), (expl["origin"], th.s_60), overflow="fold"),
                Text.assemble(("• Graph links:    ", th.s_strong), (expl["connections"], th.s_60), overflow="fold"),
            ]
            from context_palace.transcript_context import resolve_surrounding_chat

            focus_rev = revs[-1] if revs else None
            focus_aid = (getattr(focus_rev, "source_agent_id", None) if focus_rev else None) or getattr(
                self.node_obj, "source_agent_id", ""
            )
            focus_tid = int(getattr(focus_rev, "turn_id", 1) or 1) if focus_rev else 1
            chat_turns, chat_src = resolve_surrounding_chat(
                self.tui.lake,
                agent_id=focus_aid,
                turn_id=focus_tid,
                value_hint=self.node_obj.active_value or "",
                window=2,
            )
            if chat_turns:
                exp_lines.append(
                    Text.assemble(
                        (f"• Surrounding chat ({chat_src} · {focus_aid}):", th.s_strong),
                    )
                )
                for ct in chat_turns[-5:]:
                    rb = "YOU" if ct.role in ("user", "human", "operator") else ("MEM" if ct.role == "memory" else "AGT")
                    mk = "▸" if ct.is_target else " "
                    snippet = clean_sentence_preview(ct.content, max_len=220)
                    exp_lines.append(
                        Text(
                            f"  {mk} {rb} t{ct.turn_id}: {snippet}",
                            style=th.s_strong if ct.is_target else th.s_45,
                            overflow="fold",
                        )
                    )
            self.query_one("#crud-explanation-box", Static).update(
                Panel(
                    Group(*exp_lines),
                    title=Text(" WHAT THIS NODE REPRESENTS ", style=th.s_strong),
                    title_align="left",
                    border_style=th.s_45,
                    box=box.ROUNDED,
                    padding=(0, 1),
                )
            )
        else:
            self.query_one("#crud-explanation-box", Static).update(
                Text("Describe a new concept below in plain English or fill the form fields.", style=th.s_60)
            )

        nl_btns = Text()
        nl_btns.append(
            "[ ↵ Apply Plain-English Update ]",
            style=_modal_click(th.s_pill_on, "apply_nl"),
        )
        nl_btns.append(
            '   Examples: "set value to ...", "confidence 99%", "pin this", "link to X"',
            style=th.s_45,
        )
        self.query_one("#crud-nl-actions", Static).update(Group(nl_btns, Text("")))

        btns = Text()
        save_lbl = "[ + Create Concept ]" if self.is_create else "[ 💾 Save Form Changes ]"
        btns.append(save_lbl, style=_modal_click(th.s_pill_on, "save"))
        btns.append("  ")
        btns.append("[ 💉 Pin & Inject Capsule ]", style=_modal_click(th.s_strong, "pin_and_inject"))
        if not self.is_create:
            btns.append("  ")
            btns.append("[ 🗒 Full Chat Log ]", style=_modal_click(th.s_strong, "open_chat_log"))
            btns.append("  ")
            btns.append("[ 🗑 Soft Delete ]", style=_modal_click(th.s_ink, "soft_delete"))
            btns.append("  ")
            btns.append("[ ✕ Hard Delete ]", style=_modal_click(th.s_ink, "hard_delete"))
            btns.append("  ")
            btns.append("[ + New ]", style=_modal_click(th.s_ink, "switch_to_new"))
        btns.append("  ")
        btns.append("[ Cancel ]", style=_modal_click(th.s_45, "cancel"))
        self.query_one("#crud-buttons-bar", Static).update(Group(Text(""), btns, Text("")))

        # Render active edges & belief revision history with clickable actions
        details: List[Any] = []
        if not self.is_create and self.node_obj is not None:
            edges = (
                list(self.tui.lake.list_edges(node_id=self.node_obj.node_id, active_only=True))
                if hasattr(self.tui.lake, "list_edges")
                else []
            )
            details.append(Text(f"ACTIVE RELATION EDGES ({len(edges)})", style=th.s_label))
            if not edges:
                details.append(Text("  (no active edges · fill 'Add Relationship Edge' above and click Save)", style=th.s_45))
            for e in edges[:8]:
                row = Text("  ")
                row.append(f"{e.source_id} ", style=th.s_60)
                row.append(f"─[{e.relation_type}]→ ", style=th.s_ink)
                row.append(f"{e.target_id}  ", style=th.s_strong)
                row.append("[Delete Edge ×]", style=_modal_click(th.s_45, "remove_edge", e.edge_id))
                details.append(row)
            details.append(Text(""))

            revs = (
                list(self.tui.lake.get_belief_history(self.node_obj.node_id))
                if hasattr(self.tui.lake, "get_belief_history")
                else []
            )
            details.append(Text(f"BITEMPORAL BELIEF REVISION HISTORY ({len(revs)})", style=th.s_label))
            for rev in reversed(revs[-8:]):
                state = "ACTIVE" if rev.valid_to is None else "SUPERSEDED"
                rline = Text("  ")
                rline.append(f"{state:<10} ", style=th.s_strong if state == "ACTIVE" else th.s_45)
                rline.append(f"{rev.provenance_type:<14} ", style=th.s_60)
                rline.append(f"conf {rev.confidence:.2f}  ", style=th.s_60)
                rline.append(f"{clean_sentence_preview(rev.value, max_len=72)}  ", style=th.s_ink)
                rline.append("[Restore Value]", style=_modal_click(th.s_strong, "restore_revision", rev.value))
                rline.append("  ")
                rline.append("[Time-Travel Here]", style=_modal_click(th.s_45, "time_travel_to", str(rev.valid_from)))
                details.append(rline)
        self.query_one("#crud-relations-history", Static).update(Group(*details) if details else Text(""))

    def _collect_fields(self) -> Dict[str, Any]:
        name = " ".join(self.query_one("#crud-name", Input).value.split())[:120].strip()
        cat = self.query_one("#crud-category", Input).value.strip() or "architecture"
        val = self.query_one("#crud-value", Input).value.strip()
        conf_raw = self.query_one("#crud-confidence", Input).value.strip()
        summary = self.query_one("#crud-summary", Input).value.strip()
        edge_tgt = self.query_one("#crud-edge-target", Input).value.strip()
        edge_rel = self.query_one("#crud-edge-rel", Input).value.strip() or "related_to"
        try:
            conf = max(0.0, min(1.0, float(conf_raw)))
        except ValueError:
            conf = 0.95
        return {
            "canonical_name": name,
            "category": cat,
            "value": val,
            "confidence": conf,
            "summary": summary if summary else None,
            "pinned": self.pinned_state,
            "edge_target": edge_tgt,
            "edge_relation": edge_rel,
        }

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "crud-nl-input" and event.input.value.strip():
            self.action_apply_nl()
            return
        self.action_save()

    def action_apply_nl(self) -> None:
        nl_text = self.query_one("#crud-nl-input", Input).value.strip()
        if not nl_text:
            return
        default_name = getattr(self.node_obj, "canonical_name", self.target) if self.node_obj else self.target
        self.dismiss({"op": "nl", "instruction": nl_text, "default_node_name": default_name})

    def action_toggle_pin(self) -> None:
        self.pinned_state = not self.pinned_state
        self._refresh_chrome()

    def action_restore_revision(self, value: str) -> None:
        self.query_one("#crud-value", Input).value = value

    def action_time_travel_to(self, ts_str: str) -> None:
        try:
            ts = float(ts_str)
        except ValueError:
            return
        self.dismiss({"op": "time_travel", "as_of": ts})

    def action_remove_edge(self, edge_id: str) -> None:
        self.tui.execute_key_action("e", {"op": "delete", "edge_id": edge_id, "hard": False})
        self._refresh_chrome()

    def action_switch_to_new(self) -> None:
        self.is_create = True
        self.node_obj = None
        self.target = ""
        self.pinned_state = False
        self.query_one("#crud-name", Input).value = ""
        self.query_one("#crud-value", Input).value = ""
        self.query_one("#crud-summary", Input).value = ""
        self._refresh_chrome()
        self.query_one("#crud-name", Input).focus()

    def action_save(self) -> None:
        fields = self._collect_fields()
        if not fields["canonical_name"]:
            return
        if self.is_create:
            self.dismiss({"op": "create", "payload": fields})
        else:
            orig_id = getattr(self.node_obj, "node_id", self.target)
            fields["node_id_or_name"] = orig_id
            fields["new_value"] = fields["value"]
            fields["new_canonical_name"] = fields["canonical_name"]
            self.dismiss({"op": "update", "payload": fields})

    def action_pin_and_inject(self) -> None:
        fields = self._collect_fields()
        target_name = fields["canonical_name"] or self.target
        self.dismiss({"op": "pin_inject", "node_id_or_name": target_name})

    def action_soft_delete(self) -> None:
        orig_id = getattr(self.node_obj, "canonical_name", self.target)
        self.dismiss({"op": "delete", "node_id_or_name": orig_id, "hard": False})

    def action_hard_delete(self) -> None:
        orig_id = getattr(self.node_obj, "canonical_name", self.target)
        self.dismiss({"op": "delete", "node_id_or_name": orig_id, "hard": True})

    def action_open_chat_log(self) -> None:
        if self.node_obj is None:
            return
        revs = (
            list(self.tui.lake.get_belief_history(self.node_obj.node_id))
            if hasattr(self.tui.lake, "get_belief_history")
            else []
        )
        focus_rev = revs[-1] if revs else None
        aid = (getattr(focus_rev, "source_agent_id", None) if focus_rev else None) or getattr(
            self.node_obj, "source_agent_id", ""
        )
        tid = int(getattr(focus_rev, "turn_id", 0) or 0) if focus_rev else 0
        self.app.push_screen(
            SessionChatScreen(
                self.tui,
                agent_id=aid,
                focus_turn_id=tid,
                focus_concept=self.node_obj.canonical_name,
                value_hint=self.node_obj.active_value or "",
                theme_mode=self.theme_mode,
            )
        )

    def action_cancel(self) -> None:
        self.dismiss(None)


class AgentCrudScreen(ModalScreen[Optional[Dict[str, Any]]]):
    """Interactive CRUD Modal for creating, updating, compacting, or deleting an AgentSession."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    DEFAULT_CSS = f"""
    AgentCrudScreen {{
        align: center middle;
        background: {DARK_BG} 75%;
    }}
    AgentCrudScreen.theme-light {{
        background: {LIGHT_BG} 75%;
    }}
    AgentCrudScreen > Vertical {{
        width: 82;
        height: auto;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 1 2;
    }}
    AgentCrudScreen.theme-light > Vertical {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    AgentCrudScreen .crud-label {{
        color: {DARK_INK_45};
    }}
    AgentCrudScreen.theme-light .crud-label {{
        color: {LIGHT_INK_45};
    }}
    AgentCrudScreen Input {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK_45};
        padding: 0 1;
    }}
    AgentCrudScreen.theme-light Input {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK_45};
    }}
    """

    def __init__(self, tui: Any, agent_id: str = "", theme_mode: str = "dark") -> None:
        super().__init__()
        self.tui = tui
        self.agent_id = agent_id.strip()
        self.theme_mode = theme_mode
        self.sess = (
            self.tui.lake.get_agent_session(self.agent_id)
            if (self.agent_id and hasattr(self.tui.lake, "get_agent_session"))
            else None
        )

    def compose(self) -> ComposeResult:
        from rich import box
        from rich.panel import Panel

        th = get_theme(self.theme_mode)
        aid = self.sess.agent_id if self.sess else self.agent_id
        harness = self.sess.harness_type if self.sess else "antigravity"
        model = self.sess.model_id if self.sess else "gemini-4-argon"
        used = str(self.sess.used_tokens) if self.sess else "0"
        max_tok = str(self.sess.max_context_tokens) if self.sess else "1000000"

        title = f"AGENT SESSION INSPECTOR & CRUD · {aid}" if aid else "REGISTER NEW AGENT SESSION"
        with Vertical():
            yield Label(title, classes="prompt-title")
            if self.sess is not None:
                nodes = (
                    list(self.tui.lake.list_concepts(include_tombstoned=False))
                    if hasattr(self.tui.lake, "list_concepts")
                    else []
                )
                owned = [n for n in nodes if n.source_agent_id == aid]
                owned.sort(key=lambda n: n.updated_at, reverse=True)
                latest_text = owned[0].active_value if owned else f"{harness} {model} session"
                topic_3_5 = summarize_3_to_5_words(latest_text, fallback=aid)
                headroom = max(0, self.sess.max_context_tokens - self.sess.used_tokens)
                status_explain = (
                    "HEALTHY — plenty of context window headroom remaining."
                    if not self.sess.needs_compaction
                    else "NEEDS COMPACTION — over 75% of context window used; click Compact below."
                )
                sess_lines = [
                    Text.assemble(("• Latest Topic (3–5w): ", th.s_strong), (topic_3_5, th.s_ink)),
                    Text.assemble(
                        ("• Latest Activity:     ", th.s_strong),
                        (latest_text[:72], th.s_60),
                    ),
                    Text.assemble(
                        ("• Window Health:       ", th.s_strong),
                        (
                            f"{self.sess.utilization_pct:.2f}% used ({headroom:,} tokens free) — {status_explain}",
                            th.s_60,
                        ),
                    ),
                    Text.assemble(
                        ("• Concepts Recorded:   ", th.s_strong),
                        (f"{len(owned)} active concept node(s) in the lake", th.s_60),
                    ),
                ]
                from context_palace.window_identity import describe_window

                desc = describe_window(self.sess)
                if desc["has_identity"]:
                    loc_detail = desc["full_location"] or desc["host"] or "-"
                    ws_detail = desc["cwd_short"] or desc["project"] or "-"
                    sess_lines.insert(
                        0,
                        Text.assemble(
                            ("• Machine / Process:   ", th.s_strong),
                            (f"{desc['display_label']}  ({loc_detail} · cwd {ws_detail})", th.s_60),
                        ),
                    )
                yield Static(
                    Panel(
                        Group(*sess_lines),
                        title=Text(" WHAT THIS SESSION REPRESENTS ", style=th.s_strong),
                        title_align="left",
                        border_style=th.s_45,
                        box=box.ROUNDED,
                        padding=(0, 1),
                    )
                )
            yield Label("AUTO-POPULATED SESSION FIELDS (EDIT BELOW IF NEEDED)", classes="crud-label")
            yield Label("AGENT ID", classes="crud-label")
            yield Input(value=aid, id="agent-id")
            yield Label("HARNESS TYPE (antigravity · claude-code · codex · ollama)", classes="crud-label")
            yield Input(value=harness, id="agent-harness")
            yield Label("MODEL ID", classes="crud-label")
            yield Input(value=model, id="agent-model")
            yield Label("USED TOKENS", classes="crud-label")
            yield Input(value=used, id="agent-used")
            yield Label("MAX CONTEXT WINDOW TOKENS", classes="crud-label")
            yield Input(value=max_tok, id="agent-max")

            btns = Text()
            btns.append("[ 💾 Save Session ]", style=_modal_click(th.s_pill_on, "save"))
            btns.append("  ")
            btns.append("[ 💉 Compact / Inject Capsule ]", style=_modal_click(th.s_strong, "compact"))
            if self.sess is not None:
                btns.append("  ")
                btns.append("[ 🗑 Delete Session ]", style=_modal_click(th.s_ink, "delete_session"))
            btns.append("  ")
            btns.append("[ Cancel (Esc) ]", style=_modal_click(th.s_45, "cancel"))
            yield Static(Group(Text(""), btns))

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")
        for st in self.query(Static):
            st.auto_links = False
        self.query_one("#agent-id", Input).focus()

    def _collect(self) -> Dict[str, Any]:
        aid = self.query_one("#agent-id", Input).value.strip()
        harness = self.query_one("#agent-harness", Input).value.strip() or "antigravity"
        model = self.query_one("#agent-model", Input).value.strip() or "gemini-4-argon"
        try:
            used = max(0, int(self.query_one("#agent-used", Input).value.replace(",", "").strip()))
        except ValueError:
            used = 0
        try:
            max_tok = max(1024, int(self.query_one("#agent-max", Input).value.replace(",", "").strip()))
        except ValueError:
            max_tok = 1_000_000
        return {
            "agent_id": aid,
            "harness_type": harness,
            "model_id": model,
            "used_tokens": used,
            "max_context_tokens": max_tok,
        }

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.action_save()

    def action_save(self) -> None:
        data = self._collect()
        if not data["agent_id"]:
            return
        self.dismiss({"op": "upsert", "payload": data})

    def action_compact(self) -> None:
        data = self._collect()
        if not data["agent_id"]:
            return
        self.dismiss({"op": "compact", "payload": data})

    def action_delete_session(self) -> None:
        aid = self.query_one("#agent-id", Input).value.strip() or self.agent_id
        self.dismiss({"op": "delete", "agent_id": aid})

    def action_cancel(self) -> None:
        self.dismiss(None)


class CrudHubScreen(ModalScreen[Optional[Dict[str, Any]]]):
    """
    Full-screen clickable CRUD Manager Hub listing all Concepts (active + tombstoned) and Agent Sessions
    with direct one-click [Edit], [Pin/Unpin], [Restore], [Soft Delete], [Hard Delete], and [+ Create] actions.
    """

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("c", "new_concept", "New Concept", show=False),
    ]

    DEFAULT_CSS = f"""
    CrudHubScreen {{
        background: {DARK_BG};
        padding: 1 2;
    }}
    CrudHubScreen.theme-light {{
        background: {LIGHT_BG};
    }}
    CrudHubScreen > VerticalScroll {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 1 2;
    }}
    CrudHubScreen.theme-light > VerticalScroll {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    """

    def __init__(self, tui: Any, theme_mode: str = "dark") -> None:
        super().__init__()
        self.tui = tui
        self.theme_mode = theme_mode

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="crud-hub-scroll"):
            yield Static(id="crud-hub-body")

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")
        for st in self.query(Static):
            st.auto_links = False
        self._render_hub()

    def _render_hub(self) -> None:
        th = get_theme(self.theme_mode)
        nodes = (
            list(self.tui.lake.list_concepts(include_tombstoned=True))
            if hasattr(self.tui.lake, "list_concepts")
            else []
        )
        sessions = self.tui._fetch_agent_sessions()

        top = Table.grid(expand=True)
        top.add_column(justify="left")
        top.add_column(justify="right")
        actions = Text()
        actions.append("[ + Create Concept ]", style=_modal_click(th.s_pill_on, "new_concept"))
        actions.append("  ")
        actions.append("[ + Register Agent ]", style=_modal_click(th.s_strong, "new_agent"))
        actions.append("  ")
        actions.append("[ × Back to Palace (Esc) ]", style=_modal_click(th.s_ink, "close"))
        top.add_row(
            Text(f"CRUD MANAGER HUB  ·  {len(nodes)} concepts · {len(sessions)} agent sessions", style=th.s_strong),
            actions,
        )

        ctBL = Table(
            show_header=True,
            show_lines=True,
            show_edge=False,
            expand=True,
            border_style=th.s_28,
            header_style=th.s_label,
            style=th.s_ink,
        )
        ctBL.add_column("CONCEPT", ratio=3)
        ctBL.add_column("CATEGORY", ratio=2)
        ctBL.add_column("ACTIVE BELIEF VALUE", ratio=4)
        ctBL.add_column("CONF", justify="right")
        ctBL.add_column("STATE", justify="center")
        ctBL.add_column("CRUD ACTIONS", justify="right", ratio=3)

        for n in nodes:
            cname = n.canonical_name
            state_txt = "TOMBSTONED" if n.tombstoned else ("PINNED" if n.pinned else "ACTIVE")
            act = Text()
            act.append("[Edit]", style=_modal_click(th.s_strong, "edit_concept", cname))
            act.append(" ")
            act.append(
                "[Unpin]" if n.pinned else "[Pin]",
                style=_modal_click(th.s_ink, "toggle_pin", cname),
            )
            act.append(" ")
            if n.tombstoned:
                act.append("[Restore]", style=_modal_click(th.s_strong, "restore_concept", cname))
            else:
                act.append("[Soft Del]", style=_modal_click(th.s_45, "soft_del", cname))
            act.append(" ")
            act.append("[Hard Del ×]", style=_modal_click(th.s_45, "hard_del", cname))

            ctBL.add_row(
                Text(cname, style=_modal_click(th.s_strong, "edit_concept", cname)),
                Text(n.category, style=th.s_60),
                Text(n.active_value[:56], style=_modal_click(th.s_ink, "edit_concept", cname)),
                Text(f"{n.confidence:.2f}", style=th.s_60),
                Text(state_txt, style=th.s_pill_on if n.pinned and not n.tombstoned else th.s_60),
                act,
            )

        stBL = Table(
            show_header=True,
            show_lines=True,
            show_edge=False,
            expand=True,
            border_style=th.s_28,
            header_style=th.s_label,
            style=th.s_ink,
        )
        stBL.add_column("AGENT ID", ratio=3)
        stBL.add_column("HARNESS", ratio=2)
        stBL.add_column("MODEL", ratio=3)
        stBL.add_column("UTILIZATION", ratio=3)
        stBL.add_column("CRUD ACTIONS", justify="right", ratio=3)
        for s in sessions:
            aid = s.agent_id
            sact = Text()
            sact.append("[Edit]", style=_modal_click(th.s_strong, "edit_agent", aid))
            sact.append(" ")
            sact.append("[Compact]", style=_modal_click(th.s_ink, "compact_agent", aid))
            sact.append(" ")
            sact.append("[Delete ×]", style=_modal_click(th.s_45, "del_agent", aid))
            stBL.add_row(
                Text(aid, style=_modal_click(th.s_strong, "edit_agent", aid)),
                Text(s.harness_type, style=th.s_60),
                Text(s.model_id, style=th.s_60),
                Text(f"{s.used_tokens:,} / {s.max_context_tokens:,} ({s.utilization_pct:.1f}%)", style=th.s_ink),
                sact,
            )

        self.query_one("#crud-hub-body", Static).update(
            Group(
                top,
                Text(""),
                Text("CONCEPT NODES (CLICK ANY ROW OR ACTION TO MANAGE)", style=th.s_label),
                ctBL,
                Text(""),
                Text("AGENT SESSIONS", style=th.s_label),
                stBL,
            )
        )

    def action_new_concept(self) -> None:
        self.dismiss({"next": "create_concept"})

    def action_new_agent(self) -> None:
        self.dismiss({"next": "edit_agent", "agent_id": ""})

    def action_edit_concept(self, name: str) -> None:
        self.dismiss({"next": "edit_concept", "name": name})

    def action_toggle_pin(self, name: str) -> None:
        node = self.tui.lake.get_concept(name, include_tombstoned=True)
        if node is not None:
            self.tui.lake.pin_concept(name, pinned=not node.pinned)
        self._render_hub()

    def action_restore_concept(self, name: str) -> None:
        node = self.tui.lake.get_concept(name, include_tombstoned=True)
        if node is not None:
            self.tui.execute_key_action("u", {"node_id_or_name": name, "new_value": node.active_value})
        self._render_hub()

    def action_soft_del(self, name: str) -> None:
        self.tui.execute_key_action("d", {"node_id_or_name": name, "hard": False})
        self._render_hub()

    def action_hard_del(self, name: str) -> None:
        self.tui.execute_key_action("d", {"node_id_or_name": name, "hard": True})
        self._render_hub()

    def action_edit_agent(self, agent_id: str) -> None:
        self.dismiss({"next": "edit_agent", "agent_id": agent_id})

    def action_compact_agent(self, agent_id: str) -> None:
        res = self.tui.execute_key_action(
            "compact", {"agent_id": agent_id, "query": "compaction", "dispatch": True}
        )
        sidecar = res.get("sidecar_path") or "sidecar"
        clause = _compact_dispatch_clause(res)
        if clause is None:
            msg = f"Compacted & queued capsule for {agent_id} ({sidecar})"
        elif (res.get("dispatch") or {}).get("dispatched"):
            msg = f"{clause}; capsule queued for {agent_id} ({sidecar})"
        else:
            msg = f"Queued compact capsule for {agent_id} ({sidecar}); {clause}"
        try:
            self.app.notify(msg, timeout=5)
        except Exception:
            pass
        self._render_hub()

    def action_del_agent(self, agent_id: str) -> None:
        self.tui.execute_key_action("s", {"op": "delete", "agent_id": agent_id})
        self._render_hub()

    def action_close(self) -> None:
        self.dismiss(None)


class InventoryScreen(ModalScreen[None]):
    """Full-screen, scrollable, untruncated lake inventory ([l] List All)."""

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("l", "close", "Close", show=False),
    ]

    DEFAULT_CSS = f"""
    InventoryScreen {{
        background: {DARK_BG};
        padding: 1 2;
    }}
    InventoryScreen.theme-light {{
        background: {LIGHT_BG};
    }}
    InventoryScreen > VerticalScroll {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 0 1;
        scrollbar-size-vertical: 1;
        scrollbar-color: {DARK_INK_45};
        scrollbar-color-hover: {DARK_INK};
        scrollbar-color-active: {DARK_INK};
        scrollbar-background: {DARK_BG};
        scrollbar-background-hover: {DARK_BG};
        scrollbar-background-active: {DARK_BG};
    }}
    InventoryScreen.theme-light > VerticalScroll {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
        scrollbar-color: {LIGHT_INK_45};
        scrollbar-color-hover: {LIGHT_INK};
        scrollbar-color-active: {LIGHT_INK};
        scrollbar-background: {LIGHT_BG};
        scrollbar-background-hover: {LIGHT_BG};
        scrollbar-background-active: {LIGHT_BG};
    }}
    InventoryScreen Static {{
        background: {DARK_BG};
        color: {DARK_INK};
    }}
    InventoryScreen.theme-light Static {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
    }}
    InventoryScreen .inv-title {{
        text-style: bold;
    }}
    InventoryScreen .inv-hint {{
        color: {DARK_INK_45};
    }}
    InventoryScreen.theme-light .inv-hint {{
        color: {LIGHT_INK_45};
    }}
    """

    def __init__(self, title: str, body: str, theme_mode: str = "dark") -> None:
        super().__init__()
        self.title_text = title
        self.body = body
        self.theme_mode = theme_mode

    def compose(self) -> ComposeResult:
        th = get_theme(self.theme_mode)
        with VerticalScroll(id="inventory"):
            yield Static("LIST ALL  ·  " + self.title_text, classes="inv-title")
            hint = Text("esc / q / l = back to the palace  ·  ")
            hint.append("[ × Close Inventory ]", style=_modal_click(th.s_strong, "close"))
            yield Static(hint, classes="inv-hint")
            yield Static(Text(self.body), id="inventory-body")

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")

    def action_close(self) -> None:
        self.dismiss(None)


class DragDropCard(Static):
    """Draggable / Droppable card widget inside DragDropStudioScreen."""

    allow_select = False

    def __init__(
        self,
        renderable: Any = "",
        dnd_kind: str = "",
        dnd_id: str = "",
        dnd_label: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(renderable, **kwargs)
        self.dnd_kind = dnd_kind  # "concept", "window", "lake_dropzone", or "static"
        self.dnd_id = dnd_id
        self.dnd_label = dnd_label

    def set_card(
        self,
        renderable: Any,
        dnd_kind: str = "",
        dnd_id: str = "",
        dnd_label: str = "",
    ) -> None:
        self.dnd_kind = dnd_kind
        self.dnd_id = dnd_id
        self.dnd_label = dnd_label
        self.display = True
        self.update(renderable)


class DragDropStudioScreen(ModalScreen[None]):
    """
    Split-screen Drag & Drop Context Studio bridging:
      Left Column:  Centralized SQLite Context Lake (~/.context_palace/context_lake.db)
      Right Column: Actual Open Agent Context Windows (Live running terminal sessions only)
    Supports both continuous mouse drag-and-drop (press -> move -> release) and click-to-transfer,
    with 3-5 word summaries on every card.
    """

    allow_select = False

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("w", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("m", "sync_windows", "Sync Windows", show=False),
    ]

    DEFAULT_CSS = f"""
    DragDropStudioScreen {{
        background: {DARK_BG};
        padding: 1 2;
    }}
    DragDropStudioScreen.theme-light {{
        background: {LIGHT_BG};
    }}
    #dnd-root {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 1 2;
        height: 1fr;
    }}
    DragDropStudioScreen.theme-light #dnd-root {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    #dnd-header {{
        height: auto;
        margin-bottom: 1;
    }}
    #dnd-status-banner {{
        height: auto;
        margin-bottom: 1;
    }}
    #dnd-columns {{
        height: 1fr;
    }}
    .dnd-col {{
        width: 1fr;
        height: 1fr;
        border: round {DARK_INK_45};
        padding: 0 1;
        margin-right: 1;
    }}
    DragDropStudioScreen.theme-light .dnd-col {{
        border: round {LIGHT_INK_45};
    }}
    .dnd-card {{
        height: auto;
        margin-bottom: 1;
    }}
    """

    def __init__(self, tui: Any, theme_mode: str = "dark", initial_drag: Optional[Dict[str, str]] = None) -> None:
        super().__init__()
        self.tui = tui
        self.theme_mode = theme_mode
        self.drag_state: Optional[Dict[str, str]] = initial_drag

    def compose(self) -> ComposeResult:
        with Vertical(id="dnd-root"):
            yield Static(id="dnd-header")
            yield Static(id="dnd-status-banner")
            with Horizontal(id="dnd-columns"):
                with VerticalScroll(classes="dnd-col", id="dnd-lake-col"):
                    yield Vertical(id="dnd-lake-cards")
                with VerticalScroll(classes="dnd-col", id="dnd-windows-col"):
                    yield Vertical(id="dnd-windows-cards")

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")
        for st in self.query(Static):
            st.auto_links = False
        self._render_studio()

    def _update_banner_only(self) -> None:
        from rich import box
        from rich.panel import Panel

        th = get_theme(self.theme_mode)
        if self.drag_state:
            kind = self.drag_state.get("kind", "concept")
            lbl = self.drag_state.get("label", self.drag_state.get("id", ""))
            src_id = self.drag_state.get("id", "")
            target_hint = (
                "Release mouse over (or click) any Open Context Window on the RIGHT to inject this SQLite context!"
                if kind == "concept"
                else "Release mouse over (or click) the Centralized SQLite Lake on the LEFT (or another Window) to drop!"
            )
            txt = Text()
            txt.append(f"✋ DRAGGING {kind.upper()}: '{lbl}' ({src_id})  ──►  ", style=th.s_strong)
            txt.append(target_hint, style=th.s_ink)
            txt.append("   ", style=th.s_45)
            txt.append("[ × Cancel Drag ]", style=_modal_click(th.s_45, "cancel_drag"))
        else:
            txt = Text(
                "Drag & Drop any card between the CENTRALIZED SQLITE LAKE (Left) and ACTUAL OPEN AGENT WINDOWS (Right) — or click a card to pick it up and click destination to drop.",
                style=th.s_60,
            )
        self.query_one("#dnd-status-banner", Static).update(
            Panel(txt, box=box.ROUNDED, border_style=th.s_strong if self.drag_state else th.s_28, padding=(0, 1))
        )

    def _sync_card_list(
        self,
        container: Vertical,
        specs: List[Tuple[Any, str, str, str]],
    ) -> None:
        """
        Update existing DragDropCard children in-place without ever calling .remove().
        This guarantees no detached widget with `parent is None` can ever be hit by Textual's MouseDown dispatcher.
        """
        existing = [c for c in container.children if isinstance(c, DragDropCard)]
        for i, (renderable, kind, cid, label) in enumerate(specs):
            if i < len(existing):
                existing[i].set_card(renderable, dnd_kind=kind, dnd_id=cid, dnd_label=label)
            else:
                container.mount(
                    DragDropCard(
                        renderable,
                        dnd_kind=kind,
                        dnd_id=cid,
                        dnd_label=label,
                        classes="dnd-card",
                    )
                )
        for j in range(len(specs), len(existing)):
            existing[j].dnd_kind = ""
            existing[j].dnd_id = ""
            existing[j].dnd_label = ""
            existing[j].display = False

    def _render_studio(self) -> None:
        from rich import box
        from rich.panel import Panel
        from context_palace.summarizer import get_session_topic_summary

        th = get_theme(self.theme_mode)
        sessions = self.tui._fetch_agent_sessions()
        nodes = (
            list(self.tui.lake.list_concepts(include_tombstoned=False))
            if hasattr(self.tui.lake, "list_concepts")
            else []
        )

        # Header
        top = Table.grid(expand=True)
        top.add_column(justify="left")
        top.add_column(justify="right")
        actions = Text()
        actions.append("[ ⟳ Sync Live Open Windows (m) ]", style=_modal_click(th.s_strong, "sync_windows"))
        actions.append("  ")
        actions.append("[ × Back to Palace (Esc / w) ]", style=_modal_click(th.s_ink, "close"))
        top.add_row(
            Text(
                f"⇄ DRAG & DROP CONTEXT STUDIO  ·  {len(nodes)} SQLite Lake Concepts ↔ {len(sessions)} Live Open Window(s)",
                style=th.s_strong,
            ),
            actions,
        )
        self.query_one("#dnd-header", Static).update(top)
        self._update_banner_only()

        # Map which open windows currently have each concept injected
        concept_to_windows: Dict[str, List[str]] = {}
        for s in sessions:
            meta = s.metadata if isinstance(getattr(s, "metadata", None), dict) else {}
            for cname in (meta.get("injected_concepts") or []):
                concept_to_windows.setdefault(cname, []).append(s.agent_id)

        # Build Left Column Specs: Centralized SQLite Lake
        lake_container = self.query_one("#dnd-lake-cards", Vertical)
        lake_specs: List[Tuple[Any, str, str, str]] = []

        lake_drop_txt = Text()
        lake_drop_txt.append(
            "1. CENTRALIZED CONTEXT LAKE (SQLite DB: ~/.context_palace/context_lake.db)\n",
            style=th.s_strong,
        )
        lake_drop_txt.append(
            "[ ⬇ DROP LIVE WINDOW CONTEXT HERE TO SAVE INTO CENTRALIZED SQLITE DB ]",
            style=_modal_click(th.s_pill_on if (self.drag_state and self.drag_state.get("kind") == "window") else th.s_strong, "drop_on_lake"),
        )
        lake_specs.append(
            (
                Panel(lake_drop_txt, box=box.ROUNDED, border_style=th.s_45, padding=(0, 1)),
                "lake_dropzone",
                "sqlite_lake",
                "Centralized SQLite Lake",
            )
        )

        for idx, n in enumerate(nodes, start=1):
            cname = n.canonical_name
            shape, _ = get_category_shape(n.category)
            c_info = summarize_concept(cname, n.active_value, getattr(n, "summary", ""), n.category)
            short_topic = c_info["short_topic"]
            plain = c_info["plain_english"]
            in_wins = concept_to_windows.get(cname, [])

            l1 = Text()
            l1.append("[≡ DRAG] ", style=_modal_click(th.s_pill_on, "pickup_concept", cname))
            l1.append(f"{shape} #{idx} · {short_topic} ", style=_modal_click(th.s_strong, "pickup_concept", cname))
            l1.append(f"({cname} · {int(round(n.confidence * 100))}%)", style=th.s_60)
            if n.pinned:
                l1.append(" ★ PINNED", style=th.s_strong)

            l2 = Text(f"  Summary: {plain}", style=th.s_ink, overflow="fold")

            l3 = Text("  ")
            if in_wins:
                l3.append(f"In Windows: {', '.join(in_wins)}   ", style=th.s_strong)
            for s in sessions:
                l3.append(
                    f"[ ➔ Drop to {s.agent_id} ] ",
                    style=_modal_click(th.s_strong, "quick_drop_to_window", cname, s.agent_id),
                )

            card_panel = Panel(
                Group(l1, l2, l3),
                box=box.ROUNDED,
                border_style=th.s_strong if (self.drag_state and self.drag_state.get("id") == cname) else th.s_28,
                padding=(0, 1),
            )
            lake_specs.append((card_panel, "concept", cname, short_topic))

        self._sync_card_list(lake_container, lake_specs)

        # Build Right Column Specs: Actual Open Context Windows
        win_container = self.query_one("#dnd-windows-cards", Vertical)
        win_specs: List[Tuple[Any, str, str, str]] = []

        win_hdr = Text(
            f"2. ACTUAL OPEN CONTEXT WINDOWS ({len(sessions)} Live Running Terminal Sessions · Closed Windows Pruned)",
            style=th.s_strong,
        )
        win_specs.append((win_hdr, "static", "windows_header", "Open Windows Header"))

        if not sessions:
            win_specs.append(
                (
                    Panel(
                        Text("(0 open agent sessions detected — launch `agy` or `claude` in a terminal)"),
                        box=box.ROUNDED,
                        border_style=th.s_28,
                    ),
                    "static",
                    "windows_empty",
                    "Empty Windows",
                )
            )
        node_by_cname = {n.canonical_name: n for n in nodes}
        from context_palace.window_identity import describe_window

        for s in sessions:
            aid = s.agent_id
            desc = describe_window(s)
            topic_3_5w, latest_detail = get_session_topic_summary(s)
            meta = s.metadata if isinstance(getattr(s, "metadata", None), dict) else {}
            injected = list(meta.get("injected_concepts") or [])

            w1 = Text()
            w1.append(f"● OPEN WINDOW: {desc['display_label']}  ", style=th.s_strong)
            loc_str = f" · {desc['full_location']}" if desc["full_location"] else ""
            cwd_str = f" · {desc['cwd_short']}" if (desc["cwd_short"] and desc["cwd_short"] != "~") else ""
            w1.append(
                f"({s.harness_type} · {desc['model_label']}{loc_str}{cwd_str} · {s.used_tokens:,}/{s.max_context_tokens:,} tok · {s.utilization_pct:.1f}%)",
                style=th.s_60,
            )

            w2 = Text.assemble(
                ("  Window Topic Summary (3-5w): ", th.s_60),
                (topic_3_5w, th.s_strong),
            )
            w3 = Text(f"  Latest Prompt: \"{latest_detail[:82]}\"", style=th.s_60, overflow="fold")

            w_actions = Text("  ")
            w_actions.append(
                f"[ ⬇ DROP SQLITE CONTEXT INTO {aid} ]",
                style=_modal_click(
                    th.s_pill_on if (self.drag_state and self.drag_state.get("kind") == "concept") else th.s_strong,
                    "drop_on_window",
                    aid,
                ),
            )
            w_actions.append("   ")
            w_actions.append(
                "[ ⬅ Drag / Save Window Topic to SQLite Lake ]",
                style=_modal_click(th.s_ink, "save_window_to_lake", aid),
            )

            inj_lines: List[Any] = [
                Text(f"  SQLite Context Items Injected in {aid} ({len(injected)}):", style=th.s_label)
            ]
            if not injected:
                inj_lines.append(
                    Text("    (Drag any concept card from the Left SQLite Lake and drop it here)", style=th.s_45)
                )
            else:
                for ic_name in injected:
                    ic_node = node_by_cname.get(ic_name)
                    if ic_node:
                        ic_shape, _ = get_category_shape(ic_node.category)
                        ic_info = summarize_concept(ic_name, ic_node.active_value, ic_node.summary, ic_node.category)
                        ic_summary = f"{ic_shape} {ic_info['short_topic']} — {ic_info['plain_english'][:52]}"
                    else:
                        ic_summary = f"◆ {ic_name}"
                    row_t = Text("    • ")
                    row_t.append(ic_summary, style=th.s_ink)
                    row_t.append(f" ({ic_name})  ", style=th.s_60)
                    row_t.append("[× Remove]", style=_modal_click(th.s_45, "remove_from_window", ic_name, aid))
                    inj_lines.append(row_t)

            w_panel = Panel(
                Group(w1, w2, w3, Text(""), w_actions, Text(""), *inj_lines),
                box=box.ROUNDED,
                border_style=th.s_strong if (self.drag_state and self.drag_state.get("kind") == "concept") else th.s_45,
                padding=(0, 1),
            )
            win_specs.append((w_panel, "window", aid, topic_3_5w))

        self._sync_card_list(win_container, win_specs)

    def _find_dnd_card_at(self, screen_x: int, screen_y: int) -> Optional[DragDropCard]:
        try:
            widget, _ = self.get_widget_at(screen_x, screen_y)
        except Exception:
            return None
        cur: Any = widget
        while cur is not None:
            if isinstance(cur, DragDropCard):
                return cur
            cur = getattr(cur, "parent", None)
        return None

    def on_mouse_down(self, event: Any) -> None:
        card = self._find_dnd_card_at(event.screen_x, event.screen_y)
        if card is not None and card.dnd_kind in ("concept", "window"):
            self._mouse_down_card = card
            self._mouse_down_pos = (event.screen_x, event.screen_y)

    def on_mouse_move(self, event: Any) -> None:
        down_card = getattr(self, "_mouse_down_card", None)
        down_pos = getattr(self, "_mouse_down_pos", None)
        if down_card is not None and down_pos is not None:
            if abs(event.screen_x - down_pos[0]) + abs(event.screen_y - down_pos[1]) >= 2:
                if not self.drag_state or self.drag_state.get("id") != down_card.dnd_id:
                    self.drag_state = {
                        "kind": down_card.dnd_kind,
                        "id": down_card.dnd_id,
                        "label": down_card.dnd_label,
                    }
                    self._update_banner_only()

    def on_mouse_up(self, event: Any) -> None:
        down_card = getattr(self, "_mouse_down_card", None)
        self._mouse_down_card = None
        self._mouse_down_pos = None
        if not self.drag_state:
            return
        target_card = self._find_dnd_card_at(event.screen_x, event.screen_y)
        if target_card is None or (down_card is not None and target_card is down_card):
            return
        src_kind = self.drag_state.get("kind")
        src_id = self.drag_state.get("id", "")
        if src_kind == "concept" and target_card.dnd_kind == "window":
            self.drag_state = None
            self.tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": src_id, "agent_id": target_card.dnd_id})
            self._render_studio()
        elif src_kind == "window" and target_card.dnd_kind in ("lake_dropzone", "concept"):
            self.drag_state = None
            self.tui.execute_key_action("dnd", {"op": "window_to_lake", "agent_id": src_id})
            self._render_studio()
        elif src_kind == "window" and target_card.dnd_kind == "window" and target_card.dnd_id != src_id:
            self.drag_state = None
            self.tui.execute_key_action("dnd", {"op": "window_to_window", "source_agent_id": src_id, "target_agent_id": target_card.dnd_id})
            self._render_studio()

    def action_pickup_concept(self, cname: str) -> None:
        node = self.tui.lake.get_concept(cname, include_tombstoned=True)
        c_info = summarize_concept(cname, node.active_value if node else "")
        self.drag_state = {"kind": "concept", "id": cname, "label": c_info["short_topic"]}
        self._render_studio()

    def action_cancel_drag(self) -> None:
        self.drag_state = None
        self._render_studio()

    def action_quick_drop_to_window(self, cname: str, agent_id: str) -> None:
        self.drag_state = None
        self.tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": cname, "agent_id": agent_id})
        self._render_studio()

    def action_drop_on_window(self, agent_id: str) -> None:
        if self.drag_state and self.drag_state.get("kind") == "concept":
            cname = self.drag_state["id"]
            self.drag_state = None
            self.tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": cname, "agent_id": agent_id})
            self._render_studio()
            return
        if self.drag_state and self.drag_state.get("kind") == "window" and self.drag_state.get("id") != agent_id:
            src_agent = self.drag_state["id"]
            self.drag_state = None
            self.tui.execute_key_action("dnd", {"op": "window_to_window", "source_agent_id": src_agent, "target_agent_id": agent_id})
            self._render_studio()
            return
        # If nothing was picked up yet, pick up the currently selected node from the palace
        fallback_node = self.tui.selected_node_id
        if fallback_node:
            self.tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": fallback_node, "agent_id": agent_id})
            self._render_studio()

    def action_drop_on_lake(self) -> None:
        if self.drag_state and self.drag_state.get("kind") == "window":
            aid = self.drag_state["id"]
            self.drag_state = None
            self.tui.execute_key_action("dnd", {"op": "window_to_lake", "agent_id": aid})
            self._render_studio()

    def action_save_window_to_lake(self, agent_id: str) -> None:
        self.drag_state = None
        self.tui.execute_key_action("dnd", {"op": "window_to_lake", "agent_id": agent_id})
        self._render_studio()

    def action_remove_from_window(self, cname: str, agent_id: str) -> None:
        self.tui.execute_key_action("dnd", {"op": "remove_from_window", "node_id_or_name": cname, "agent_id": agent_id})
        self._render_studio()

    def action_sync_windows(self) -> None:
        self.tui.execute_key_action("m", {})
        self._render_studio()

    def action_close(self) -> None:
        self.dismiss(None)


# ============================================================================ Blocks view
BLOCKS_CSS = f"""
BlocksScreen {{
    background: {DARK_BG};
    color: {DARK_INK};
    padding: 0 1;
}}
BlocksScreen.theme-light {{
    background: {LIGHT_BG};
    color: {LIGHT_INK};
}}
#blocks-window {{
    background: {DARK_BG};
    border: round {DARK_INK};
    padding: 0 1;
    height: 1fr;
}}
BlocksScreen.theme-light #blocks-window {{
    background: {LIGHT_BG};
    border: round {LIGHT_INK};
}}
#blocks-header {{
    height: 2;
    margin-bottom: 1;
}}
#blocks-body {{
    height: 1fr;
}}
.bpane {{
    background: {DARK_BG};
    border: round {DARK_INK};
    border-title-color: {DARK_INK};
    border-subtitle-color: {DARK_INK_45};
    padding: 0 1;
    scrollbar-size-vertical: 1;
    scrollbar-color: {DARK_INK_45};
    scrollbar-background: {DARK_BG};
}}
BlocksScreen.theme-light .bpane {{
    background: {LIGHT_BG};
    border: round {LIGHT_INK};
    border-title-color: {LIGHT_INK};
    border-subtitle-color: {LIGHT_INK_45};
    scrollbar-color: {LIGHT_INK_45};
    scrollbar-background: {LIGHT_BG};
}}
#blocks-lake-pane {{
    width: 8fr;
    margin-right: 1;
}}
#blocks-win-pane {{
    width: 5fr;
}}
.bpane Static {{
    background: {DARK_BG};
}}
BlocksScreen.theme-light .bpane Static {{
    background: {LIGHT_BG};
}}
#blocks-inspector {{
    height: 6;
    border: round {DARK_INK_45};
    border-title-color: {DARK_INK_45};
    padding: 0 1;
}}
BlocksScreen.theme-light #blocks-inspector {{
    border: round {LIGHT_INK_45};
    border-title-color: {LIGHT_INK_45};
}}
#blocks-footer {{
    height: 2;
    border-top: solid {DARK_INK_16};
}}
BlocksScreen.theme-light #blocks-footer {{
    border-top: solid {LIGHT_INK_16};
}}
"""

BLOCKS_CSS += BLOCKS_OVERLAY_CSS

BLOCK_CONTESTED_SECONDS = 24 * 3600  # a ConflictResolutionEvent marks a block contested for a day


class BlocksScreen(Screen[None]):
    """
    `[b] Blocks` — every lake concept as a coloured brick (width = token footprint) on a wall where
    new blocks land on top and settled consensus sinks to the bedrock; every live agent window as a
    well whose fill is its real utilisation. Pick a block up with `space`, choose a window with
    `1-9` / `←→`, drop with `⏎` (same `dnd lake_to_window` injection as the Drag & Drop studio).
    Mouse: click a brick to select it (click again to open), drag it onto a well to drop.
    """

    DEFAULT_CSS = BLOCKS_CSS + CONTEXT_MENU_CSS + COMPACTION_BANNER_CSS
    ALLOW_SELECT = False
    AUTO_FOCUS = ""  # nothing focused: arrows/enter always reach the screen bindings
    COMMANDS = {BlocksCommands}
    TIP_DELAY = 0.45  # seconds the pointer must rest before a tooltip shows (tests override)

    BINDINGS = [
        Binding("escape", "back", "Back", show=False),
        Binding("b", "close", "Palace", show=False),
        Binding("up", "move('up')", show=False),
        Binding("down", "move('down')", show=False),
        Binding("left", "move('left')", show=False),
        Binding("right", "move('right')", show=False),
        Binding("space", "grab", "Grab", show=False),
        Binding("enter", "enter", "Open / Drop", show=False),
        Binding("i", "inject", "Inject", show=False),
        Binding("s", "drop_summary", "Drop summary", show=False),
        Binding("p", "pin", "Pin", show=False),
        Binding("z", "compact", "Compact", show=False),
        Binding("Z", "undo_compact", "Undo compact", show=False),
        Binding("f", "filter", "Filter", show=False),
        Binding("o", "cycle_sort", "Sort", show=False),
        Binding("n", "cycle_suggested", "Next", show=False),
        Binding("m", "models", "Models", show=False),
        Binding("t", "time_travel", "Time-Travel", show=False),
        Binding("u", "undo_or_update", "Update", show=False),
        Binding("g", "open_graph", "Graph", show=False),
        Binding("l", "open_list_all", "List All", show=False),
        Binding("v", "open_xray", "X-Ray", show=False),
        Binding("k", "toggle_theme", "Theme", show=False),
        Binding("shift+f10", "context_menu", "Menu", show=False),
        Binding(".", "context_menu", "Menu", show=False),
        Binding("right_square_bracket", "cycle_window(1)", "Next window", show=False),
        Binding("left_square_bracket", "cycle_window(-1)", "Prev window", show=False),
        Binding("tab", "cycle_window(1)", "Next window", show=False),
        Binding("shift+tab", "cycle_window(-1)", "Prev window", show=False),
        Binding("w", "open_windows", "All windows", show=False),
        Binding("S", "open_screensaver", "Screensaver", show=False),
        Binding("ctrl+j", "open_screensaver", "Screensaver", show=False),
        *[Binding(str(n), f"target('{n}')", show=False) for n in range(1, 10)],
    ]

    def __init__(self, tui: Any, refresh_seconds: float = 0.0) -> None:
        super().__init__()
        self.tui = tui
        self.refresh_seconds = refresh_seconds
        self.blocks: List[Any] = []
        self._all_blocks: List[Any] = []
        self._by_name: Dict[str, Any] = {}
        self._kind_counts: Dict[str, int] = {}
        self._tok_all: int = 0
        self._layout_width: int = 0
        self._suppress_scroll_peek: bool = False
        self._suggest_cache_key: Optional[Tuple[Any, ...]] = None
        self._suggest_ranked: List[Any] = []
        self._block_meta: Dict[str, Dict[str, Any]] = {}
        self._mount_render_pending: bool = False
        self._resize_render_pending: bool = False
        self._last_rendered_size: Optional[Tuple[int, int, Tuple[int, int], Tuple[int, int]]] = None
        self._rendered_since_reload: bool = False
        self.courses: List[List[Any]] = []
        self.wells: List[Any] = []
        self.sel: Tuple[int, int] = (0, 0)
        self.sel_node_id: Optional[str] = None
        self.grabbed: Optional[Any] = None
        self.target_key: Optional[str] = None
        self.well_offset: int = 0   # index of the first full well in the sliding 3-well viewport over self.wells
        self.kind_filter: Optional[str] = None
        self.sort_by: str = "recent"
        self.suggest_offset: int = 0
        self._mouse_block: Optional[Tuple[int, int]] = None
        self._mouse_dragging = False
        self._peek_enabled = True
        self._last_button = 1
        self._tip_ref: Optional[Tuple[str, str]] = None
        self._tip_timer: Any = None
        from context_palace.session_cache import SessionReportCache

        self._xray_cache = SessionReportCache(lambda: self.tui.lake, post=lambda fn: self.app.call_from_thread(fn))
        self._xray_keys: Dict[str, Tuple[Any, ...]] = {}

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with Vertical(id="blocks-window"):
            yield Static(id="blocks-header")
            yield CompactionBanner(id="blocks-banner")
            with Horizontal(id="blocks-body"):
                with VerticalScroll(classes="bpane", id="blocks-lake-pane"):
                    yield LakeWallWidget(id="blocks-lake")
                with Vertical(classes="bpane", id="blocks-win-pane"):
                    yield _WellsStatic(id="blocks-windows")
            yield Static(id="blocks-inspector")
            yield Static(id="blocks-footer")
        yield PeekCard(id="blocks-peek")
        yield HoverTip(id="blocks-tip")
        yield ContextMenu()

    def on_mount(self) -> None:
        self._sync_theme()
        self.query_one("#blocks-lake-pane").border_title = "UNIVERSAL CONTEXT · blocks"
        win_pane = self.query_one("#blocks-win-pane")
        win_pane.border_title = "CONTEXT WINDOWS · drop targets"
        win_pane.border_subtitle = "[m] refresh models"
        insp = self.query_one("#blocks-inspector")
        insp.border_title = "SELECTED"
        insp.border_subtitle = "⏎ open · space grab · s summary · p pin"
        # Bricks carry @click actions; keep Textual from restyling them as underlined links.
        for wid in ("#blocks-header", "#blocks-lake", "#blocks-windows", "#blocks-inspector", "#blocks-footer"):
            self.query_one(wid).auto_links = False
        self.watch(
            self.query_one("#blocks-lake-pane"),
            "scroll_y",
            lambda *_: (self._hide_tip(), None if self._suppress_scroll_peek else self._sync_peek()),
        )
        self.reload()
        self.call_after_refresh(self._request_strata)  # is_mounted is still False inside on_mount
        if not self._mount_render_pending:
            self._mount_render_pending = True
            self.call_after_refresh(self._run_scheduled_mount_render)
        if self.refresh_seconds and self.refresh_seconds > 0:
            self.set_interval(self.refresh_seconds, self._tick)

    def _render_dims(self) -> Tuple[int, int, Tuple[int, int], Tuple[int, int]]:
        try:
            return (int(self.size.width), int(self.size.height), self._lake_size(), self._win_size())
        except Exception:
            return (0, 0, (0, 0), (0, 0))

    def _run_scheduled_mount_render(self) -> None:
        self._mount_render_pending = False
        self.render_all()

    def _run_scheduled_resize_render(self) -> None:
        self._resize_render_pending = False
        if not self.is_mounted:
            return
        if self._rendered_since_reload and self._render_dims() == self._last_rendered_size:
            return
        self.render_all()

    def on_resize(self, event: Any) -> None:
        if self._mount_render_pending or self._resize_render_pending:
            return
        self._resize_render_pending = True
        self.call_after_refresh(self._run_scheduled_resize_render)

    def _tick(self) -> None:
        if self.grabbed is None and not self._mouse_dragging:
            self.reload()
            self.render_all()

    @property
    def theme_name(self) -> str:
        return getattr(self.tui, "theme_mode", "dark")

    def _sync_theme(self) -> None:
        _fast_swap_theme_rules(self, self.theme_name == "light")

    # ------------------------------------------------------------------ data
    def _recompute_block_caches(self) -> None:
        all_b = self._all_blocks
        self._by_name = {b.name: b for b in all_b}
        counts: Dict[str, int] = {}
        tok = 0
        for b in all_b:
            counts[b.kind] = counts.get(b.kind, 0) + 1
            tok += b.tokens
        self._kind_counts = counts
        self._tok_all = tok
        self._layout_width = 0

    def _apply_sort_filter(self) -> None:
        from context_palace.blocks import sort_blocks

        self._all_blocks = sort_blocks(self._all_blocks, sort_by=self.sort_by)
        self.blocks = (
            sort_blocks(self._all_blocks, sort_by=self.sort_by, kind_filter=self.kind_filter)
            if self.kind_filter
            else self._all_blocks
        )
        self._layout_width = 0

    def reload(self) -> None:
        import time as _time

        from context_palace.blocks import build_blocks, build_wells, sort_blocks

        lake = self.tui.lake
        nodes = lake.list_concepts(include_tombstoned=False) if hasattr(lake, "list_concepts") else []
        now = _time.time()
        contested: set = set()
        if hasattr(lake, "list_conflict_events"):
            for ev in lake.list_conflict_events():
                if now - float(ev.resolved_at or 0) < BLOCK_CONTESTED_SECONDS:
                    contested.add(ev.node_id)
        self._all_blocks = build_blocks(nodes, contested, now=now, sort_by=self.sort_by, lazy_summary=True)
        self.blocks = (
            sort_blocks(self._all_blocks, sort_by=self.sort_by, kind_filter=self.kind_filter)
            if self.kind_filter
            else self._all_blocks
        )
        self._recompute_block_caches()
        self._block_meta = {}
        self._rendered_since_reload = False
        self.wells = build_wells(self.tui._fetch_agent_sessions())
        keys = {w.key for w in self.wells}
        if self.target_key not in keys:
            preferred = getattr(self.tui, "selected_agent_id", None)
            match = next((w.key for w in self.wells if w.agent_id == preferred), None)
            self.target_key = match or (self.wells[0].key if self.wells else None)
        self._request_strata()

    # ------------------------------------------------------------------ strata (session X-ray)
    def _request_strata(self) -> None:
        """Ask the background cache for the top full wells' session reports (never while dragging)."""
        if not self.is_mounted or self.grabbed is not None or self._mouse_dragging:
            return
        for wl in self.visible_wells():
            if wl.used > 0:
                self._xray_cache.request(wl.agent_id, lambda rep, a=wl.agent_id: self._on_report(a, rep))

    def _on_report(self, agent_id: str, report: Dict[str, Any]) -> None:
        from context_palace.session_xray import stale_key

        key = stale_key(report)
        if not self.is_mounted or self._xray_keys.get(agent_id) == key:
            return
        self._xray_keys[agent_id] = key
        self._render_wells(get_theme(self.theme_name))

    def _strata_for(self, wells: Sequence[Any]) -> Tuple[Dict[str, List[Any]], set]:
        from context_palace.blocks import StratumSeg

        strata: Dict[str, List[Any]] = {}
        loading: set = set()
        for wl in wells:
            layers = self._xray_cache.layers(wl.agent_id)
            if layers is None:
                if wl.used > 0:
                    loading.add(wl.agent_id)
                continue
            segs = [StratumSeg(l.key, l.label, l.tokens) for l in layers if l.present and l.tokens > 0]
            if segs:
                strata[wl.agent_id] = segs
        return strata, loading

    def action_open_xray(self, agent_id: Optional[str] = None) -> None:
        if agent_id is not None and self._last_button != 1:  # right-button Click still fires @click
            return
        self._open_xray(agent_id)

    def action_click_stratum(self, agent_id: str, key: str) -> None:
        if self._last_button != 1 or self._mouse_dragging:
            return
        if time_monotonic() < getattr(self, "_ignore_clicks_until", 0.0):
            return
        if self.grabbed is not None:
            return
        self._open_xray(agent_id, key)

    def _open_xray(self, agent_id: Optional[str] = None, layer: str = "capsule") -> None:
        from context_palace.session_xray_screen import SessionXRayScreen

        wl = next((w for w in self.wells if w.agent_id == agent_id), None) if agent_id else self.target_well()
        if wl is None:
            self.tui.status_message = "Pick a target window first (1-9 / arrows)"
            self.render_all()
            return
        self.target_key = wl.key
        self._hide_peek()

        def _done(result: Optional[str]) -> None:
            if isinstance(result, str) and result.startswith("chat:"):
                tid = int(result.split(":", 1)[1] or 0)
                self.app.push_screen(SessionChatScreen(self.tui, wl.agent_id, focus_turn_id=tid))
                self.reload()
                self.render_all()
                return
            if isinstance(result, str) and result.startswith("block:"):
                ref = result.split(":", 1)[1].strip()
                node = (
                    self.tui.lake.get_concept(ref, include_tombstoned=True)
                    if hasattr(self.tui.lake, "get_concept")
                    else None
                )
                nid = node.node_id if node is not None else ref
                self.reload()
                self._relayout()
                self.render_all()
                self._open_block_detail(nid, wl)
                return
            self.reload()
            self.render_all()

        self.app.push_screen(
            SessionXRayScreen(
                self.tui, wl.agent_id, cache=self._xray_cache, initial_layer=layer, theme_mode=self.theme_name
            ),
            _done,
        )

    def _get_block_meta(self, node_id: str) -> Dict[str, Any]:
        if not node_id:
            return {}
        cached = self._block_meta.get(node_id)
        if cached is not None:
            return cached
        from contextlib import nullcontext

        entry: Dict[str, Any] = {}
        lake = getattr(self.tui, "lake", None)
        conn = getattr(lake, "_conn", None) if lake is not None else None
        if conn is not None:
            lock = getattr(lake, "_lock", None)
            try:
                with (lock if lock is not None else nullcontext()):
                    row = conn.execute(
                        """
                        SELECT COUNT(*) AS rev_cnt,
                               COUNT(DISTINCT source_agent_id) AS agent_cnt,
                               COUNT(DISTINCT turn_id) AS turn_cnt,
                               MAX(valid_from) AS latest_ts
                        FROM belief_revisions
                        WHERE node_id = ?
                        """,
                        (node_id,),
                    ).fetchone()
                    if row is not None and int(row["rev_cnt"] or 0) > 0:
                        prov_row = conn.execute(
                            """
                            SELECT provenance_type
                            FROM belief_revisions
                            WHERE node_id = ? AND valid_to IS NULL
                            ORDER BY valid_from DESC, rowid DESC
                            LIMIT 1
                            """,
                            (node_id,),
                        ).fetchone()
                        entry = {
                            "rev_count": int(row["rev_cnt"] or 1),
                            "agent_count": int(row["agent_cnt"] or 1),
                            "turn_count": int(row["turn_cnt"] or 1),
                            "valid_from": float(row["latest_ts"] or 0.0),
                            "provenance": prov_row["provenance_type"] if prov_row is not None else "agent_turn",
                        }
            except Exception:
                entry = {}
        self._block_meta[node_id] = entry
        return entry

    def _collect_block_meta(self, lake: Any) -> Dict[str, Dict[str, Any]]:
        meta: Dict[str, Dict[str, Any]] = {}
        conn = getattr(lake, "_conn", None)
        if conn is not None:
            try:
                rows = conn.execute(
                    """
                    SELECT node_id,
                           COUNT(*) AS rev_cnt,
                           COUNT(DISTINCT source_agent_id) AS agent_cnt,
                           COUNT(DISTINCT turn_id) AS turn_cnt,
                           MAX(valid_from) AS latest_ts
                    FROM belief_revisions
                    GROUP BY node_id
                    """
                ).fetchall()
                prov_rows = conn.execute(
                    """
                    SELECT node_id, provenance_type
                    FROM belief_revisions
                    WHERE valid_to IS NULL
                    ORDER BY valid_from ASC, rowid ASC
                    """
                ).fetchall()
                active_prov = {r["node_id"]: r["provenance_type"] for r in prov_rows}
                for r in rows:
                    nid = r["node_id"]
                    meta[nid] = {
                        "rev_count": int(r["rev_cnt"] or 1),
                        "agent_count": int(r["agent_cnt"] or 1),
                        "turn_count": int(r["turn_cnt"] or 1),
                        "valid_from": float(r["latest_ts"] or 0.0),
                        "provenance": active_prov.get(nid, "agent_turn"),
                    }
            except Exception:
                pass
        return meta

    def _pane_width(self, selector: str) -> int:
        try:
            return self.query_one(selector).content_size.width
        except Exception:
            return 0

    def _lake_size(self) -> Tuple[int, int]:
        pane = self.query_one("#blocks-lake-pane")
        w, h = pane.content_size.width, pane.content_size.height
        return max(30, w - 1), max(6, h)

    def _win_size(self) -> Tuple[int, int]:
        pane = self.query_one("#blocks-win-pane")
        return max(20, pane.content_size.width), max(12, pane.content_size.height)

    def _relayout(self, force: bool = False) -> None:
        from context_palace.blocks import layout_wall

        lw, _ = self._lake_size()
        wall_w = lw - 10
        if force or wall_w != self._layout_width or not self.courses:
            self.courses = layout_wall(self.blocks, wall_w)
            self._layout_width = wall_w
        if self.sel_node_id:
            if self.courses:
                ci, bi = self.sel
                if (
                    0 <= ci < len(self.courses)
                    and 0 <= bi < len(self.courses[ci])
                    and self.courses[ci][bi].block.node_id == self.sel_node_id
                ):
                    return
            for ci, course in enumerate(self.courses):
                for bi, p in enumerate(course):
                    if p.block.node_id == self.sel_node_id:
                        self.sel = (ci, bi)
                        return
        if self.courses:
            ci = max(0, min(self.sel[0], len(self.courses) - 1))
            bi = max(0, min(self.sel[1], len(self.courses[ci]) - 1))
            self.sel = (ci, bi)
            self.sel_node_id = self.courses[ci][bi].block.node_id

    def selected_block(self) -> Optional[Any]:
        if not self.courses:
            return None
        ci, bi = self.sel
        if 0 <= ci < len(self.courses) and 0 <= bi < len(self.courses[ci]):
            return self.courses[ci][bi].block
        return None

    def target_well(self) -> Optional[Any]:
        return next((w for w in self.wells if w.key == self.target_key), None)

    # ------------------------------------------------------------------ window viewport / cycling
    def _n_full(self) -> int:
        from context_palace.blocks import full_well_count

        try:
            return full_well_count(self._win_size()[0])
        except Exception:
            return 3

    def _target_index(self) -> Optional[int]:
        return next((i for i, w in enumerate(self.wells) if w.key == self.target_key), None)

    def _ensure_target_visible(self) -> None:
        """Slide the full-well viewport so the targeted window is a full well (not during a mouse drag)."""
        from context_palace.blocks import well_viewport

        idx = None if self._mouse_dragging else self._target_index()
        before = self.well_offset
        self.well_offset = well_viewport(len(self.wells), self._n_full(), self.well_offset, idx)
        if self.well_offset != before:
            self.call_after_refresh(self._request_strata)  # newly visible wells need their strata

    def visible_wells(self) -> List[Any]:
        """The wells currently drawn full-size (the viewport over `self.wells`)."""
        from context_palace.blocks import well_viewport

        n = self._n_full()
        off = well_viewport(len(self.wells), n, self.well_offset, None)
        return self.wells[off:off + n]

    def pager_text(self) -> str:
        total = len(self.wells)
        if not total:
            return "[m] refresh models"
        from context_palace.blocks import well_viewport

        n = self._n_full()
        off = well_viewport(total, n, self.well_offset, None)
        lo, hi = off + 1, min(total, off + n)
        return f"windows {lo}\u2013{hi} of {total} \u00b7 [ ] cycle \u00b7 w all"

    def set_target(self, agent_id: str) -> bool:
        """Target a window (viewport follows). Returns False if it no longer exists."""
        wl = next((w for w in self.wells if w.agent_id == agent_id), None)
        if wl is None:
            return False
        self.target_key = wl.key
        self.tui.selected_agent_id = wl.agent_id
        if self.is_mounted:
            th = get_theme(self.theme_name)
            self._ensure_target_visible()
            self._render_wells(th)
            if self.grabbed is not None:
                self._render_header(th)
                self._render_inspector(th)
        self._request_strata()
        return True

    def action_cycle_window(self, step: int) -> None:
        """`]` / `[` / tab / shift+tab: target the next / previous context window, wrapping."""
        if not self.wells or self.query_one(ContextMenu).is_open:
            return
        i = self._target_index()
        i = 0 if i is None else (i + int(step)) % len(self.wells)
        self.set_target(self.wells[i].agent_id)

    def action_open_windows(self) -> None:
        from context_palace.windows_overview_screen import WindowsOverviewScreen

        if self.query_one(ContextMenu).is_open:
            return
        if self.grabbed is not None:
            self.tui.status_message = "Drop or cancel the grab first ([ ] still cycles the target window)"
            self.render_all()
            return
        self._hide_peek()
        self._hide_tip()
        self.app.push_screen(WindowsOverviewScreen(self.tui, self), lambda _: self.render_all())

    def action_open_screensaver(self) -> None:
        if self.query_one(ContextMenu).is_open:
            return
        self._hide_peek()
        self._hide_tip()
        self.app.action_open_screensaver()

    # ------------------------------------------------------------------ render
    def _render_lake(self, th: Any, relayout: bool = True) -> None:
        from context_palace.blocks import BLOCK_SORT_LABELS, fmt_tokens

        if relayout:
            self._relayout()
        lw, lh = self._lake_size()
        self.query_one("#blocks-lake", LakeWallWidget).set_state(
            self.courses,
            lw,
            lh,
            self.theme_name,
            th.bg,
            th.ink,
            th.ink_45,
            th.ink_16,
            selected=None if self.grabbed else self.sel,
            lifted_node_id=self.grabbed.node_id if self.grabbed else None,
        )
        all_blocks = getattr(self, "_all_blocks", self.blocks)
        n_all = len(all_blocks)
        tok_all = self._tok_all if self._tok_all or not all_blocks else sum(b.tokens for b in all_blocks)
        sort_desc = (
            "newest on top"
            if self.sort_by == "recent"
            else f"sorted by {BLOCK_SORT_LABELS.get(self.sort_by, self.sort_by)}"
        )
        self.query_one("#blocks-lake-pane").border_subtitle = (
            f"{len(self.blocks)}/{n_all} blocks · {fmt_tokens(tok_all)} tok · {sort_desc} · ↓ consensus bedrock"
        )

    def _render_wells(self, th: Any, layout: Optional[bool] = None) -> None:
        from context_palace.blocks import (
            render_next_strip,
            render_next_strip_segment_lines,
            render_wells,
            render_wells_segment_lines,
            suggest_blocks_for_well,
        )

        ww, wh = self._win_size()
        all_blocks = getattr(self, "_all_blocks", self.blocks)
        by_name = self._by_name if len(self._by_name) == len(all_blocks) else {b.name: b for b in all_blocks}
        strata, strata_loading = self._strata_for(self.visible_wells())
        win_widget = self.query_one("#blocks-windows", _WellsStatic)
        if wh >= 22 and all_blocks:
            wells_h = max(12, wh - 3)
            seg_lines = render_wells_segment_lines(
                self.wells, by_name, ww, wells_h,
                self.theme_name, th.bg, th.ink, th.ink_45, th.ink_16,
                target_key=self.target_key, ghost=self.grabbed,
                strata=strata, strata_loading=strata_loading, offset=self.well_offset,
            )
            tw = self.target_well()
            skey = (id(all_blocks), len(all_blocks), tw.agent_id if tw else None, len(tw.injected) if tw else 0)
            if skey != self._suggest_cache_key:
                self._suggest_ranked = suggest_blocks_for_well(all_blocks, tw, cycle_offset=0, limit=len(all_blocks) or 1)
                self._suggest_cache_key = skey
            if self._suggest_ranked:
                off = self.suggest_offset % len(self._suggest_ranked)
                suggested = (self._suggest_ranked[off:] + self._suggest_ranked[:off])[:3]
            else:
                suggested = []
            seg_lines.extend(
                render_next_strip_segment_lines(
                    suggested, tw, ww, self.theme_name, th.bg, th.ink, th.ink_45, th.ink_16,
                )
            )
            strips = [Strip(line, ww) for line in seg_lines]

            def _make_text(
                wells=self.wells,
                by_name=by_name,
                ww=ww,
                wells_h=wells_h,
                mode=self.theme_name,
                bg=th.bg,
                ink=th.ink,
                ink45=th.ink_45,
                ink16=th.ink_16,
                target_key=self.target_key,
                ghost=self.grabbed,
                strata=strata,
                strata_loading=strata_loading,
                offset=self.well_offset,
                suggested=suggested,
                tw=tw,
            ) -> Text:
                wells_txt = render_wells(
                    wells, by_name, ww, wells_h, mode, bg, ink, ink45, ink16,
                    target_key=target_key, ghost=ghost,
                    strata=strata, strata_loading=strata_loading, offset=offset,
                )
                next_txt = render_next_strip(suggested, tw, ww, mode, bg, ink, ink45, ink16)
                return Text.assemble(wells_txt, "\n", next_txt)

            win_widget.set_strips(strips, ww, _make_text, layout=layout)
        else:
            seg_lines = render_wells_segment_lines(
                self.wells, by_name, ww, wh,
                self.theme_name, th.bg, th.ink, th.ink_45, th.ink_16,
                target_key=self.target_key, ghost=self.grabbed,
                strata=strata, strata_loading=strata_loading, offset=self.well_offset,
            )
            strips = [Strip(line, ww) for line in seg_lines]

            def _make_text_only(
                wells=self.wells,
                by_name=by_name,
                ww=ww,
                wh=wh,
                mode=self.theme_name,
                bg=th.bg,
                ink=th.ink,
                ink45=th.ink_45,
                ink16=th.ink_16,
                target_key=self.target_key,
                ghost=self.grabbed,
                strata=strata,
                strata_loading=strata_loading,
                offset=self.well_offset,
            ) -> Text:
                return render_wells(
                    wells, by_name, ww, wh, mode, bg, ink, ink45, ink16,
                    target_key=target_key, ghost=ghost,
                    strata=strata, strata_loading=strata_loading, offset=offset,
                )

            win_widget.set_strips(strips, ww, _make_text_only, layout=layout)
        self.query_one("#blocks-win-pane").border_subtitle = self.pager_text()

    def _render_header(self, th: Any, layout: Optional[bool] = None) -> None:
        w = self.query_one("#blocks-header", Static)
        need_layout = (w.size.height == 0) if layout is None else layout
        w.update(_CachedRichVisual(w, self._header(th)), layout=need_layout)

    def _render_inspector(self, th: Any, layout: Optional[bool] = None) -> None:
        insp = self.query_one("#blocks-inspector", Static)
        if self.grabbed is not None:
            insp.border_title = "DROP PREVIEW"
            insp.border_subtitle = "esc cancel · ⏎ drop full · s drop summary"
        else:
            insp.border_title = "SELECTED"
            insp.border_subtitle = "⏎ open · space grab · s summary · p pin"
        need_layout = (insp.size.height == 0) if layout is None else layout
        insp.update(_CachedRichVisual(insp, self._inspector(th)), layout=need_layout)

    def _render_footer(self, th: Any, layout: Optional[bool] = None) -> None:
        w = self.query_one("#blocks-footer", Static)
        need_layout = (w.size.height == 0) if layout is None else layout
        w.update(self._footer(th), layout=need_layout)

    def render_all(self) -> None:
        if not self.is_mounted:
            return
        self._rendered_since_reload = True
        self._last_rendered_size = self._render_dims()
        self._sync_theme()
        th = get_theme(self.theme_name)
        self._render_lake(th, relayout=True)
        self._ensure_target_visible()
        self._render_wells(th)
        self._render_header(th)
        self._render_inspector(th)
        self._render_footer(th)
        self._sync_peek()

    # ------------------------------------------------------------------ peek card
    def _hide_peek(self) -> None:
        try:
            self.query_one(PeekCard).hide()
        except NoMatches:
            pass

    def _sync_peek(self) -> None:
        """Show/anchor the floating peek card for the selected brick (or hide it)."""
        if not self.is_mounted:
            return
        if self.grabbed is not None or self._mouse_dragging or not self._peek_enabled:
            self._hide_peek()
            return
        self.call_after_refresh(self._place_peek)

    def _place_peek(self) -> None:
        from context_palace.blocks import brick_rect, ensure_summary_tokens
        from context_palace.inspector import inspector_from_block

        b = self.selected_block()
        if b is None or self.grabbed is not None or self._mouse_dragging or not self._peek_enabled:
            self._hide_peek()
            return
        ensure_summary_tokens(b)
        ci, bi = self.sel
        pane = self.query_one("#blocks-lake-pane")
        area = pane.content_region
        # Derived from the pane's live scroll offset (the Static's cached region lags a scroll by a frame).
        anchor = brick_rect(self.courses, ci, bi, self._lake_size()[1]).translate(
            (area.x - int(pane.scroll_x), area.y - int(pane.scroll_y))
        )
        if not (area.x <= anchor.x and anchor.right <= area.right and area.y <= anchor.y and anchor.bottom <= area.bottom):
            self._hide_peek()
            return
        self.query_one(PeekCard).show_for(
            inspector_from_block(b, self._get_block_meta(b.node_id)), anchor, self.theme_name,
            (self.app.size.width, self.app.size.height),
            origin=(self.styles.padding.left, self.styles.padding.top),
            bounds=pane.region,
        )

    def _header(self, th: Any) -> Any:
        import time as _time
        from context_palace.blocks import GLYPH, KIND_COLORS, KINDS

        top = Table.grid(expand=True)
        top.add_column(justify="left", ratio=1, no_wrap=True, overflow="ellipsis")
        top.add_column(justify="right", no_wrap=True)
        avail = self._pane_width("#blocks-header")
        clock = _time.strftime("%H:%M")

        left = Text(no_wrap=True, overflow="ellipsis")
        left.append(f"{clock} ", style=th.s_45)
        left.append("Context Palace", style=_modal_click(th.s_strong, "close"))
        left.append(" / Blocks", style=th.s_45)
        if self.grabbed is not None:
            hb = KIND_COLORS[self.theme_name][self.grabbed.kind][0]
            wl = self.target_well()
            left.append("  ")
            left.append(" GRAB ", style=Style(color=th.bg, bgcolor=hb, bold=True))
            left.append(f" {self.grabbed.name} → ", style=th.s_strong)
            if wl:
                wlbl = f"[{wl.key}] {wl.label or wl.agent_id}"
                left.append(wlbl, style=th.s_strong)
            else:
                left.append("(no window)", style=th.s_strong)

        tabs = Text(no_wrap=True)
        tabs.append(" Palace ", style=_modal_click(th.s_45, "close"))
        tabs.append(" ")
        tabs.append(" Blocks ", style=Style(color=th.bg, bgcolor=th.ink, bold=True))
        tabs.append(" ")
        tabs.append(" Graph ", style=_modal_click(th.s_45, "open_graph"))
        tabs.append(" ")
        tabs.append(" List All ", style=_modal_click(th.s_45, "open_list_all"))
        if not avail or avail >= 118:
            mode_lbl = "TIME-TRAVEL" if getattr(self.tui, "as_of", None) is not None else "LIVE"
            tabs.append(f"  {mode_lbl} · context-palace tui", style=_modal_click(th.s_ink, "time_travel"))
        elif avail >= 96:
            mode_lbl = "TIME-TRAVEL" if getattr(self.tui, "as_of", None) is not None else "LIVE"
            tabs.append(f"  {mode_lbl}", style=_modal_click(th.s_ink, "time_travel"))
        top.add_row(left, tabs)

        legend = Text()
        all_blocks = getattr(self, "_all_blocks", self.blocks)
        kcounts = self._kind_counts if self._kind_counts or not all_blocks else None
        for k in KINDS:
            gc = KIND_COLORS[self.theme_name][k][4]
            on = self.kind_filter in (None, k)
            n = kcounts.get(k, 0) if kcounts is not None else sum(1 for b in all_blocks if b.kind == k)
            cm = _modal_click(th.s_strong if on else th.s_28, "click_filter", k)
            legend.append(GLYPH[k] + " ", style=Style(color=gc if on else th.ink_28, bold=True) + Style(meta=cm.meta))
            legend.append(
                f"{k} {n}",
                style=((th.s_strong if self.kind_filter == k else th.s_ink) if on else th.s_28),
            )
            legend.append("   ")
        from context_palace.blocks import BLOCK_SORT_LABELS

        if self.kind_filter:
            legend.append(f"· filter: {self.kind_filter} [f]   ", style=_modal_click(th.s_strong, "filter"))
        sort_lbl = BLOCK_SORT_LABELS.get(self.sort_by, self.sort_by)
        sort_chip = f"[o sort: {sort_lbl}]"
        if not avail or legend.cell_len + len(sort_chip) + 3 <= avail:
            chip_st = th.s_pill_on if self.sort_by != "recent" else th.s_ink
            legend.append(sort_chip, style=_modal_click(chip_st, "cycle_sort"))
            legend.append("   ")
        hint = "width = tokens · 1 col ≈ 100 tok"
        if not avail or legend.cell_len + len(hint) <= avail:
            legend.append(hint, style=th.s_45)
        legend.no_wrap, legend.overflow = True, "ellipsis"  # never wrap: the header is exactly 2 rows
        return Group(top, legend)

    def _inspector(self, th: Any) -> Any:
        import time as _time
        from context_palace.block_detail import fmt_dt
        from context_palace.blocks import GLYPH, KIND_COLORS, drop_preview, ensure_summary_tokens, fmt_age, fmt_tokens

        b = self.grabbed or self.selected_block()
        if b is None:
            return Text("Nothing selected — the lake is empty or filtered out ([f] to change filter).", style=th.s_45)
        ensure_summary_tokens(b)
        gc = KIND_COLORS[self.theme_name][b.kind][4]
        shape, cat_label = get_category_shape(b.category)
        meta = self._get_block_meta(b.node_id)
        l1 = Text()
        l1.append(f"{GLYPH[b.kind]} {b.kind.upper()}", style=Style(color=gc, bold=True))
        l1.append(f"  {b.name}", style=th.s_strong)
        l1.append(f"   {shape} {cat_label.lower()}", style=th.s_45)
        if b.pinned:
            l1.append("   ● pinned", style=th.s_strong)
        l1.no_wrap, l1.overflow = True, "ellipsis"

        prov = meta.get("provenance", "lake")
        n_agents = meta.get("agent_count", 1)
        n_turns = meta.get("turn_count", 1)
        rev_n = meta.get("rev_count", 1)
        ts_val = meta.get("valid_from") or b.updated_at
        dt_str = fmt_dt(ts_val) if ts_val else fmt_age(_time.time() - b.updated_at)
        l2 = Text(
            f"conf {b.confidence:.2f}   provenance {prov}   "
            f"footprint {fmt_tokens(b.tokens)} full / {fmt_tokens(b.summary_tokens or b.tokens)} summary   "
            f"{n_agents} {'traj' if n_agents == 1 else 'trajectories'} · {n_turns} turns   "
            f"valid_from {dt_str}   rev #{rev_n}",
            style=th.s_45, overflow="ellipsis", no_wrap=True,
        )
        wl = self.target_well()
        if self.grabbed is not None and wl is not None:
            line, fits = drop_preview(b, wl)
            sline, _sfits = drop_preview(b, wl, "summary")
            warn_st = Style(color=KIND_COLORS[self.theme_name]["conflict"][4], bold=True)
            l3 = Group(
                Text("[⏎] " + line, style=th.s_strong if fits else warn_st, overflow="ellipsis", no_wrap=True),
                Text("[s] " + sline, style=th.s_ink, overflow="ellipsis", no_wrap=True),
            )
        else:
            if b.category == "secret":
                from context_palace.secrets import format_secret_block_line
                body = format_secret_block_line(b.name, b.value)
            else:
                body = (b.value or b.summary or "").replace("\n", " ")
            l3 = Text(f"“{body[:400]}”" if body else "(no value)", style=th.s_ink, overflow="ellipsis", no_wrap=True)
        return Group(l1, l2, l3)

    def _footer(self, th: Any) -> Text:
        keys = (
            [("1-9", "Target"), ("←→ [ ]", "Cycle"), ("⏎", "Drop"), ("s", "Drop summary"), ("esc", "Cancel")]
            if self.grabbed is not None
            else [
                ("space", "Grab"), ("⏎", "Open"), ("s", "Summary"), ("i", "Inject"), ("1-9", "Target"),
                ("[ ]", "Cycle"), ("w", "Windows"),
                ("p", "Pin"), ("v", "X-Ray"), ("z", "Compact"), ("Z", "Undo"), ("n", "Next"), ("f", "Filter"),
                ("o", "Sort"), ("t", "Time"), ("m", "Models"), ("k", "Theme"), ("b", "Palace"),
            ]
        )
        avail = self._pane_width("#blocks-footer")
        msg = getattr(self.tui, "status_message", "")
        if msg:
            msg_caps = (msg[:90], msg[:48])
            attempts = [("  ", True, 0, msg_caps[0])]
            for cap in msg_caps:
                attempts.extend((" ", True, d, cap) for d in range(len(keys) + 1))
            attempts.append(("  ", False, 0, ""))
            attempts.extend((" ", False, d, "") for d in range(len(keys) + 1))
        else:
            attempts = [("  ", False, 0, "")] + [(" ", False, d, "") for d in range(len(keys) + 1)]
        for gap, with_msg, drop, shown_msg in attempts:
            t = Text(no_wrap=True, overflow="ellipsis")
            for k, d in keys[: len(keys) - drop]:
                t.append("[", style=th.s_45)
                t.append(k, style=th.s_strong)
                t.append("] ", style=th.s_45)
                t.append(d + gap, style=th.s_ink)
            if with_msg and shown_msg:
                t.append("│ " + shown_msg, style=th.s_45)
            if not avail or t.cell_len <= avail:
                break
        return t

    # ------------------------------------------------------------------ actions
    def action_move(self, direction: str) -> None:
        from context_palace.blocks import neighbor

        th = get_theme(self.theme_name)
        if self.grabbed is not None:
            if direction in ("left", "right") and self.wells:
                keys = [w.key for w in self.wells]
                i = keys.index(self.target_key) if self.target_key in keys else 0
                i = (i + (1 if direction == "right" else -1)) % len(keys)
                self.target_key = keys[i]
                self._ensure_target_visible()
                self._render_wells(th)
                self._render_header(th)
                self._render_inspector(th)
            return
        new_sel = neighbor(self.courses, self.sel, direction)
        self._peek_enabled = True
        if new_sel != self.sel:
            self.sel = new_sel
            b = self.selected_block()
            self.sel_node_id = b.node_id if b else None
            self.query_one("#blocks-lake", LakeWallWidget).set_selection(self.sel, None)
            self._render_inspector(th)
            self._scroll_to_selection()
        if self.is_mounted:
            self._place_peek()

    def _scroll_to_selection(self) -> None:
        try:
            pane = self.query_one("#blocks-lake-pane", VerticalScroll)
            _, lh = self._lake_size()
            rows = 3 * len(self.courses)
            top = max(0, lh - rows)
            y = top + self.sel[0] * 3
            target_y = max(0, y - lh // 2)
            if int(pane.scroll_y) != target_y:
                self._suppress_scroll_peek = True
                try:
                    pane.scroll_to(y=target_y, animate=False)
                finally:
                    self._suppress_scroll_peek = False
        except Exception:
            pass

    def action_grab(self) -> None:
        if self.grabbed is not None:
            self.grabbed = None
        else:
            self.grabbed = self.selected_block()
            if self.grabbed is not None and not self.wells:
                self.tui.status_message = "No live agent windows to drop into — [m] Models refreshes them"
        if not self.is_mounted:
            return
        th = get_theme(self.theme_name)
        self.query_one("#blocks-lake", LakeWallWidget).set_selection(
            None if self.grabbed else self.sel,
            self.grabbed.node_id if self.grabbed else None,
        )
        self._ensure_target_visible()
        self._render_wells(th)
        self._render_header(th)
        self._render_inspector(th)
        self._render_footer(th)
        self._sync_peek()

    def action_target(self, key: str) -> None:
        if any(w.key == key for w in self.wells):
            self.target_key = key
            wl = self.target_well()
            if wl is not None:
                self.tui.selected_agent_id = wl.agent_id
        if not self.is_mounted:
            return
        th = get_theme(self.theme_name)
        self._ensure_target_visible()
        self._render_wells(th)
        if self.grabbed is not None:
            self._render_header(th)
            self._render_inspector(th)

    def action_enter(self) -> None:
        if self.grabbed is not None:
            self._drop(self.grabbed, self.target_well())
        else:
            self.action_open()

    def action_inject(self) -> None:
        b = self.grabbed or self.selected_block()
        self._drop(b, self.target_well())

    def action_drop_summary(self) -> None:
        """`s` while carrying: drop only the block's summary (short topic + plain English). No-op otherwise."""
        if self.grabbed is not None:
            self._drop(self.grabbed, self.target_well(), fidelity="summary")

    def _drop(self, block: Optional[Any], well: Optional[Any], fidelity: str = "full") -> None:
        if block is None or well is None:
            self.tui.status_message = "Pick a block and a target window first"
            self.render_all()
            return
        try:
            res = self.tui.execute_key_action(
                "dnd",
                {"op": "lake_to_window", "node_id_or_name": block.name, "agent_id": well.agent_id, "fidelity": fidelity},
            )
            sfx = " (summary)" if fidelity == "summary" else ""
            self.tui.last_output = [
                f"palace$ dnd {block.name} ──► {well.agent_id}{sfx}",
                f"  injected '{res.get('short_topic', block.name)}'{sfx} into live window {well.agent_id}",
            ]
            self.notify(f"Injected {block.name}{sfx} → {well.agent_id}", timeout=3)
            self._xray_cache.invalidate(well.agent_id)
        except Exception as exc:  # keep the screen alive on lake errors
            self.tui.status_message = f"Drop failed: {exc}"
        self.grabbed = None
        self.reload()
        self.render_all()

    def _open_block_detail(self, node_id: str, well: Optional[Any] = None) -> None:
        def _done(result: Optional[str]) -> None:
            if result == "inject":
                self._drop(self.selected_block(), self.target_well())
            elif result == "inject_summary":
                self._drop(self.selected_block(), self.target_well(), fidelity="summary")
            elif result == "grab":
                self.action_grab()
            elif isinstance(result, str) and result.startswith("grab_node:"):
                nid = result.split(":", 1)[1]
                self.sel_node_id = nid
                self.reload()
                self._relayout()
                picked = self.selected_block()
                if picked is not None:
                    self.grabbed = picked
                self.render_all()
            else:
                self.reload()
                self.render_all()

        self.app.push_screen(BlockDetailScreen(self.tui, node_id, well or self.target_well()), _done)

    def action_open(self) -> None:
        b = self.selected_block()
        if b is None:
            return
        self._hide_peek()
        self._open_block_detail(b.node_id, self.target_well())

    def action_cycle_suggested(self) -> None:
        self.suggest_offset += 1
        if self.is_mounted:
            self._render_wells(get_theme(self.theme_name))

    def action_click_suggested(self, node_id: str) -> None:
        self.sel_node_id = node_id
        self.reload()
        self._relayout()
        b = self.selected_block()
        if b is not None:
            self.grabbed = b
        self.render_all()

    def action_click_filter(self, kind: str) -> None:
        self.kind_filter = None if self.kind_filter == kind else kind
        self.sel_node_id = None
        self.sel = (0, 0)
        self._apply_sort_filter()
        if self.is_mounted:
            th = get_theme(self.theme_name)
            self._render_lake(th, relayout=True)
            self._render_header(th)
            self._render_inspector(th)
            self._render_footer(th)
            self._sync_peek()

    def action_cycle_sort(self) -> None:
        from context_palace.blocks import BLOCK_SORT_LABELS, BLOCK_SORT_MODES

        idx = BLOCK_SORT_MODES.index(self.sort_by) if self.sort_by in BLOCK_SORT_MODES else 0
        self.sort_by = BLOCK_SORT_MODES[(idx + 1) % len(BLOCK_SORT_MODES)]
        self.sel_node_id = None
        self.sel = (0, 0)
        self.tui.status_message = f"Blocks sorted by: {BLOCK_SORT_LABELS.get(self.sort_by, self.sort_by)}"
        self._apply_sort_filter()
        if self.is_mounted:
            th = get_theme(self.theme_name)
            self._render_lake(th, relayout=True)
            self._render_header(th)
            self._render_inspector(th)
            self._render_footer(th)
            self._sync_peek()

    def action_set_sort(self, mode: str) -> None:
        from context_palace.blocks import BLOCK_SORT_LABELS, BLOCK_SORT_MODES

        m = (mode or "recent").strip().lower()
        self.sort_by = m if m in BLOCK_SORT_MODES else "recent"
        self.sel_node_id = None
        self.sel = (0, 0)
        self.tui.status_message = f"Blocks sorted by: {BLOCK_SORT_LABELS.get(self.sort_by, self.sort_by)}"
        self._apply_sort_filter()
        if self.is_mounted:
            th = get_theme(self.theme_name)
            self._render_lake(th, relayout=True)
            self._render_header(th)
            self._render_inspector(th)
            self._render_footer(th)
            self._sync_peek()

    def action_models(self) -> None:
        if hasattr(self.app, "_schedule_background_sync"):
            self.tui.status_message = "Syncing live agent windows…"
            if self.is_mounted:
                self._render_footer(get_theme(self.theme_name))
            self.notify("Syncing live agent windows…", timeout=2)
            self.app._schedule_background_sync(explicit=True)
            return
        try:
            res = self.tui.execute_key_action("m", {})
            n_sess = len(res.get("sessions", []))
            self.notify(f"Refreshed {n_sess} agent context window(s)", timeout=3)
        except Exception as exc:
            self.tui.status_message = f"Models refresh: {exc}"
        self.reload()
        self.render_all()

    def action_open_graph(self) -> None:
        self.app.push_screen(
            CrudHubScreen(self.tui, theme_mode=self.theme_name),
            lambda _: (self.reload(), self.render_all()),
        )

    def action_open_list_all(self) -> None:
        try:
            self.tui.handle_command("l")
            title, report = build_inventory_report(self.tui)
        except Exception as exc:
            self.tui.status_message = f"List All: {exc}"
            self.render_all()
            return
        self.app.push_screen(InventoryScreen(title, report, theme_mode=self.theme_name))

    def action_time_travel(self) -> None:
        current = "" if getattr(self.tui, "as_of", None) is None else str(self.tui.as_of)

        def _submit(values: Optional[Dict[str, str]]) -> None:
            if values is None:
                return
            raw = values.get("as_of", "").strip()
            try:
                as_of = float(raw) if raw else None
            except ValueError:
                self.tui.status_message = f"Error: not a unix timestamp: {raw!r}"
                self.render_all()
                return
            try:
                self.tui.execute_key_action("t", {"as_of": as_of})
            except Exception as exc:
                self.tui.status_message = f"Time-travel: {exc}"
            self.reload()
            self.render_all()

        self.app.push_screen(
            PromptScreen(
                "[t] Time-travel",
                [("as_of", "Unix timestamp (blank = LIVE)", current)],
                hint="ContextLake.snapshot(as_of)",
                theme_mode=self.theme_name,
            ),
            _submit,
        )

    _banner_agent_id: Optional[str] = None

    def _show_banner(self, res: Dict[str, Any], agent_id: str) -> None:
        self._banner_agent_id = agent_id
        self.query_one("#blocks-banner", CompactionBanner).show_result(res, agent_id)

    def _hide_banner(self) -> None:
        self._banner_agent_id = None
        try:
            self.query_one("#blocks-banner", CompactionBanner).hide()
        except NoMatches:
            pass

    def on_unmount(self) -> None:
        try:
            self.query_one("#blocks-banner", CompactionBanner).stop()
        except NoMatches:
            pass

    def action_undo_or_update(self) -> None:
        banner = self.query_one("#blocks-banner", CompactionBanner)
        if banner.active and self._banner_agent_id:
            agent_id = self._banner_agent_id
            self._hide_banner()
            self._compaction("undo_compaction", agent_id=agent_id)
        else:
            self.action_update_selected()

    def action_update_selected(self) -> None:
        b = self.selected_block()
        if b is None:
            return

        def _done(res: Optional[Dict[str, Any]]) -> None:
            if res and res.get("op") in ("update", "delete", "pin_inject", "create", "nl"):
                op = res["op"]
                key_map = {"update": "u", "delete": "d", "pin_inject": "p", "create": "c", "nl": "nl"}
                pl = res.get("payload") or res
                try:
                    self.tui.execute_key_action(key_map[op], pl)
                except Exception as exc:
                    self.tui.status_message = f"Edit failed: {exc}"
            self.reload()
            self.render_all()

        self.app.push_screen(
            ConceptCrudScreen(self.tui, node_id_or_name=b.name, is_create=False, theme_mode=self.theme_name),
            _done,
        )

    def action_pin(self) -> None:
        b = self.selected_block()
        if b is None or not hasattr(self.tui.lake, "pin_concept"):
            return
        self.tui.lake.pin_concept(b.name, not b.pinned)
        self.tui.status_message = f"{'Unpinned' if b.pinned else 'Pinned'} '{b.name}'"
        self.reload()
        self.render_all()

    def action_compact(self) -> None:
        """Fuse the target window's non-pinned injected blocks into one capsule (not its live transcript)."""
        self._compaction("compact_window")

    def action_undo_compact(self) -> None:
        self._compaction("undo_compaction")

    def _compaction(self, op: str, agent_id: Optional[str] = None) -> None:
        if agent_id is None:
            well = self.target_well()
            if well is None:
                msg = "Pick a target window first (1-9 / arrows)"
                self.tui.status_message = msg
                self.app.notify(msg, severity="warning", timeout=4)
                self.render_all()
                return
            agent_id = well.agent_id
        try:
            if op == "compact_window":
                if hasattr(self.tui.lake, "get_agent_session") and self.tui.lake.get_agent_session(agent_id) is None:
                    raise KeyError(f"Agent window {agent_id!r} not found.")
                res = self.tui.execute_key_action(
                    "compact", {"agent_id": agent_id, "query": "context compaction", "dispatch": True}
                )
                self._xray_cache.invalidate(agent_id)
                clause = _compact_dispatch_clause(res)
                dispatched = bool(isinstance(res.get("dispatch"), dict) and res["dispatch"].get("dispatched"))
                if int(res.get("fused_count") or 0) >= 2:
                    self.sel_node_id = None
                    base = (
                        f"Fused {res['fused_count']} blocks -> {res['capsule']} "
                        f"(~{res['tokens_before']} -> ~{res['tokens_after']} tok)"
                    )
                    if clause is None:
                        msg = f"{base} [Z] undo"
                    elif dispatched:
                        msg = f"{clause} · {base} [Z] undo"
                        self.tui.status_message = f"{clause} · {base}"
                    else:
                        msg = f"{base}; capsule queued, {clause} [Z] undo"
                        self.tui.status_message = (
                            f"Queued compact capsule (fused {res['fused_count']} blocks); {clause}"
                        )
                    self._show_banner(res, agent_id)
                    self.app.notify(msg, timeout=6)
                else:
                    cap = res.get("capsule")
                    tok = int(cap.get("capsule_tokens", 0)) if isinstance(cap, dict) else 0
                    if clause is None:
                        msg = f"Queued compact capsule for {agent_id} ({tok:,} tok; <2 unpinned blocks to fuse)"
                    elif dispatched:
                        msg = f"Queued compact capsule · {clause} for {agent_id} ({tok:,} tok)"
                    else:
                        msg = f"Queued compact capsule for {agent_id} ({tok:,} tok); {clause}"
                    self.tui.status_message = msg
                    self.app.notify(msg, timeout=6)
                    self.reload()
                    self.render_all()
                    return
            else:
                res = self.tui.execute_key_action("dnd", {"op": op, "agent_id": agent_id})
                self._xray_cache.invalidate(agent_id)
                self._hide_banner()
                msg = f"Undid compaction in {agent_id}: ~{res['tokens_before']} -> ~{res['tokens_after']} tok"
                self.app.notify(msg, timeout=6)
        except Exception as exc:
            err_msg = f"Compaction: {exc}"
            self.tui.status_message = err_msg
            self.app.notify(err_msg, severity="warning", timeout=6)
        self.reload()
        self.render_all()

    def action_filter(self) -> None:
        from context_palace.blocks import KINDS

        order = [None, *KINDS]
        self.kind_filter = order[(order.index(self.kind_filter) + 1) % len(order)]
        self.sel_node_id = None
        self.sel = (0, 0)
        self._apply_sort_filter()
        if self.is_mounted:
            th = get_theme(self.theme_name)
            self._render_lake(th, relayout=True)
            self._render_header(th)
            self._render_inspector(th)
            self._render_footer(th)
            self._sync_peek()

    def action_toggle_theme(self) -> None:
        try:
            self.tui.execute_key_action("k", {})
        except Exception:
            self.tui.theme_mode = "light" if self.theme_name == "dark" else "dark"
        if not self.is_mounted:
            return
        th = get_theme(self.theme_name)
        self._sync_theme()
        self._render_lake(th, relayout=False)
        self._render_wells(th, layout=False)
        self._render_header(th, layout=False)
        self._render_inspector(th, layout=False)
        self._render_footer(th, layout=False)
        self._place_peek()

    def action_back(self) -> None:
        if self.grabbed is None and self.query_one(PeekCard).display:
            self._peek_enabled = False
            self._hide_peek()
            return
        if self.grabbed is not None:
            self.grabbed = None
            if self.is_mounted:
                th = get_theme(self.theme_name)
                self.query_one("#blocks-lake", LakeWallWidget).set_selection(self.sel, None)
                self._render_wells(th)
                self._render_header(th)
                self._render_inspector(th)
                self._render_footer(th)
                self._sync_peek()
            return
        self.action_close()

    def action_close(self) -> None:
        self.app.pop_screen()

    # ------------------------------------------------------------------ mouse
    def action_click_block(self, ci: int, bi: int) -> None:
        import time as _time

        # A drag released back over the lake can be followed by a Click on the same Static; ignore it.
        if self._last_button != 1:
            return
        if self._mouse_dragging or _time.monotonic() < getattr(self, "_ignore_clicks_until", 0.0):
            return
        if self.grabbed is not None:
            return
        if (ci, bi) == self.sel:
            self.action_open()
            return
        self.sel = (ci, bi)
        self._peek_enabled = True
        b = self.selected_block()
        self.sel_node_id = b.node_id if b else None
        self.render_all()

    def jump_to_block(self, node_id: str) -> None:
        """Select a block by id (clearing a hiding kind filter), scroll it into view and show its peek card."""
        from context_palace.blocks import brick_rect

        if not any(p.block.node_id == node_id for c in self.courses for p in c):
            if self.kind_filter is None:
                return
            self.kind_filter = None
            self.reload()
        self.sel_node_id = node_id
        self._relayout()
        self._peek_enabled = True
        self.render_all()
        pos = next(
            ((ci, bi) for ci, c in enumerate(self.courses) for bi, p in enumerate(c) if p.block.node_id == node_id),
            None,
        )
        if pos is not None:
            self.query_one("#blocks-lake-pane").scroll_to_region(
                brick_rect(self.courses, pos[0], pos[1], self._lake_size()[1]), animate=False
            )
            self._sync_peek()

    def jump_to_window(self, agent_id: str) -> None:
        """Target a context window (same effect as clicking its well)."""
        saved, self._last_button = self._last_button, 1
        try:
            self.action_click_well(agent_id)
        finally:
            self._last_button = saved

    def action_click_well(self, agent_id: str) -> None:
        if self._last_button != 1:
            return
        wl = next((w for w in self.wells if w.agent_id == agent_id), None)
        if wl is None:
            return
        self.target_key = wl.key
        self.tui.selected_agent_id = agent_id
        if self.grabbed is not None:
            self._drop(self.grabbed, wl)
        else:
            self.render_all()

    def on_mouse_down(self, event: Any) -> None:
        self._hide_tip()
        self._last_button = int(getattr(event, "button", 1) or 1)
        meta = getattr(event.style, "meta", {}) or {}
        if self.query_one(ContextMenu).is_open:
            # Mouse-down outside the menu (clicks inside are stopped by the menu): dismiss it and swallow the click.
            self._close_context_menu()
            self._mouse_block = None
            if self._last_button != 3:
                self._last_button = 0
                self.set_focus(None)
                return
        if self._last_button == 3:
            event.stop()
            self._mouse_block = None
            self._mouse_dragging = False
            self._open_context_menu(meta, event.screen_x + 1, event.screen_y + 1)  # +1: keep the cursor off item 0
            return
        if self._last_button != 1:
            return
        ref = meta.get("block")
        self._mouse_block = tuple(int(x) for x in ref.split(":")) if isinstance(ref, str) else None
        self._mouse_dragging = False

    # ------------------------------------------------------------------ context menu
    def _close_context_menu(self) -> None:
        self.query_one(ContextMenu).close()

    def _open_context_menu(self, meta: Dict[str, Any], x: int, y: int) -> None:
        self._close_context_menu()
        if self.grabbed is not None:
            return
        ref = meta.get("block")
        agent = meta.get("well")
        if isinstance(ref, str):
            ci, bi = (int(v) for v in ref.split(":"))
            self.sel = (ci, bi)
            b = self.selected_block()
            if b is None:
                return
            self.sel_node_id = b.node_id
            self.render_all()
            wl = self.target_well()
            has_win = wl is not None
            evictable = has_win and b.name in (wl.injected or [])
            items = [
                ("open", "Open", True),
                ("grab", "Grab", True),
                ("summary", "Summary", has_win),
                ("pin", "Unpin" if b.pinned else "Pin", hasattr(self.tui.lake, "pin_concept")),
                ("inject", "Inject", has_win),
                ("evict", "Evict", bool(evictable)),
            ]
            payload: Dict[str, Any] = {"kind": "brick"}
        elif isinstance(agent, str):
            wl = next((w for w in self.wells if w.agent_id == agent), None)
            if wl is None:
                return
            self.target_key = wl.key
            self.tui.selected_agent_id = agent
            self.render_all()
            items = [
                ("xray", "Read X-Ray", True),
                ("compact", "Compact", True),
                ("undo", "Undo", True),
                ("transplant", "Transplant", len(self.wells) > 1),
            ]
            payload = {"kind": "well", "agent_id": agent}
        else:
            return
        self.query_one(ContextMenu).open_at(items, payload, x, y)

    def action_context_menu(self) -> None:
        """Keyboard equivalent of right-click: open the brick menu at the selected brick."""
        if self.grabbed is not None or self.selected_block() is None:
            return
        ci, bi = self.sel
        lake = self.query_one("#blocks-lake")
        w, h = lake.size
        for yy in range(h):
            for xx in range(w):
                m = getattr(lake.get_style_at(xx, yy), "meta", None) or {}
                if m.get("block") == f"{ci}:{bi}":
                    r = lake.region
                    self._open_context_menu(m, r.x + xx + 1, r.y + yy + 1)
                    return

    def on_context_menu_chosen(self, message: ContextMenu.Chosen) -> None:
        message.stop()
        aid, payload = message.action_id, message.payload or {}
        self._close_context_menu()
        try:
            self._dispatch_menu(aid, payload)
        finally:
            self.set_focus(None)

    def _dispatch_menu(self, aid: str, payload: Dict[str, Any]) -> None:
        wl = self.target_well()
        if aid == "open":
            self.action_open()
        elif aid == "grab":
            self.action_grab()
        elif aid == "summary":
            self._drop(self.selected_block(), wl, fidelity="summary")
        elif aid == "pin":
            self.action_pin()
        elif aid == "inject":
            self._drop(self.selected_block(), wl)
        elif aid == "evict":
            b = self.selected_block()
            if b is None or wl is None:
                return
            try:
                self.tui.execute_key_action(
                    "dnd", {"op": "remove_from_window", "node_id_or_name": b.name, "agent_id": wl.agent_id}
                )
                self._xray_cache.invalidate(wl.agent_id)
            except Exception as exc:
                self.tui.status_message = f"Evict failed: {exc}"
            self.reload()
            self.render_all()
        elif aid == "xray":
            self._open_xray(wl.agent_id if wl is not None else None)
        elif aid == "compact":
            self.action_compact()
        elif aid == "undo":
            self.action_undo_compact()
        elif aid == "transplant":
            keys = [w.key for w in self.wells]
            if wl is None or len(keys) < 2:
                return
            dst = self.wells[(keys.index(wl.key) + 1) % len(keys)]
            try:
                self.tui.execute_key_action(
                    "dnd",
                    {"op": "window_to_window", "source_agent_id": wl.agent_id, "target_agent_id": dst.agent_id},
                )
                self._xray_cache.invalidate(wl.agent_id)
                self._xray_cache.invalidate(dst.agent_id)
            except Exception as exc:
                self.tui.status_message = f"Transplant failed: {exc}"
            self.reload()
            self.render_all()

    # ------------------------------------------------------------------ hover tooltips
    def _hide_tip(self) -> None:
        self._tip_ref = None
        if self._tip_timer is not None:
            self._tip_timer.stop()
            self._tip_timer = None
        try:
            self.query_one(HoverTip).hide()
        except NoMatches:
            pass

    def _hover(self, meta: Dict[str, Any], x: int, y: int) -> None:
        ref: Optional[Tuple[str, str]] = None
        if isinstance(meta.get("block"), str):
            ref = ("block", meta["block"])
        elif isinstance(meta.get("stratum"), str) and isinstance(meta.get("well"), str):
            ref = ("stratum", f"{meta['well']}|{meta['stratum']}")
        if ref == self._tip_ref:
            return
        self._hide_tip()
        self._tip_ref = ref
        if ref is None or self.grabbed is not None or self.query_one(ContextMenu).is_open:
            return
        self._tip_timer = self.set_timer(self.TIP_DELAY, lambda: self._show_tip(ref, x, y))

    def _tip_text(self, ref: Tuple[str, str]) -> Optional[str]:
        from context_palace.blocks import fmt_tokens

        kind, val = ref
        if kind == "block":
            ci, bi = (int(v) for v in val.split(":"))
            if not (0 <= ci < len(self.courses) and 0 <= bi < len(self.courses[ci])):
                return None
            p = self.courses[ci][bi]
            if len(p.block.name) <= p.w - 4:
                return None
            if (ci, bi) == self.sel and self.query_one(PeekCard).display:
                return None  # the peek card already shows the full name
            return p.block.name
        agent_id, key = val.split("|", 1)
        wl = next((w for w in self.wells if w.agent_id == agent_id), None)
        if wl is None:
            return None
        seg = next((sg for sg in self._strata_for([wl])[0].get(agent_id, []) if sg.key == key), None)
        if seg is None:
            return None
        return f"{seg.label} · ~{fmt_tokens(seg.tokens)} tokens (est.)"

    def _show_tip(self, ref: Tuple[str, str], x: int, y: int) -> None:
        self._tip_timer = None
        if ref != self._tip_ref or self.grabbed is not None or self._mouse_dragging:
            return
        text = self._tip_text(ref)
        if text:
            self.query_one(HoverTip).show_at(
                text, x + 1, y + 1, origin=(self.styles.padding.left, self.styles.padding.top)
            )

    def on_mouse_scroll_down(self, event: Any) -> None:
        self._hide_tip()

    def on_mouse_scroll_up(self, event: Any) -> None:
        self._hide_tip()

    def on_leave(self, event: Any) -> None:
        self._hide_tip()

    def on_mouse_move(self, event: Any) -> None:
        if event.button or self._mouse_dragging:
            self._hide_tip()
        else:
            self._hover(getattr(event.style, "meta", {}) or {}, event.screen_x, event.screen_y)
        if self._mouse_block is not None and not self._mouse_dragging and event.button:
            ci, bi = self._mouse_block
            self.sel = (ci, bi)
            b = self.selected_block()
            if b is not None:
                self.sel_node_id = b.node_id
                self.grabbed = b
                self._mouse_dragging = True
                self.render_all()
        elif self._mouse_dragging:
            meta = getattr(event.style, "meta", {}) or {}
            agent = meta.get("well")
            wl = next((w for w in self.wells if w.agent_id == agent), None)
            if wl is not None and wl.key != self.target_key:
                self.target_key = wl.key
                self.render_all()

    def on_mouse_up(self, event: Any) -> None:
        import time as _time

        was_dragging = self._mouse_dragging
        if was_dragging:
            self._ignore_clicks_until = _time.monotonic() + 0.4
        self._mouse_block = None
        self._mouse_dragging = False
        if not was_dragging:
            return
        meta = getattr(event.style, "meta", {}) or {}
        agent = meta.get("well")
        wl = next((w for w in self.wells if w.agent_id == agent), None)
        if wl is not None and self.grabbed is not None:
            self._drop(self.grabbed, wl)
        else:
            self.grabbed = None
            self.render_all()


class SessionChatScreen(ModalScreen[Optional[str]]):
    """Scrollable full session Chat Log & Trajectory viewer anchored around a focused turn/concept."""

    ALLOW_SELECT = True

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("f", "jump_target", "Focus target turn", show=False),
        Binding("e", "manage_session", "Session settings", show=False),
        Binding("m", "manage_session", "Session settings", show=False),
        Binding("up", "scroll_up", show=False),
        Binding("k", "scroll_up", show=False),
        Binding("down", "scroll_down", show=False),
        Binding("j", "scroll_down", show=False),
        Binding("space", "grab_focused_turn", "Grab focused turn", show=False),
    ]

    DEFAULT_CSS = f"""
    SessionChatScreen {{
        align: center middle;
        background: {DARK_BG} 72%;
    }}
    SessionChatScreen.theme-light {{
        background: {LIGHT_BG} 72%;
    }}
    #chat-log-panel {{
        width: 90%;
        height: 86%;
        max-width: 164;
        max-height: 46;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK};
        padding: 1 2;
    }}
    SessionChatScreen.theme-light #chat-log-panel {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK};
    }}
    #chat-log-scroll {{
        height: 1fr;
        margin: 1 0;
        scrollbar-size-vertical: 1;
        scrollbar-color: {DARK_INK_45};
    }}
    SessionChatScreen.theme-light #chat-log-scroll {{
        scrollbar-color: {LIGHT_INK_45};
    }}
    #chat-log-header, #chat-log-footer {{
        height: auto;
    }}
    """

    def __init__(
        self,
        tui: Any,
        agent_id: str,
        focus_turn_id: int = 0,
        focus_concept: str = "",
        value_hint: str = "",
        theme_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.tui = tui
        self.agent_id = agent_id
        self.focus_turn_id = int(focus_turn_id or 0)
        self.focus_concept = focus_concept
        self.value_hint = value_hint
        self._explicit_theme = theme_mode
        self.turns: List[Any] = []
        self.source_label: str = "none"
        self.status_note: str = ""
        self._render_seq: int = 0
        self._target_widget: Optional[Static] = None

    @property
    def theme_name(self) -> str:
        return self._explicit_theme or getattr(self.tui, "theme_mode", "dark")

    def compose(self) -> ComposeResult:
        with Vertical(id="chat-log-panel"):
            yield Static(id="chat-log-header")
            yield VerticalScroll(id="chat-log-scroll")
            yield Static(id="chat-log-footer")

    def on_mount(self) -> None:
        self.set_class(self.theme_name == "light", "theme-light")
        for st in self.query(Static):
            st.auto_links = False
        self._render_log()
        self.call_after_refresh(self.action_jump_target)

    def _render_log(self) -> None:
        from rich import box
        from rich.console import Group
        from rich.panel import Panel
        from context_palace.block_detail import fmt_dt
        from context_palace.transcript_context import resolve_session_log

        th = get_theme(self.theme_name)
        sess = (
            self.tui.lake.get_agent_session(self.agent_id)
            if hasattr(self.tui.lake, "get_agent_session")
            else None
        )
        tp = getattr(sess, "transcript_path", None) if sess is not None else None
        self.turns, self.source_label = resolve_session_log(
            self.tui.lake,
            agent_id=self.agent_id,
            focus_turn_id=self.focus_turn_id,
            limit=200,
            transcript_path=tp,
            value_hint=self.value_hint,
        )

        # Header
        head = Table.grid(expand=True)
        head.add_column(justify="left")
        head.add_column(justify="right")
        title = Text()
        title.append("CHAT LOG & TRAJECTORY  ·  ", style=th.s_strong)
        title.append(self.agent_id or "(unknown session)", style=th.s_ink)
        if sess is not None:
            title.append(f"  [{sess.model_id}]", style=th.s_60)
        if self.focus_concept:
            title.append(f"  → {self.focus_concept}", style=th.s_strong)
        btns = Text()
        btns.append("[f Jump to Target]", style=_modal_click(th.s_strong, "jump_target"))
        btns.append("  ")
        btns.append("[e Session Settings]", style=_modal_click(th.s_ink, "manage_session"))
        btns.append("  ")
        btns.append("[× Close (Esc)]", style=_modal_click(th.s_45, "close"))
        head.add_row(title, btns)
        sub = Text(
            f"turns shown: {len(self.turns)}  ·  source: {self.source_label}"
            + (f"  ·  focused turn: {self.focus_turn_id}" if self.focus_turn_id > 0 else ""),
            style=th.s_45,
        )
        self.query_one("#chat-log-header", Static).update(Group(head, sub))

        self._render_seq += 1
        seq = self._render_seq
        self._target_widget = None
        scroll = self.query_one("#chat-log-scroll", VerticalScroll)
        scroll.remove_children()
        if not self.turns:
            msg_lines = [
                Text(f"No chat turns found yet for '{self.agent_id}'.", style=th.s_ink),
                Text(
                    "Turns appear automatically once transcripts are ingested (`context-palace scan-agents --ingest`) "
                    "or when `extractor.ingest_turns` / hooks run on a live session.",
                    style=th.s_60,
                    overflow="fold",
                ),
            ]
            scroll.mount(Static(Panel(Group(*msg_lines), box=box.ROUNDED, border_style=th.s_45)))
        else:
            for idx, ct in enumerate(self.turns):
                role_l = ct.role.lower()
                if role_l in ("user", "human", "operator"):
                    role_tag = "YOU"
                elif role_l == "memory":
                    role_tag = "MEMORY REVISION"
                else:
                    role_tag = f"AGENT ({self.agent_id})"
                ts_str = fmt_dt(ct.timestamp) if ct.timestamp else ""
                hdr = Text()
                if ct.is_target:
                    hdr.append("▸ FOCUSED TURN · ", style=th.s_strong)
                hdr.append(f"TURN {ct.turn_id}", style=th.s_strong if ct.is_target else th.s_ink)
                hdr.append(f" · {role_tag}", style=th.s_strong if ct.is_target else th.s_60)
                if ts_str and ts_str != "—":
                    hdr.append(f" · {ts_str}", style=th.s_45)
                if ct.extracted_concepts:
                    hdr.append(f"   extracted → {', '.join(ct.extracted_concepts[:5])}", style=th.s_60)

                body_lines = [hdr, Text(ct.content, style=th.s_ink if ct.is_target else th.s_60, overflow="fold")]
                if ct.is_target:
                    w = Static(
                        Panel(
                            Group(*body_lines),
                            box=box.HEAVY,
                            border_style=th.s_strong,
                            padding=(0, 1),
                        ),
                        id=f"chat-turn-{seq}-target-{idx}",
                        classes="chat-turn-target",
                    )
                    self._target_widget = w
                else:
                    w = Static(
                        Group(*body_lines, Text("─" * 40, style=th.s_28)),
                        id=f"chat-turn-{seq}-{idx}",
                    )
                scroll.mount(w)

        self._update_footer()

    def _update_footer(self) -> None:
        th = get_theme(self.theme_name)
        foot = Text()
        if self.status_note:
            foot.append(self.status_note, style=th.s_strong)
        else:
            foot.append("[↑↓ / j k] Scroll   ", style=th.s_60)
            foot.append("[f] Focus turn   ", style=_modal_click(th.s_60, "jump_target"))
            foot.append("[space] Grab turn as block   ", style=_modal_click(th.s_60, "grab_focused_turn"))
            foot.append("[e] Session CRUD   ", style=_modal_click(th.s_60, "manage_session"))
            foot.append("[esc] Back", style=_modal_click(th.s_45, "close"))
        self.query_one("#chat-log-footer", Static).update(foot)

    def action_jump_target(self) -> None:
        try:
            if self._target_widget is not None:
                self._target_widget.scroll_visible(animate=False)
            else:
                self.query(".chat-turn-target").last().scroll_visible(animate=False)
        except Exception:
            pass

    def action_scroll_up(self) -> None:
        self.query_one("#chat-log-scroll", VerticalScroll).scroll_up(animate=False)

    def action_scroll_down(self) -> None:
        self.query_one("#chat-log-scroll", VerticalScroll).scroll_down(animate=False)

    def action_grab_focused_turn(self) -> None:
        target_turn = next((t for t in self.turns if t.is_target), self.turns[-1] if self.turns else None)
        if target_turn is None or not hasattr(self.tui.lake, "create_concept"):
            self.status_note = "Nothing to grab from this session"
            self._update_footer()
            return
        base = self.focus_concept or re.sub(r"[^a-z0-9]+", "_", self.agent_id.lower()).strip("_") or "session"
        cname = f"{base}_t{target_turn.turn_id}"
        existing = self.tui.lake.get_concept(cname, include_tombstoned=True)
        if existing is None:
            self.tui.lake.create_concept(
                canonical_name=cname,
                category="decision" if target_turn.role in ("user", "operator") else "architecture",
                value=target_turn.content[:400],
                confidence=0.90,
                provenance_type="operator_crud",
                source_agent_id=self.agent_id or "operator",
                timestamp=target_turn.timestamp or None,
            )
            self.status_note = f"Grabbed turn {target_turn.turn_id} → concept '{cname}'"
        else:
            self.status_note = f"Turn {target_turn.turn_id} already captured as '{cname}'"
        self._update_footer()

    def action_manage_session(self) -> None:
        sess = (
            self.tui.lake.get_agent_session(self.agent_id)
            if hasattr(self.tui.lake, "get_agent_session")
            else None
        )
        if sess is None:
            self.status_note = f"'{self.agent_id}' is not currently registered in agent_sessions"
            self._render_log()
            return

        def _done(res: Optional[Dict[str, Any]]) -> None:
            if res and res.get("op") in ("upsert", "compact", "delete"):
                try:
                    self.status_note, _ = _apply_agent_crud_result(self.tui, res)
                except Exception as exc:
                    self.status_note = f"Session error: {exc}"
            self._render_log()

        self.app.push_screen(AgentCrudScreen(self.tui, agent_id=self.agent_id, theme_mode=self.theme_name), _done)

    def action_close(self) -> None:
        self.dismiss(None)


class BlockDetailScreen(ModalScreen[Optional[str]]):
    """`⏎` on a block: v3 2-column 4-tab inspector (`1 Context`, `2 Trajectories`, `3 Revisions`, `4 Relations`)."""

    ALLOW_SELECT = False

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
        Binding("1", "switch_tab(0)", "Context", show=False),
        Binding("2", "switch_tab(1)", "Trajectories", show=False),
        Binding("3", "switch_tab(2)", "Revisions", show=False),
        Binding("4", "switch_tab(3)", "Relations", show=False),
        Binding("tab", "switch_tab_next", "Next tab", show=False),
        Binding("up", "nav('up')", show=False),
        Binding("down", "nav('down')", show=False),
        Binding("left", "nav('left')", show=False),
        Binding("right", "nav('right')", show=False),
        Binding("k", "toggle_theme", "Theme", show=False),
        Binding("i", "inject_full", "Inject", show=False),
        Binding("s", "inject_summary", "Inject summary", show=False),
        Binding("p", "pin", "Pin", show=False),
        Binding("t", "time_travel", "Time-Travel", show=False),
        Binding("u", "update_concept", "Update", show=False),
        Binding("w", "cycle_target", "Cycle window", show=False),
        Binding("a", "add_relation", "Add relation", show=False),
        Binding("m", "manage_session", "Manage session", show=False),
        Binding("enter", "enter_action", "Open chat log", show=False),
        Binding("space", "space_action", "Grab", show=False),
    ]

    DEFAULT_CSS = f"""
    BlockDetailScreen {{
        align: center middle;
        background: {DARK_BG} 65%;
    }}
    BlockDetailScreen.theme-light {{
        background: {LIGHT_BG} 65%;
    }}
    #block-detail {{
        width: 92%;
        height: 88%;
        max-width: 172;
        max-height: 48;
        background: {DARK_BG};
        color: {DARK_INK};
        padding: 0;
    }}
    BlockDetailScreen.theme-light #block-detail {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
    }}
    #block-detail-body {{
        width: 100%;
        height: 100%;
    }}
    """

    def __init__(self, tui: Any, node_id: str, target_well: Optional[Any] = None) -> None:
        super().__init__()
        self.tui = tui
        self.node_id = node_id
        self.target_well = target_well
        self.active_tab: int = 1  # default = `2 Trajectories`
        self.sel_lane: int = 0
        self.sel_event: int = -1
        self.focus_rev: int = 0
        self.focus_rel: int = 0
        self._turn_focused: bool = False
        self.status_note: str = ""
        self.model: Optional[Any] = None
        self.last_renderable: Any = Text("")

    def compose(self) -> ComposeResult:
        with Vertical(id="block-detail"):
            yield Static(id="block-detail-body")

    def on_mount(self) -> None:
        self._sync_theme()
        self.query_one("#block-detail-body").auto_links = False
        self.render_detail()
        self.call_after_refresh(lambda: self.render_detail(reload_model=False))

    def on_resize(self, event: Any) -> None:
        self.call_after_refresh(lambda: self.render_detail(reload_model=False))

    @property
    def theme_name(self) -> str:
        return getattr(self.tui, "theme_mode", "dark")

    def _sync_theme(self) -> None:
        _fast_swap_theme_rules(self, self.theme_name == "light")

    def _modal_dims(self) -> Tuple[int, int]:
        try:
            body = self.query_one("#block-detail-body")
            bw, bh = body.content_size.width, body.content_size.height
            if bw >= 40 and bh >= 16:
                return bw, bh
        except Exception:
            pass
        sw, sh = getattr(self.size, "width", 0) or 180, getattr(self.size, "height", 0) or 50
        return max(84, min(172, round(sw * 0.92))), max(24, min(48, round(sh * 0.88)))

    def _load_model(self) -> Optional[Any]:
        from context_palace.block_detail import build_detail_model
        from context_palace.blocks import build_wells

        lake = self.tui.lake
        wells = build_wells(self.tui._fetch_agent_sessions())
        if self.target_well is not None:
            matched = next((w for w in wells if w.agent_id == self.target_well.agent_id), None)
            if matched is not None:
                self.target_well = matched
        elif wells:
            preferred = getattr(self.tui, "selected_agent_id", None)
            self.target_well = next((w for w in wells if w.agent_id == preferred), wells[0])

        capsule_preview = ""
        if self.target_well is not None and hasattr(self.tui, "retriever") and self.tui.retriever is not None:
            try:
                node = lake.get_concept(self.node_id, include_tombstoned=True)
                if node is not None:
                    cap = self.tui.retriever.build_context_capsule(
                        self.target_well.agent_id,
                        task_query=node.canonical_name,
                        as_of=getattr(self.tui, "as_of", None),
                    )
                    capsule_preview = (cap.markdown_payload or "")[:400]
            except Exception:
                capsule_preview = ""

        as_of = getattr(self.tui, "as_of", None)
        mode_lbl = "TIME-TRAVEL" if as_of is not None else "LIVE"
        return build_detail_model(
            lake=lake,
            node_id_or_name=self.node_id,
            wells=wells,
            target_well=self.target_well,
            db_path=getattr(lake, "db_path", ""),
            as_of=as_of,
            mode_label=mode_lbl,
            capsule_preview=capsule_preview,
        )

    def render_detail(self, reload_model: bool = True) -> None:
        from context_palace.block_detail import render_block_detail

        if not self.is_mounted:
            return
        self._sync_theme()
        mode = self.theme_name
        th = get_theme(mode)
        if reload_model or self.model is None:
            self.model = self._load_model()
        if self.model is None:
            self.last_renderable = Text("Block no longer exists.", style=th.s_45)
            self.query_one("#block-detail-body", Static).update(self.last_renderable)
            return

        if self.model.lanes:
            self.sel_lane = max(0, min(self.sel_lane, len(self.model.lanes) - 1))
        else:
            self.sel_lane = 0
            self.sel_event = -1

        w, h = self._modal_dims()
        self.last_renderable = render_block_detail(
            self.model,
            width=w,
            height=h,
            mode=mode,
            bg=th.bg,
            ink=th.ink,
            ink45=th.ink_45,
            ink16=th.ink_16,
            active_tab=self.active_tab,
            sel_lane=self.sel_lane,
            sel_event=self.sel_event,
            focus_rev=self.focus_rev,
            focus_rel=self.focus_rel,
            status_note=self.status_note,
        )
        self.query_one("#block-detail-body", Static).update(self.last_renderable)

    def _current_lane_and_event(self) -> Tuple[Optional[Any], Optional[Any]]:
        if self.model is None or not self.model.lanes:
            return None, None
        li = max(0, min(self.sel_lane, len(self.model.lanes) - 1))
        lane = self.model.lanes[li]
        if not lane.events:
            return lane, None
        ei = self.sel_event if 0 <= self.sel_event < len(lane.events) else len(lane.events) - 1
        return lane, lane.events[ei]

    # ------------------------------------------------------------------ navigation & tabs
    def action_switch_tab(self, tab_idx: int) -> None:
        self.active_tab = max(0, min(3, int(tab_idx)))
        self.status_note = ""
        self.render_detail(reload_model=False)

    def action_switch_tab_next(self) -> None:
        self.action_switch_tab((self.active_tab + 1) % 4)

    def action_select_lane(self, li: int) -> None:
        if self.model and self.model.lanes:
            self.sel_lane = max(0, min(int(li), len(self.model.lanes) - 1))
            self.sel_event = -1
            self._turn_focused = False
            self.status_note = ""
            self.render_detail(reload_model=False)

    def action_next_lane(self) -> None:
        if self.model and self.model.lanes:
            self.sel_lane = (self.sel_lane + 1) % len(self.model.lanes)
            self.sel_event = -1
            self._turn_focused = False
            self.render_detail(reload_model=False)

    def action_select_event(self, li: int, ei: int) -> None:
        if self.model and self.model.lanes:
            self.sel_lane = max(0, min(int(li), len(self.model.lanes) - 1))
            lane = self.model.lanes[self.sel_lane]
            if lane.events:
                self.sel_event = max(0, min(int(ei), len(lane.events) - 1))
                self._turn_focused = True
            self.status_note = ""
            self.render_detail(reload_model=False)

    def action_select_revision(self, idx: int) -> None:
        if self.model and self.model.revisions:
            self.focus_rev = max(0, min(int(idx), len(self.model.revisions) - 1))
            self.status_note = ""
            self.render_detail(reload_model=False)

    def action_nav(self, direction: str) -> None:
        if self.model is None:
            return
        if self.active_tab == 1:  # Trajectories
            lanes = self.model.lanes
            if not lanes:
                return
            if direction in ("up", "down"):
                delta = -1 if direction == "up" else 1
                self.sel_lane = (self.sel_lane + delta) % len(lanes)
                self.sel_event = -1
                self._turn_focused = False
            elif direction in ("left", "right"):
                lane = lanes[self.sel_lane]
                if not lane.events:
                    return
                cur = self.sel_event if 0 <= self.sel_event < len(lane.events) else len(lane.events) - 1
                delta = -1 if direction == "left" else 1
                self.sel_event = max(0, min(len(lane.events) - 1, cur + delta))
                self._turn_focused = True
        elif self.active_tab == 2:  # Revisions
            if self.model.revisions and direction in ("up", "down"):
                delta = -1 if direction == "up" else 1
                self.focus_rev = (self.focus_rev + delta) % len(self.model.revisions)
        elif self.active_tab == 3:  # Relations
            total_rels = len(self.model.relations) + len(self.model.historical_relations)
            if total_rels and direction in ("up", "down"):
                delta = -1 if direction == "up" else 1
                self.focus_rel = (self.focus_rel + delta) % total_rels
        self.status_note = ""
        self.render_detail(reload_model=False)

    # ------------------------------------------------------------------ block actions
    def action_toggle_theme(self) -> None:
        try:
            self.tui.execute_key_action("k", {})
        except Exception:
            self.tui.theme_mode = "light" if self.theme_name == "dark" else "dark"
        self.render_detail(reload_model=False)

    def action_cycle_target(self) -> None:
        if self.model and self.model.wells:
            keys = [w.key for w in self.model.wells]
            cur = self.target_well.key if self.target_well else keys[0]
            nxt = keys[(keys.index(cur) + 1) % len(keys)] if cur in keys else keys[0]
            self.target_well = next(w for w in self.model.wells if w.key == nxt)
            self.tui.selected_agent_id = self.target_well.agent_id
            self.status_note = f"Target window → [{self.target_well.key}] {self.target_well.agent_id}"
            self.render_detail()

    def action_inject_full(self) -> None:
        self.dismiss("inject")

    def action_inject_summary(self) -> None:
        self.dismiss("inject_summary")

    def action_grab(self) -> None:
        self.dismiss("grab")

    def action_space_action(self) -> None:
        if self.active_tab == 1 and self._turn_focused:
            self.action_grab_turn()
        else:
            self.dismiss("grab")

    def action_grab_turn(self) -> None:
        lane, ev = self._current_lane_and_event()
        if ev is None or self.model is None:
            self.dismiss("grab")
            return
        node = self.tui.lake.get_concept(self.node_id, include_tombstoned=True)
        if node is not None and ev.value.strip() == (node.active_value or "").strip():
            self.dismiss("grab")
            return
        cat_map = {"belief": "architecture", "decision": "decision", "idea": "task", "fact": "config", "conflict": "constraint"}
        cat = cat_map.get(ev.kind, "architecture")
        cname = f"{self.model.canonical_name}_t{ev.turn_id}_r{ev.rev_num}"
        existing = self.tui.lake.get_concept(cname, include_tombstoned=True)
        if existing is None:
            created = self.tui.lake.create_concept(
                canonical_name=cname,
                category=cat,
                value=ev.value,
                confidence=ev.confidence,
                provenance_type=ev.provenance_type,
                source_agent_id=lane.agent_id if lane else "operator",
                timestamp=ev.timestamp or None,
            )
            try:
                self.tui.lake.add_edge(created.node_id, self.node_id, "derived_from", weight=0.9)
            except Exception:
                pass
            target_id = created.node_id
        else:
            target_id = existing.node_id
        self.dismiss(f"grab_node:{target_id}")

    def action_pin(self) -> None:
        node = self.tui.lake.get_concept(self.node_id, include_tombstoned=True)
        if node is not None and hasattr(self.tui.lake, "pin_concept"):
            new_state = not node.pinned
            self.tui.lake.pin_concept(node.canonical_name, new_state)
            self.status_note = f"{'Pinned' if new_state else 'Unpinned'} '{node.canonical_name}'"
        self.render_detail()

    def action_update_concept(self) -> None:
        node = self.tui.lake.get_concept(self.node_id, include_tombstoned=True)
        if node is None:
            return

        def _done(res: Optional[Dict[str, Any]]) -> None:
            if res and res.get("op") in ("update", "delete", "pin_inject", "nl"):
                op = res["op"]
                key_map = {"update": "u", "delete": "d", "pin_inject": "p", "nl": "nl"}
                pl = res.get("payload") or res
                try:
                    self.tui.execute_key_action(key_map[op], pl)
                    self.status_note = f"Updated '{node.canonical_name}'"
                except Exception as exc:
                    self.status_note = f"Update error: {exc}"
            self.render_detail()

        self.app.push_screen(
            ConceptCrudScreen(self.tui, node_id_or_name=node.canonical_name, is_create=False, theme_mode=self.theme_name),
            _done,
        )

    def action_time_travel(self) -> None:
        default_ts = ""
        if self.active_tab == 2 and self.model and self.model.revisions:
            revs = list(reversed(self.model.revisions))
            rev = revs[max(0, min(self.focus_rev, len(revs) - 1))]
            default_ts = f"{rev.timestamp:.3f}" if rev.timestamp else ""
        else:
            _, ev = self._current_lane_and_event()
            if ev and ev.timestamp:
                default_ts = f"{ev.timestamp:.3f}"

        def _submit(values: Optional[Dict[str, str]]) -> None:
            if values is None:
                return
            self._apply_time_travel(values.get("as_of", "").strip())

        self.app.push_screen(
            PromptScreen(
                "[t] Time-travel snapshot",
                [("as_of", "Unix timestamp (blank = LIVE)", default_ts)],
                hint="Inspect ContextLake.snapshot(as_of) at this revision",
                theme_mode=self.theme_name,
            ),
            _submit,
        )

    def action_time_travel_rev(self, ts: float) -> None:
        self._apply_time_travel(f"{float(ts):.6f}" if ts else "")

    def _apply_time_travel(self, raw_ts: str) -> None:
        try:
            as_of = float(raw_ts) if raw_ts else None
        except ValueError:
            self.status_note = f"Invalid timestamp: {raw_ts!r}"
            self.render_detail()
            return
        try:
            self.tui.execute_key_action("t", {"as_of": as_of})
            if as_of is None:
                self.status_note = "Returned to LIVE mode"
            else:
                snap = self.tui.lake.snapshot(as_of)
                match = next((b for b in snap.get("beliefs", []) if b.get("node_id") == self.node_id), None)
                self.status_note = (
                    f"as_of {as_of:.0f}: “{str(match['value'])[:46]}”" if match else f"as_of {as_of:.0f}: not created yet"
                )
        except Exception as exc:
            self.status_note = f"Time-travel error: {exc}"
        self.render_detail()

    def action_open_session(self) -> None:
        if self.active_tab == 2 and self.model and self.model.revisions:
            revs = list(reversed(self.model.revisions))
            ev = revs[max(0, min(self.focus_rev, len(revs) - 1))]
            agent_id = ev.agent_id
        else:
            lane, ev = self._current_lane_and_event()
            if lane is None:
                self.status_note = "No trajectory session selected"
                self.render_detail()
                return
            agent_id = lane.agent_id

        self.app.push_screen(
            SessionChatScreen(
                self.tui,
                agent_id=agent_id,
                focus_turn_id=ev.turn_id if ev else 0,
                focus_concept=self.model.canonical_name if self.model else "",
                value_hint=ev.value if ev else "",
                theme_mode=self.theme_name,
            ),
            lambda _: self.render_detail(),
        )

    def action_manage_session(self) -> None:
        lane, _ = self._current_lane_and_event()
        if lane is None:
            self.status_note = "No trajectory session selected"
            self.render_detail()
            return
        sess = self.tui.lake.get_agent_session(lane.agent_id) if hasattr(self.tui.lake, "get_agent_session") else None
        if sess is None:
            self.status_note = f"'{lane.agent_id}' is not an open agent window"
            self.render_detail()
            return

        def _done(res: Optional[Dict[str, Any]]) -> None:
            if res and res.get("op") in ("upsert", "compact", "delete"):
                try:
                    self.status_note, _ = _apply_agent_crud_result(self.tui, res)
                except Exception as exc:
                    self.status_note = f"Session error: {exc}"
            self.render_detail()

        self.app.push_screen(AgentCrudScreen(self.tui, agent_id=lane.agent_id, theme_mode=self.theme_name), _done)

    def action_enter_action(self) -> None:
        if self.active_tab == 3 and self.model:
            all_rels = self.model.relations + self.model.historical_relations
            if all_rels:
                rel = all_rels[max(0, min(self.focus_rel, len(all_rels) - 1))]
                self.action_open_relation(rel.other_id)
                return
        if self.active_tab == 2 and self.model and self.model.revisions:
            revs = list(reversed(self.model.revisions))
            rev = revs[max(0, min(self.focus_rev, len(revs) - 1))]
            self.action_time_travel_rev(rev.timestamp)
            return
        self.action_open_session()

    def action_open_relation(self, other_id: str) -> None:
        if not other_id or other_id == self.node_id:
            return
        other = self.tui.lake.get_concept(other_id, include_tombstoned=True)
        if other is None:
            self.status_note = f"Linked node {other_id[:12]} not found"
            self.render_detail()
            return
        self.app.push_screen(
            BlockDetailScreen(self.tui, other.node_id, self.target_well),
            lambda _: self.render_detail(),
        )

    def action_add_relation(self) -> None:
        node = self.tui.lake.get_concept(self.node_id, include_tombstoned=True)
        if node is None:
            return

        def _submit(values: Optional[Dict[str, str]]) -> None:
            if not values:
                return
            tgt_name = values.get("target", "").strip()
            rel_type = values.get("relation_type", "depends_on").strip() or "depends_on"
            tgt = self.tui.lake.get_concept(tgt_name, include_tombstoned=False)
            if tgt is None:
                self.status_note = f"Target concept '{tgt_name}' not found"
                self.render_detail()
                return
            try:
                self.tui.lake.add_edge(node.node_id, tgt.node_id, rel_type, weight=0.9)
                self.status_note = f"Added {rel_type} → {tgt.canonical_name}"
            except Exception as exc:
                self.status_note = f"Edge error: {exc}"
            self.render_detail()

        self.app.push_screen(
            PromptScreen(
                f"[+] Add relation from {node.canonical_name}",
                [
                    ("target", "Target concept name or ID", ""),
                    ("relation_type", "Relation type", "depends_on"),
                ],
                hint="depends_on | configures | implements | verified_by | conflicts_with",
                theme_mode=self.theme_name,
            ),
            _submit,
        )

    def action_close(self) -> None:
        self.dismiss(None)



def build_inventory_report(tui: Any) -> Tuple[str, str]:
    """Full untruncated inventory via inventory.LakeInventoryExporter (same as `context-palace list-all`)."""
    import contextlib
    import io

    from context_palace import tui as tui_module

    if tui_module.list_everything is None or tui_module.render_list_all_report is None:
        return ("inventory unavailable", "context_palace.inventory could not be imported")
    with contextlib.redirect_stdout(io.StringIO()):
        inventory = tui_module.list_everything(tui.lake)
        report = tui_module.render_list_all_report(inventory, format="rich")
    summary = inventory.get("summary", {}) if isinstance(inventory, dict) else {}
    title = (
        f"{summary.get('total_nodes', 0):,} nodes · {summary.get('total_edges', 0):,} edges · "
        f"{summary.get('total_sessions', 0):,} sessions · {summary.get('registered_models', 0):,} models"
    )
    return title, report


class ContextPalaceApp(App[None]):
    """Textual Memory Palace control plane with Dark/Light modes and full clickable CRUD."""

    TITLE = "Context Palace"
    REFRESH_SECONDS = 5.0
    ALLOW_SELECT = False

    CSS = f"""
    Screen {{
        background: {DARK_BG};
        color: {DARK_INK};
        padding: 0 1;
    }}
    Screen.theme-light {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
    }}
    #window {{
        background: {DARK_BG};
        border: round {DARK_INK};
        padding: 0 1;
        height: 1fr;
    }}
    Screen.theme-light #window {{
        background: {LIGHT_BG};
        border: round {LIGHT_INK};
    }}
    #header {{
        height: auto;
        margin-bottom: 1;
    }}
    #grid {{
        layout: grid;
        grid-size: 2 2;
        grid-columns: 5fr 3fr;
        grid-rows: 1fr 1.15fr;
        grid-gutter: 0 1;
        height: 1fr;
    }}
    #grid.stacked {{
        grid-size: 1;
        grid-columns: 1fr;
        grid-rows: auto;
        overflow-y: auto;
        scrollbar-size-vertical: 1;
        scrollbar-color: {DARK_INK_45};
        scrollbar-color-hover: {DARK_INK};
        scrollbar-color-active: {DARK_INK};
        scrollbar-background: {DARK_BG};
        scrollbar-background-hover: {DARK_BG};
        scrollbar-background-active: {DARK_BG};
    }}
    Screen.theme-light #grid.stacked {{
        scrollbar-color: {LIGHT_INK_45};
        scrollbar-color-hover: {LIGHT_INK};
        scrollbar-color-active: {LIGHT_INK};
        scrollbar-background: {LIGHT_BG};
        scrollbar-background-hover: {LIGHT_BG};
        scrollbar-background-active: {LIGHT_BG};
    }}
    #grid.stacked .pane {{
        height: auto;
        max-height: 30;
    }}
    .pane {{
        background: {DARK_BG};
        border: round {DARK_INK};
        padding: 0 1;
        scrollbar-size-vertical: 1;
        scrollbar-gutter: stable;
        scrollbar-color: {DARK_INK_45};
        scrollbar-color-hover: {DARK_INK};
        scrollbar-color-active: {DARK_INK};
        scrollbar-background: {DARK_BG};
        scrollbar-background-hover: {DARK_BG};
        scrollbar-background-active: {DARK_BG};
    }}
    Screen.theme-light .pane {{
        background: {LIGHT_BG};
        border: round {LIGHT_INK};
        scrollbar-color: {LIGHT_INK_45};
        scrollbar-color-hover: {LIGHT_INK};
        scrollbar-color-active: {LIGHT_INK};
        scrollbar-background: {LIGHT_BG};
        scrollbar-background-hover: {LIGHT_BG};
        scrollbar-background-active: {LIGHT_BG};
    }}
    .pane Static {{
        background: {DARK_BG};
        width: 1fr;
    }}
    Screen.theme-light .pane Static {{
        background: {LIGHT_BG};
    }}
    #nl-agent-bar {{
        height: auto;
        border-top: solid {DARK_INK_16};
        padding: 0;
        background: {DARK_BG};
    }}
    Screen.theme-light #nl-agent-bar {{
        border-top: solid {LIGHT_INK_16};
        background: {LIGHT_BG};
    }}
    #nl-agent-input {{
        background: {DARK_BG};
        color: {DARK_INK};
        border: none;
        height: 1;
        padding: 0 1;
    }}
    Screen.theme-light #nl-agent-input {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
    }}
    #statusbar {{
        height: auto;
        border-top: solid {DARK_INK_16};
        padding-top: 0;
    }}
    Screen.theme-light #statusbar {{
        border-top: solid {LIGHT_INK_16};
    }}
    Toast {{
        background: {DARK_BG};
        color: {DARK_INK};
        border-left: wide {DARK_INK};
    }}
    Screen.theme-light Toast {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border-left: wide {LIGHT_INK};
    }}
    """

    BINDINGS = [
        Binding("c", "create", "Create"),
        Binding("r", "read", "Read"),
        Binding("u", "update", "Update"),
        Binding("d", "delete", "Delete"),
        Binding("l", "list_all", "List All"),
        Binding("a", "ask", "Ask"),
        Binding("p", "pin_inject", "Pin & Inject"),
        Binding("m", "models", "Models"),
        Binding("t", "time_travel", "Time-Travel"),
        Binding("o", "cycle_sort_order", "Order"),
        Binding("w", "open_drag_drop_studio", "Drag & Drop"),
        Binding("b", "open_blocks", "Blocks"),
        Binding("slash", "focus_nl_agent", "NL Agent", show=False),
        Binding("escape", "blur_nl_agent", "Blur", show=False),
        Binding("k", "toggle_theme", "Theme"),
        Binding("S", "open_screensaver", "Screensaver"),
        Binding("ctrl+j", "open_screensaver", "Screensaver", show=False),
        Binding("g", "open_crud_hub", "CRUD Hub", show=False),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        tui: Any,
        search_query: str = "",
        refresh_seconds: Optional[float] = None,
        theme_mode: Optional[str] = None,
        idle_screensaver_seconds: float = 0.0,
        screensaver_color_mode: str = "auto",
        initial_screen: str = "palace",
    ) -> None:
        super().__init__()
        self.tui = tui
        if theme_mode in ("dark", "light"):
            self.tui.theme_mode = theme_mode
        elif not hasattr(self.tui, "theme_mode") or self.tui.theme_mode not in ("dark", "light"):
            self.tui.theme_mode = "dark"
        self.search_query = search_query
        self.refresh_seconds = self.REFRESH_SECONDS if refresh_seconds is None else refresh_seconds
        self.idle_screensaver_seconds: float = max(0.0, float(idle_screensaver_seconds or 0.0))
        self.screensaver_color_mode: str = screensaver_color_mode
        self.initial_screen: str = "blocks" if initial_screen == "blocks" else "palace"
        self._last_activity_ts: float = time_monotonic()
        self._screensaver_active: bool = False
        self.last_data: Any = None
        self.pane_renderables: Dict[str, Any] = {}
        self._theme_pane_cache: Dict[Tuple[Any, ...], Tuple[Any, _CachedRichVisual]] = {}
        self._sync_lock = threading.Lock()
        self._sync_in_flight: bool = False
        self._sync_explicit_pending: bool = False
        self._sync_closed: bool = False
        self._sync_executor: Optional[ThreadPoolExecutor] = None

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with Container(id="window"):
            yield Static(id="header")
            with Container(id="grid"):
                with VerticalScroll(classes="pane", id="pane-windows"):
                    yield Static(id="windows")
                with VerticalScroll(classes="pane", id="pane-lake"):
                    yield Static(id="lake")
                with VerticalScroll(classes="pane", id="pane-graph"):
                    yield Static(id="graph")
                with VerticalScroll(classes="pane", id="pane-audit"):
                    yield Static(id="audit")
            with Container(id="nl-agent-bar"):
                yield Input(
                    value="",
                    placeholder='palace-agent > Type any update or question in plain English and press Enter (e.g. "Change one_click_install to support brew + curl and set confidence 99%")',
                    id="nl-agent-input",
                )
            yield Static(id="statusbar")

    def on_mount(self) -> None:
        self._sync_theme_class()
        for st in self.query(Static):
            st.auto_links = False
        self._apply_breakpoint(self.size.width)
        self.set_focus(None)
        if self.initial_screen == "blocks":
            self.call_after_refresh(self.action_open_blocks)
        else:
            self.refresh_panes()
        if self.refresh_seconds and self.refresh_seconds > 0:
            self._schedule_background_sync(explicit=False)
            self.set_interval(self.refresh_seconds, self._on_periodic_refresh)
        if self.idle_screensaver_seconds > 0:
            self._last_activity_ts = time_monotonic()
            poll_interval = min(1.0, max(0.05, self.idle_screensaver_seconds / 4.0))
            self.set_interval(poll_interval, self._check_idle_screensaver)

    def on_unmount(self) -> None:
        with self._sync_lock:
            self._sync_closed = True
            self._sync_explicit_pending = False
            executor = self._sync_executor
            self._sync_executor = None
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    def _on_periodic_refresh(self) -> None:
        self.refresh_panes()
        self._schedule_background_sync(explicit=False)

    def _schedule_background_sync(self, explicit: bool = False) -> bool:
        with self._sync_lock:
            if self._sync_closed:
                return False
            if explicit:
                self._sync_explicit_pending = True
            if self._sync_in_flight:
                return False
            if self._sync_executor is None:
                self._sync_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cp-sync")
            self._sync_in_flight = True
            executor = self._sync_executor

        lake = getattr(self.tui, "lake", None)
        existing_snapshot = (
            list(lake.list_agent_sessions())
            if lake is not None and hasattr(lake, "list_agent_sessions")
            else []
        )

        def _worker() -> None:
            discovered: Any = None
            preextracted_topics: Dict[str, Dict[str, Any]] = {}
            err: Optional[Exception] = None
            try:
                if hasattr(self.tui, "discover_live_sessions_for_sync"):
                    discovered, preextracted_topics = self.tui.discover_live_sessions_for_sync(
                        existing_snapshot
                    )
                elif hasattr(self.tui, "sync_sessions_now"):
                    discovered = self.tui.sync_sessions_now()
            except Exception as exc:
                err = exc
            with self._sync_lock:
                closed = self._sync_closed
            if closed or not self.is_running:
                with self._sync_lock:
                    self._sync_in_flight = False
                    self._sync_explicit_pending = False
                return
            try:
                self.call_from_thread(
                    self._on_background_sync_done,
                    discovered,
                    preextracted_topics,
                    err,
                    explicit,
                )
            except Exception:
                with self._sync_lock:
                    self._sync_in_flight = False
                    self._sync_explicit_pending = False

        try:
            executor.submit(_worker)
        except Exception:
            with self._sync_lock:
                self._sync_in_flight = False
                self._sync_explicit_pending = False
            return False
        return True

    def _on_background_sync_done(
        self,
        discovered: Any,
        preextracted_topics: Optional[Dict[str, Dict[str, Any]]],
        err: Optional[Exception],
        explicit: bool,
    ) -> None:
        with self._sync_lock:
            self._sync_in_flight = False
            eff_explicit = explicit or self._sync_explicit_pending
            self._sync_explicit_pending = False
            closed = self._sync_closed
        if closed or not self.is_running:
            return

        if err is not None:
            if eff_explicit:
                self.tui.status_message = f"Error: {err}"
                self.tui.last_output = [f"palace$ m … failed: {err}"]
        else:
            if hasattr(self.tui, "apply_synced_sessions"):
                sessions = self.tui.apply_synced_sessions(
                    discovered, preextracted_topics=preextracted_topics
                )
            else:
                sessions = list(discovered or ())
            if eff_explicit:
                self.tui.status_message = f"Synced {len(sessions)} agent model windows"
                self.tui.last_output = [
                    "palace$ m",
                    f"  {len(sessions)} agent model windows refreshed",
                ]

        if err is None or eff_explicit:
            if isinstance(self.screen, BlocksScreen):
                if self.screen.grabbed is None and not self.screen._mouse_dragging:
                    self.screen.reload()
                    self.screen.render_all()
            else:
                self.refresh_panes()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "nl-agent-input":
            instruction = event.input.value.strip()
            event.input.value = ""
            self.set_focus(None)
            if not instruction:
                return
            self._run(
                "nl",
                {
                    "instruction": instruction,
                    "default_node_name": getattr(self.tui, "selected_node_id", None) or "",
                },
                lambda r: [
                    f"palace-agent > {instruction}",
                    f"  → {r.get('reply', 'Updated')}",
                ],
            )

    def on_resize(self, event: Any) -> None:
        self._apply_breakpoint(event.size.width)
        self.refresh_panes()

    def _find_pane_id_at(self, screen_x: int, screen_y: int) -> Optional[str]:
        try:
            widget, _ = self.get_widget_at(screen_x, screen_y)
        except Exception:
            return None
        cur: Any = widget
        while cur is not None:
            wid = getattr(cur, "id", None)
            if wid in ("pane-windows", "pane-lake", "pane-graph", "pane-audit"):
                return wid
            cur = getattr(cur, "parent", None)
        return None

    def _touch_activity(self) -> None:
        self._last_activity_ts = time_monotonic()

    def on_key(self, _event: Any) -> None:
        self._touch_activity()

    def on_mouse_move(self, _event: Any) -> None:
        self._touch_activity()

    def _check_idle_screensaver(self) -> None:
        if self.idle_screensaver_seconds <= 0 or self._screensaver_active:
            return
        if (time_monotonic() - self._last_activity_ts) >= self.idle_screensaver_seconds:
            self.action_open_screensaver()

    def action_open_screensaver(self) -> None:
        if self._screensaver_active:
            return
        from context_palace.screensaver import JellyfishScreensaverScreen

        self._screensaver_active = True

        def _on_dismiss(_result: Any) -> None:
            self._screensaver_active = False
            self._touch_activity()

        self.push_screen(
            JellyfishScreensaverScreen(
                color_mode=self.screensaver_color_mode,  # type: ignore[arg-type]
                theme_mode=getattr(self.tui, "theme_mode", "dark"),
            ),
            _on_dismiss,
        )

    def on_mouse_down(self, event: Any) -> None:
        self._touch_activity()
        self._mouse_down_pane = self._find_pane_id_at(event.screen_x, event.screen_y)

    def on_mouse_up(self, event: Any) -> None:
        src_pane = getattr(self, "_mouse_down_pane", None)
        self._mouse_down_pane = None
        dst_pane = self._find_pane_id_at(event.screen_x, event.screen_y)
        if not src_pane or not dst_pane or src_pane == dst_pane:
            return
        if src_pane in ("pane-lake", "pane-graph") and dst_pane == "pane-windows":
            target_agent = self._worst_agent()
            if target_agent:
                self.action_drop_on_window(target_agent)
        elif src_pane == "pane-windows" and dst_pane in ("pane-lake", "pane-graph"):
            src_agent = self._worst_agent()
            if src_agent:
                self.action_drag_window_to_lake(src_agent)

    def _sync_theme_class(self) -> None:
        mode = getattr(self.tui, "theme_mode", "dark")
        _fast_swap_theme_rules(self.screen, mode == "light")

    def _apply_breakpoint(self, width: int) -> None:
        grid = self.query_one("#grid")
        grid.set_class(width < STACK_BELOW_COLUMNS, "stacked")

    # -------------------------------------------------------------- live data
    _ALL_PANES: Tuple[str, ...] = ("header", "windows", "lake", "graph", "audit", "statusbar")
    _CachedRichVisual = _CachedRichVisual

    @staticmethod
    def _build_pane_renderable(
        widget_id: str,
        data: DashboardData,
        width: int,
    ) -> Any:
        if widget_id == "header":
            return build_header(data)
        if widget_id == "windows":
            return build_windows_pane(data)
        if widget_id == "lake":
            return build_lake_pane(data)
        if widget_id == "graph":
            return build_graph_pane(data, max_roots=12)
        if widget_id == "audit":
            return build_audit_pane(data)
        if widget_id == "statusbar":
            return build_status_bar(data, width=width)
        return None

    def _apply_dashboard_data(
        self,
        data: DashboardData,
        panes: Optional[Sequence[str]] = None,
        *,
        layout: bool = True,
    ) -> None:
        from dataclasses import replace as dc_replace

        target_panes = self._ALL_PANES if panes is None else tuple(panes)
        data_id = id(data)
        if getattr(self, "_theme_pane_data_id", None) != data_id:
            self._theme_pane_cache.clear()
            self._theme_pane_data_id = data_id
        theme_mode = getattr(data, "theme_mode", "dark")
        sort_order = getattr(data, "graph_sort_order", "pinned_recent")
        w_sz, h_sz = self.size.width, self.size.height

        for widget_id in target_panes:
            sort_part = sort_order if widget_id == "graph" else ""
            cache_key = (widget_id, theme_mode, sort_part, w_sz, h_sz)
            if widget_id != "audit" and cache_key in self._theme_pane_cache:
                renderable, visual = self._theme_pane_cache[cache_key]
                self.pane_renderables[widget_id] = renderable
                try:
                    widget = self.query_one(f"#{widget_id}", Static)
                    widget.update(visual, layout=layout)
                except NoMatches:
                    pass
                continue
            if widget_id in ("windows", "lake", "graph", "statusbar"):
                other_mode = "light" if theme_mode == "dark" else "dark"
                other_key = (widget_id, other_mode, sort_part, w_sz, h_sz)
                other_entry = self._theme_pane_cache.get(other_key)
                if other_entry is not None:
                    _, other_visual = other_entry
                    if other_visual._cached_strips is not None and other_visual._cached_width is not None:
                        try:
                            widget = self.query_one(f"#{widget_id}", Static)
                            recolored = _recolor_strips(other_visual._cached_strips, theme_mode == "light")
                            snap_data = dc_replace(
                                data, theme_mode=theme_mode, graph_sort_order=sort_order
                            )

                            def _make_renderable(
                                wid: str = widget_id,
                                d: DashboardData = snap_data,
                                width: int = w_sz,
                            ) -> Any:
                                return self._build_pane_renderable(wid, d, width)

                            proxy = _LazyRichRenderable(_make_renderable)
                            visual = self._CachedRichVisual(
                                widget,
                                proxy,
                                cached_strips=recolored,
                                cached_width=other_visual._cached_width,
                                renderable_factory=_make_renderable,
                            )
                            self.pane_renderables[widget_id] = proxy
                            self._theme_pane_cache[cache_key] = (proxy, visual)
                            widget.update(visual, layout=layout)
                            continue
                        except NoMatches:
                            pass
            renderable = self._build_pane_renderable(widget_id, data, w_sz)
            if renderable is None:
                continue
            self.pane_renderables[widget_id] = renderable
            try:
                widget = self.query_one(f"#{widget_id}", Static)
                visual = self._CachedRichVisual(widget, renderable)
                if widget_id != "audit":
                    self._theme_pane_cache[cache_key] = (renderable, visual)
                widget.update(visual, layout=layout)
            except NoMatches:  # the Blocks screen (or a modal) is on top; it renders itself
                pass

    def refresh_panes(self) -> None:
        self._sync_theme_class()
        data = self.tui.collect_dashboard_data(
            search_query=self.search_query,
            frontend="textual",
            size=(self.size.width, self.size.height),
        )
        self.last_data = data
        self._apply_dashboard_data(data)

    # ---------------------------------------------------------------- actions
    def _run(self, key: str, payload: Dict[str, Any], summarize: Callable[[Dict[str, Any]], List[str]]) -> None:
        try:
            result = self.tui.execute_key_action(key, payload)
            lines = summarize(result)
        except Exception as exc:
            self.tui.status_message = f"Error: {exc}"
            lines = [f"palace$ {key} … failed: {exc}"]
        self.tui.last_output = lines
        self.refresh_panes()

    def _prompt(
        self,
        title: str,
        fields: Sequence[Field],
        on_submit: Callable[[Dict[str, str]], None],
        hint: str = "",
    ) -> None:
        def _done(values: Optional[Dict[str, str]]) -> None:
            if values is None:
                self.tui.status_message = "Cancelled"
                self.refresh_panes()
                return
            on_submit(values)

        self.push_screen(
            PromptScreen(title, fields, hint=hint, theme_mode=getattr(self.tui, "theme_mode", "dark")),
            _done,
        )

    def _worst_agent(self) -> str:
        sessions = self.last_data.sessions if self.last_data is not None else []
        if self.tui.selected_agent_id:
            return self.tui.selected_agent_id
        if not sessions:
            return ""
        return max(sessions, key=lambda s: s.utilization_pct).agent_id

    # -------------------------------------------------------- clickable hooks
    def action_hotkey(self, key: str) -> None:
        dispatch = {
            "c": self.action_create,
            "r": self.action_read,
            "u": self.action_update,
            "d": self.action_delete,
            "l": self.action_list_all,
            "a": self.action_ask,
            "p": self.action_pin_inject,
            "m": self.action_models,
            "t": self.action_time_travel,
            "o": self.action_cycle_sort_order,
            "w": self.action_open_drag_drop_studio,
            "b": self.action_open_blocks,
            "k": self.action_toggle_theme,
            "q": self.action_quit,
        }
        fn = dispatch.get(key.lower())
        if fn is not None:
            fn()

    def action_open_drag_drop_studio(self) -> None:
        """Open the split-screen Drag & Drop Context Studio (Centralized SQLite Lake <-> Actual Open Windows)."""
        init_drag = getattr(self, "_main_drag_state", None)
        self._main_drag_state = None
        self.push_screen(
            DragDropStudioScreen(
                self.tui,
                theme_mode=getattr(self.tui, "theme_mode", "dark"),
                initial_drag=init_drag,
            ),
            lambda _: self.refresh_panes(),
        )

    def action_open_blocks(self) -> None:
        """Open the `[b] Blocks` view: the lake as a wall of token-sized blocks, live windows as drop wells."""
        self.push_screen(BlocksScreen(self.tui, refresh_seconds=self.refresh_seconds), lambda _: self.refresh_panes())

    def action_start_drag_concept(self, node_id_or_name: str) -> None:
        """Pick up a concept card from the Centralized SQLite Lake to drop onto an open Agent Window."""
        self.tui.selected_node_id = node_id_or_name
        node = self.tui.lake.get_concept(node_id_or_name, include_tombstoned=True)
        c_info = summarize_concept(node_id_or_name, node.active_value if node else "")
        self._main_drag_state = {
            "kind": "concept",
            "id": node_id_or_name,
            "label": c_info["short_topic"],
        }
        self.tui.status_message = (
            f"✋ Dragging SQLite Concept '{c_info['short_topic']}' ({node_id_or_name}) — Click [⬇ Drop] on any Open Window in WINDOWS!"
        )
        self.refresh_panes()

    def action_drop_on_window(self, agent_id: str) -> None:
        """Drop the currently dragged/selected SQLite concept onto the target Open Agent Window."""
        drag = getattr(self, "_main_drag_state", None)
        cname = (drag.get("id") if drag and drag.get("kind") == "concept" else None) or self.tui.selected_node_id
        self._main_drag_state = None
        if not cname:
            nodes = self.tui.lake.list_concepts(include_tombstoned=False) if hasattr(self.tui.lake, "list_concepts") else []
            cname = nodes[0].canonical_name if nodes else ""
        if not cname:
            self.tui.status_message = "Select or drag a concept from LAKE / GRAPH first"
            self.refresh_panes()
            return
        self._run(
            "dnd",
            {"op": "lake_to_window", "node_id_or_name": cname, "agent_id": agent_id},
            lambda r: [
                f"palace$ dnd {cname} ──► {agent_id}",
                f"  injected '{r.get('short_topic', cname)}' into live window {agent_id}",
            ],
        )

    def action_drag_window_to_lake(self, agent_id: str) -> None:
        """Drag/save an open Agent Window's live topic summary into the Centralized SQLite Lake."""
        self._main_drag_state = None
        self._run(
            "dnd",
            {"op": "window_to_lake", "agent_id": agent_id},
            lambda r: [
                f"palace$ dnd {agent_id} ──► sqlite_lake ({r.get('node', '')})",
                f"  saved '{r.get('short_topic', '')}' into Centralized SQLite Lake",
            ],
        )

    def action_focus_nl_agent(self) -> None:
        try:
            self.query_one("#nl-agent-input", Input).focus()
        except Exception:
            pass

    def action_blur_nl_agent(self) -> None:
        self.set_focus(None)

    def action_select_node(self, node_id_or_name: str) -> None:
        """Select a node shape card and show its plain-English explanation in AUDIT without opening a raw form."""
        self.tui.selected_node_id = node_id_or_name
        self.tui.status_message = (
            f"Selected '{node_id_or_name}' — see plain-English explanation in AUDIT (or click [✎ Form] / type below)"
        )
        self.refresh_panes()

    def _apply_sort_order(self, order: Optional[str] = None) -> None:
        payload: Dict[str, Any] = {"order": order} if order is not None else {}
        fallback = order if order is not None else "pinned_recent"
        try:
            result = self.tui.execute_key_action("o", payload)
            new_order = result.get("graph_sort_order", fallback)
            lines = [f"palace$ order → {new_order}"]
        except Exception as exc:
            self.tui.status_message = f"Error: {exc}"
            self.tui.last_output = [f"palace$ o … failed: {exc}"]
            self.refresh_panes()
            return
        self.tui.last_output = lines
        if self.last_data is not None:
            self.last_data.graph_sort_order = self.tui.graph_sort_order
            self.last_data.status_message = self.tui.status_message
            self.last_data.last_output = list(self.tui.last_output)
            self._apply_dashboard_data(self.last_data, panes=("graph", "audit"))
        else:
            self.refresh_panes()

    def action_set_sort_order(self, order: str) -> None:
        """Set the GRAPH viewing order ('pinned_recent', 'recent', 'session', 'category', 'color')."""
        self._apply_sort_order(order)

    def action_cycle_sort_order(self) -> None:
        """Cycle the GRAPH viewing order."""
        self._apply_sort_order(None)

    def action_nl_edit_node(self, node_id_or_name: str) -> None:
        """Target a node for natural-language terminal agent editing in the bottom bar."""
        self.tui.selected_node_id = node_id_or_name
        self.tui.status_message = f"Terminal Agent targeting '{node_id_or_name}' — describe what to change and press Enter"
        self.refresh_panes()
        try:
            inp = self.query_one("#nl-agent-input", Input)
            inp.placeholder = (
                f'palace-agent ({node_id_or_name}) > Describe what to change in plain English and press Enter...'
            )
            inp.focus()
        except Exception:
            pass

    def action_toggle_theme(self) -> None:
        try:
            result = self.tui.execute_key_action("k", {})
            lines = [f"palace$ k → {result.get('theme_mode', 'dark').upper()} mode"]
        except Exception as exc:
            self.tui.status_message = f"Error: {exc}"
            self.tui.last_output = [f"palace$ k … failed: {exc}"]
            self.refresh_panes()
            return
        self.tui.last_output = lines
        if self.last_data is not None:
            self.last_data.theme_mode = self.tui.theme_mode
            self.last_data.status_message = self.tui.status_message
            self.last_data.last_output = list(self.tui.last_output)
            self.last_data.size = (self.size.width, self.size.height)
            self._sync_theme_class()
            self._apply_dashboard_data(self.last_data, layout=False)
        else:
            self.refresh_panes()

    def action_clear_filter(self) -> None:
        self.search_query = ""
        self.tui.selected_agent_id = None
        self.tui.status_message = "Cleared active filters"
        self.refresh_panes()

    def action_filter_concepts(self, query: str) -> None:
        self.search_query = query.strip()
        self.tui.status_message = f"Filter set to '{self.search_query}'" if self.search_query else "Filter cleared"
        self.refresh_panes()

    def action_filter_pinned(self) -> None:
        self.tui.status_message = "Showing pinned concepts at top of GRAPH"
        self.refresh_panes()

    def action_open_concept_crud(self, node_id_or_name: str) -> None:
        """Open the interactive Concept CRUD Inspector Modal for the clicked concept."""
        self.tui.selected_node_id = node_id_or_name

        def _done(res: Optional[Dict[str, Any]]) -> None:
            if not res:
                self.refresh_panes()
                return
            op = res.get("op")
            if op == "create":
                pl = res["payload"]
                self._run(
                    "c",
                    pl,
                    lambda r: [
                        f"palace$ c {pl['canonical_name']}",
                        f"  created {r['node']['node_id']} ({r['node']['category']})",
                    ],
                )
            elif op == "update":
                pl = res["payload"]
                self._run(
                    "u",
                    pl,
                    lambda r: [
                        f"palace$ u {r['node']['canonical_name']}",
                        f"  = {r['node']['active_value']}",
                    ],
                )
            elif op == "delete":
                target = res["node_id_or_name"]
                hard = bool(res.get("hard", False))
                self._run(
                    "d",
                    {"node_id_or_name": target, "hard": hard},
                    lambda r: [
                        f"palace$ d {target}{' --hard' if hard else ''}",
                        f"  deleted={r['deleted']} hard={r['hard']}",
                    ],
                )
            elif op == "pin_inject":
                target = res["node_id_or_name"]
                self._run(
                    "p",
                    {"node_id_or_name": target, "agent_id": self._worst_agent(), "query": target},
                    lambda r: [
                        f"palace$ p {target}",
                        f"  capsule {(r.get('capsule') or {}).get('capsule_tokens', 0):,} tok",
                    ],
                )
            elif op == "time_travel":
                as_of = res.get("as_of")
                self._run("t", {"as_of": as_of}, lambda r: [f"palace$ t {r['as_of']}"])
            elif op == "nl":
                instr = res.get("instruction", "")
                def_node = res.get("default_node_name", "")
                self._run(
                    "nl",
                    {"instruction": instr, "default_node_name": def_node},
                    lambda r: [
                        f"palace-agent ({def_node}) > {instr}",
                        f"  → {r.get('reply', 'Updated')}",
                    ],
                )

        self.push_screen(
            ConceptCrudScreen(
                self.tui,
                node_id_or_name=node_id_or_name,
                is_create=not bool(node_id_or_name),
                theme_mode=getattr(self.tui, "theme_mode", "dark"),
            ),
            _done,
        )

    def action_open_chat_log(self, node_id_or_name: str = "") -> None:
        """Open the scrollable Chat Log & Trajectory viewer anchored around a concept's source turn."""
        target = (node_id_or_name or getattr(self.tui, "selected_node_id", "") or "").strip()
        node = self.tui.lake.get_concept(target, include_tombstoned=True) if target else None
        aid = getattr(node, "source_agent_id", "") if node is not None else (getattr(self.tui, "selected_agent_id", "") or "")
        tid = 0
        vhint = getattr(node, "active_value", "") if node is not None else ""
        if node is not None and hasattr(self.tui.lake, "get_belief_history"):
            try:
                revs = list(self.tui.lake.get_belief_history(node.node_id))
                if revs:
                    aid = revs[-1].source_agent_id or aid
                    tid = int(getattr(revs[-1], "turn_id", 0) or 0)
                    vhint = revs[-1].value or vhint
            except Exception:
                pass
        self.push_screen(
            SessionChatScreen(
                self.tui,
                agent_id=aid,
                focus_turn_id=tid,
                focus_concept=getattr(node, "canonical_name", target) if node is not None else target,
                value_hint=vhint,
                theme_mode=getattr(self.tui, "theme_mode", "dark"),
            ),
            lambda _: self.refresh_panes(),
        )

    def action_quick_toggle_pin(self, node_id_or_name: str) -> None:
        existing = self.tui.lake.get_concept(node_id_or_name, include_tombstoned=True)
        new_pin = not bool(getattr(existing, "pinned", False)) if existing else True
        self._run(
            "p",
            {"node_id_or_name": node_id_or_name, "pinned": new_pin},
            lambda r: [f"palace$ pin {node_id_or_name} → pinned={new_pin}"],
        )

    def action_quick_delete_concept(self, node_id_or_name: str) -> None:
        self._run(
            "d",
            {"node_id_or_name": node_id_or_name, "hard": False},
            lambda r: [f"palace$ d {node_id_or_name}", f"  deleted={r['deleted']} hard=False"],
        )

    def action_manage_agent(self, agent_id: str = "") -> None:
        """Open the interactive AgentSession CRUD modal when clicking an agent in WINDOWS or LAKE."""
        if agent_id:
            self.tui.selected_agent_id = agent_id

        def _done(res: Optional[Dict[str, Any]]) -> None:
            if not res:
                self.refresh_panes()
                return
            op = res.get("op")
            if op == "upsert":
                pl = res["payload"]
                self._run(
                    "s",
                    {"op": "upsert", **pl},
                    lambda r: [f"palace$ session upsert {pl['agent_id']}"],
                )
            elif op == "compact":
                pl = res["payload"]
                self.tui.execute_key_action("s", {"op": "upsert", **pl})
                self._run(
                    "compact",
                    {"agent_id": pl["agent_id"], "query": "context compaction", "dispatch": True},
                    lambda r: _format_compact_audit_lines(pl["agent_id"], r),
                )
            elif op == "delete":
                aid = res["agent_id"]
                self._run(
                    "s",
                    {"op": "delete", "agent_id": aid},
                    lambda r: [f"palace$ session delete {aid} (deleted={r['deleted']})"],
                )

        self.push_screen(
            AgentCrudScreen(self.tui, agent_id=agent_id, theme_mode=getattr(self.tui, "theme_mode", "dark")),
            _done,
        )

    def action_compact_agent(self, agent_id: str) -> None:
        self.tui.selected_agent_id = agent_id
        self._run(
            "compact",
            {"agent_id": agent_id, "query": "compaction", "dispatch": True},
            lambda r: _format_compact_audit_lines(agent_id, r),
        )

    def action_open_crud_hub(self) -> None:
        def _done(res: Optional[Dict[str, Any]]) -> None:
            self.refresh_panes()
            if not res:
                return
            nxt = res.get("next")
            if nxt == "create_concept":
                self.action_open_concept_crud("")
            elif nxt == "edit_concept":
                self.action_open_concept_crud(res.get("name", ""))
            elif nxt == "edit_agent":
                self.action_manage_agent(res.get("agent_id", ""))

        self.push_screen(
            CrudHubScreen(self.tui, theme_mode=getattr(self.tui, "theme_mode", "dark")),
            _done,
        )

    # -------------------------------------------------------- standard hotkeys
    def action_create(self) -> None:
        def submit(v: Dict[str, str]) -> None:
            if not v.get("name"):
                self.tui.status_message = "Create needs a concept name"
                self.refresh_panes()
                return
            self._run(
                "c",
                {
                    "canonical_name": v["name"],
                    "category": v.get("category") or "architecture",
                    "value": v.get("value", ""),
                },
                lambda r: [
                    f"palace$ c {v['name']}",
                    f"  created {r['node']['node_id']} ({r['node']['category']})",
                ],
            )

        self._prompt(
            "[c] Create concept",
            [
                ("name", "Canonical name", ""),
                ("category", "Category", "architecture"),
                ("value", "Active belief value", ""),
            ],
            submit,
            hint="written as an operator_crud revision",
        )

    def action_read(self) -> None:
        def summarize(r: Dict[str, Any]) -> List[str]:
            node = r.get("node")
            if not node:
                return ["palace$ r … not found"]
            lines = [
                f"palace$ r {node['canonical_name']}",
                f"  = {node['active_value']}  (conf {node['confidence']:.2f})",
            ]
            for rev in r.get("history", [])[-3:]:
                state = "active" if rev.get("valid_to") is None else "superseded"
                lines.append(f"  {rev['provenance_type']:<15} {state:<10} {rev['value'][:48]}")
            return lines

        default_target = self.tui.selected_node_id or ""
        self._prompt(
            "[r] Read concept + belief history",
            [("target", "Concept id or name", default_target)],
            lambda v: self._run("r", {"node_id_or_name": v["target"]}, summarize),
        )

    def action_update(self) -> None:
        default_target = self.tui.selected_node_id or ""
        self._prompt(
            "[u] Update belief",
            [("target", "Concept id or name", default_target), ("value", "New belief value", "")],
            lambda v: self._run(
                "u",
                {"node_id_or_name": v["target"], "new_value": v["value"]},
                lambda r: [f"palace$ u {v['target']}", f"  = {r['node']['active_value']}"],
            ),
            hint="supersedes the active BeliefRevision (bitemporal history kept)",
        )

    def action_delete(self) -> None:
        def submit(v: Dict[str, str]) -> None:
            hard = v.get("hard", "").lower() in ("hard", "--hard", "yes", "y")
            self._run(
                "d",
                {"node_id_or_name": v["target"], "hard": hard},
                lambda r: [
                    f"palace$ d {v['target']}{' --hard' if hard else ''}",
                    f"  deleted={r['deleted']} hard={r['hard']}",
                ],
            )

        default_target = self.tui.selected_node_id or ""
        self._prompt(
            "[d] Delete concept",
            [
                ("target", "Concept id or name", default_target),
                ("hard", "Type 'hard' for a hard delete", ""),
            ],
            submit,
            hint="default is a soft tombstone (time-travel still sees it)",
        )

    def action_pin_inject(self) -> None:
        def summarize(r: Dict[str, Any]) -> List[str]:
            cap = r.get("capsule") or {}
            lines = [f"palace$ p {(r.get('node') or {}).get('canonical_name', '')}"]
            if cap:
                lines.append(
                    f"  capsule {cap.get('capsule_tokens', 0):,} tok → {cap.get('target_agent_id', '')}"
                )
            if r.get("sidecar_path"):
                lines.append(f"  sidecar {r['sidecar_path']} (queued for next turn)")
            return lines

        def submit(v: Dict[str, str]) -> None:
            payload: Dict[str, Any] = {
                "node_id_or_name": v.get("target") or None,
                "query": v.get("query", ""),
            }
            if v.get("agent"):
                payload["agent_id"] = v["agent"]
            self._run("p", payload, summarize)

        self._prompt(
            "[p] Pin & inject capsule",
            [
                ("target", "Concept to pin (blank = none)", ""),
                ("agent", "Target agent id", self._worst_agent()),
                ("query", "Task query", ""),
            ],
            submit,
            hint="builds context_inject_capsule within the agent's adaptive budget",
        )

    def action_list_all(self) -> None:
        try:
            self.tui.handle_command("l")
            title, report = build_inventory_report(self.tui)
        except Exception as exc:
            self.tui.status_message = f"Error: {exc}"
            self.refresh_panes()
            return
        self.refresh_panes()
        self.push_screen(
            InventoryScreen(title, report, theme_mode=getattr(self.tui, "theme_mode", "dark"))
        )

    def action_ask(self) -> None:
        def submit(v: Dict[str, str]) -> None:
            message = v.get("message", "").strip()
            if not message:
                self.tui.status_message = "Ask needs a message"
                self.refresh_panes()
                return
            try:
                self.tui.handle_command(f"a {message}")
                self.tui.last_output = []
            except Exception as exc:
                self.tui.status_message = f"Error: {exc}"
            self.refresh_panes()
            self.query_one("#pane-audit", VerticalScroll).scroll_end(animate=False)

        self._prompt(
            "[a] Ask the palace",
            [("message", "Message", "")],
            submit,
            hint="questions query the lake · 'remember X is Y' / 'forget X' edit it · answers land in AUDIT",
        )

    def action_models(self) -> None:
        self.tui.status_message = "Syncing live agent windows…"
        self.tui.last_output = ["palace$ m", "  syncing live agent windows…"]
        self.refresh_panes()
        self._schedule_background_sync(explicit=True)

    def action_time_travel(self) -> None:
        def submit(v: Dict[str, str]) -> None:
            raw = v.get("as_of", "")
            try:
                as_of = float(raw) if raw else None
            except ValueError:
                self.tui.status_message = f"Error: not a unix timestamp: {raw!r}"
                self.refresh_panes()
                return
            self._run(
                "t",
                {"as_of": as_of},
                lambda r: [f"palace$ t {r['as_of'] if r['as_of'] is not None else 'LIVE'}"],
            )

        current = "" if self.tui.as_of is None else str(self.tui.as_of)
        self._prompt(
            "[t] Time-travel",
            [("as_of", "Unix timestamp (blank = LIVE)", current)],
            submit,
            hint="ContextLake.snapshot(as_of) · same as `context-palace time-travel --as-of`",
        )


def run_textual_tui(
    tui: Any,
    search_query: str = "",
    theme_mode: Optional[str] = None,
    idle_screensaver_seconds: float = 0.0,
    screensaver_color_mode: str = "auto",
    initial_screen: str = "blocks",
) -> None:
    ContextPalaceApp(
        tui,
        search_query=search_query,
        theme_mode=theme_mode,
        idle_screensaver_seconds=idle_screensaver_seconds,
        screensaver_color_mode=screensaver_color_mode,
        initial_screen=initial_screen,
    ).run()
