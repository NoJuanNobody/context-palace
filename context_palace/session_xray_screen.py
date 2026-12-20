"""Session X-Ray modal: 3-column strata rail, disconnected Knowledge Pill wall, and click-to-read inspector."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from context_palace.blocks import (
    GLYPH,
    KIND_COLORS,
    CellGrid,
    _blend,
    _click_meta,
    _st,
    build_wells,
    estimate_tokens,
    fmt_tokens,
)
from context_palace.inspector import (
    InspectorContent,
    inspector_from_session_layer,
    inspector_scroll_max,
    render_inspector,
)
from context_palace.secrets import scrub_text
from context_palace.session_cache import SessionReportCache
from context_palace.session_xray import LAYER_ORDER, Layer, build_layers, layer_text, split_utilisation
from context_palace.tui_view import (
    DARK_BG,
    DARK_INK,
    DARK_INK_45,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_INK_45,
    get_theme,
)

try:
    from context_palace.inspector import inspector_from_pill
except ImportError:  # pragma: no cover - fallback only if inspector.py is pre-merge
    inspector_from_pill = None  # type: ignore[assignment]

try:
    from context_palace.xray_pills import (
        PILL_FILTER_MODES,
        KnowledgePill,
        build_all_xray_pills,
        build_stratum_pills,
        normalize_block_name,
        pill_tracking_counts,
        suggest_block_name,
        track_pill_as_block,
    )
    _HAS_XRAY_PILLS = True
except ImportError:  # pragma: no cover - fallback only if xray_pills.py is pre-merge
    _HAS_XRAY_PILLS = False
    PILL_FILTER_MODES: Tuple[str, ...] = ("all", "tracked", "ephemeral")  # type: ignore[no-redef]

try:
    from context_palace.xray_pill_view import (
        PillWallLayout,
        layout_pill_wall,
        navigate_pill_wall,
        render_pill_wall,
    )
    _HAS_XRAY_PILL_VIEW = True
except ImportError:  # pragma: no cover - fallback only if xray_pill_view.py is pre-merge
    _HAS_XRAY_PILL_VIEW = False


KINDS_CYCLE: Tuple[str, ...] = ("belief", "idea", "decision", "fact", "conflict")
_KIND_TO_CATEGORY: Dict[str, str] = {
    "belief": "constraint",
    "idea": "task",
    "decision": "decision",
    "fact": "architecture",
    "conflict": "constraint",
}


# --------------------------------------------------------------------------- pre-merge fallbacks
if not _HAS_XRAY_PILLS:  # pragma: no cover - exercised only before sibling branches merge
    @dataclass
    class KnowledgePill:  # type: ignore[no-redef]
        pill_id: str
        stratum: str
        group: str
        kind: str
        title: str
        summary: str
        content: str
        what_it_is: str
        tokens: int
        origin: str
        suggested_slug: str
        tracked_node_id: Optional[str] = None
        tracked_name: Optional[str] = None
        pinned: bool = False
        turn_id: Optional[int] = None
        fidelity: str = "full"
        source_meta: Dict[str, Any] = field(default_factory=dict)

        @property
        def tracked(self) -> bool:
            return bool(self.tracked_node_id or self.tracked_name)

    def normalize_block_name(  # type: ignore[no-redef]
        raw_name: str,
        max_words: int = 12,
        max_chars: int = 120,
        allow_spaces: bool = True,
    ) -> str:
        clean = scrub_text(str(raw_name or "")).strip()
        words = [w for w in re.split(r"\s+", clean) if w][:max_words]
        joined = (" " if allow_spaces else "_").join(words)
        return joined[:max_chars].strip(" _")

    def suggest_block_name(  # type: ignore[no-redef]
        text: str,
        fallback: str = "knowledge_pill",
        max_words: int = 10,
        as_slug: bool = False,
    ) -> str:
        clean = scrub_text(str(text or ""))
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_.-]*", clean)[:max_words]
        if not words:
            return fallback
        return ("_" if as_slug else " ").join(words)[:120]

    def build_stratum_pills(  # type: ignore[no-redef]
        report: Optional[Dict[str, Any]],
        stratum: str,
        lake: Any = None,
        well: Any = None,
    ) -> List[KnowledgePill]:
        if not report:
            return []
        tc = report.get("transcript_context") or {}
        pc = report.get("palace_context") or {}
        pills: List[KnowledgePill] = []
        nodes_by_name: Dict[str, Any] = {}
        if lake is not None and hasattr(lake, "list_concepts"):
            for n in lake.list_concepts(include_tombstoned=False):
                nodes_by_name[n.canonical_name.lower()] = n

        def _attach(p: KnowledgePill, candidate: str) -> KnowledgePill:
            match = nodes_by_name.get(candidate.lower())
            if match is not None:
                p.tracked_node_id = match.node_id
                p.tracked_name = match.canonical_name
                p.pinned = bool(getattr(match, "pinned", False))
            return p

        if stratum == "capsule":
            for idx, inj in enumerate(pc.get("injected_concepts") or []):
                nm = str(inj.get("name") or f"capsule_{idx}")
                val = str(inj.get("summary") or nm)
                pills.append(
                    _attach(
                        KnowledgePill(
                            pill_id=f"capsule:inj:{idx}",
                            stratum="capsule",
                            group="WINDOW CAPSULE BLOCKS",
                            kind="decision" if inj.get("category") == "decision" else "belief",
                            title=nm,
                            summary=f"{inj.get('fidelity', 'full')} · {estimate_tokens(val)}t",
                            content=val,
                            what_it_is="Context block injected into this window.",
                            tokens=estimate_tokens(val),
                            origin="palace_context · injected",
                            suggested_slug=nm,
                            fidelity=str(inj.get("fidelity") or "full"),
                        ),
                        nm,
                    )
                )
        elif stratum == "checkpoint":
            for idx, cp in enumerate(tc.get("compaction_summaries") or []):
                txt = str(cp.get("summary") or "")
                low = txt.lower()
                if "continuing work on the task" in low or "lost access to the full conversation history" in low:
                    pills.append(
                        KnowledgePill(
                            pill_id=f"checkpoint:frame:{idx}",
                            stratum="checkpoint",
                            group="RESUMPTION FRAME & USER REQUESTS",
                            kind="idea",
                            title="Compaction Resumption Frame",
                            summary=f"idea · {estimate_tokens(txt)}t",
                            content=txt,
                            what_it_is="Compaction resumption framing directive.",
                            tokens=estimate_tokens(txt),
                            origin=f"checkpoint · step {cp.get('step_index', 0)}",
                            suggested_slug="Continuing work on task after losing full conversation history summary",
                        )
                    )
                else:
                    pills.append(
                        KnowledgePill(
                            pill_id=f"checkpoint:sum:{idx}",
                            stratum="checkpoint",
                            group="TASK OVERVIEW & COMPLETED FIXES",
                            kind="fact",
                            title=suggest_block_name(txt, fallback="Checkpoint Summary", max_words=8),
                            summary=f"fact · {estimate_tokens(txt)}t",
                            content=txt,
                            what_it_is="Compaction summary kept by the harness.",
                            tokens=estimate_tokens(txt),
                            origin=f"checkpoint · step {cp.get('step_index', 0)}",
                            suggested_slug=suggest_block_name(txt, max_words=10),
                        )
                    )
        elif stratum == "rules":
            for idx, rf in enumerate(report.get("instruction_files") or []):
                path = str(rf.get("path") or rf.get("name") or f"rule_{idx}")
                txt = layer_text(report, "rules")
                pills.append(
                    KnowledgePill(
                        pill_id=f"rules:file:{idx}",
                        stratum="rules",
                        group=str(rf.get("name") or path),
                        kind="belief",
                        title=str(rf.get("name") or path),
                        summary=f"belief · {int(rf.get('est_tokens') or 1)}t",
                        content=txt,
                        what_it_is="Instruction file loaded into the window.",
                        tokens=max(1, int(rf.get("est_tokens") or 1)),
                        origin=path,
                        suggested_slug=suggest_block_name(str(rf.get("name") or path), max_words=10),
                    )
                )
        elif stratum == "files":
            for idx, ft in enumerate(tc.get("files_touched") or []):
                path = str(ft.get("path") or f"file_{idx}")
                pills.append(
                    KnowledgePill(
                        pill_id=f"files:file:{idx}",
                        stratum="files",
                        group="HOT FILES TOUCHED IN WINDOW",
                        kind="fact",
                        title=path,
                        summary=f"fact · {ft.get('references', 1)}x",
                        content=path,
                        what_it_is="File touched in the session.",
                        tokens=estimate_tokens(path),
                        origin=path,
                        suggested_slug=suggest_block_name(path, max_words=10),
                    )
                )
        elif stratum == "turns":
            for idx, t in enumerate(report.get("turns") or []):
                tid = int(t.get("turn_id") or idx)
                role = str(t.get("role") or "user").upper()
                body = str(t.get("content") or "")
                pills.append(
                    KnowledgePill(
                        pill_id=f"turns:{tid}:{idx}",
                        stratum="turns",
                        group="LIVE CONVERSATION TURNS",
                        kind="idea" if role == "USER" else "fact",
                        title=f"T{tid} {role}: {suggest_block_name(body, fallback='turn', max_words=8)}",
                        summary=f"{role.lower()} · {estimate_tokens(body)}t",
                        content=body,
                        what_it_is="Live conversation turn.",
                        tokens=estimate_tokens(body),
                        origin=f"turn {tid}",
                        suggested_slug=suggest_block_name(body, max_words=10),
                        turn_id=tid,
                    )
                )
        return pills

    def build_all_xray_pills(  # type: ignore[no-redef]
        report: Optional[Dict[str, Any]],
        lake: Any = None,
        well: Any = None,
    ) -> Dict[str, List[KnowledgePill]]:
        return {k: build_stratum_pills(report, k, lake=lake, well=well) for k in LAYER_ORDER}

    def pill_tracking_counts(  # type: ignore[no-redef]
        pills_by_stratum: Mapping[str, Sequence[KnowledgePill]],
    ) -> Dict[str, Tuple[int, int]]:
        return {
            s: (sum(1 for p in ps if p.tracked), len(ps))
            for s, ps in pills_by_stratum.items()
        }

    def track_pill_as_block(  # type: ignore[no-redef]
        lake: Any,
        pill: KnowledgePill,
        *,
        kind_override: Optional[str] = None,
        custom_name: Optional[str] = None,
        pin: bool = False,
        agent_id: str = "operator",
    ) -> Any:
        kind = (kind_override or pill.kind or "fact").strip().lower()
        if kind not in _KIND_TO_CATEGORY:
            kind = "fact"
        cat = _KIND_TO_CATEGORY[kind]
        bname = normalize_block_name(
            custom_name or pill.tracked_name or pill.suggested_slug or pill.title,
            max_words=12,
            max_chars=120,
            allow_spaces=True,
        )
        val = scrub_text(pill.content or pill.title or bname)
        summ = scrub_text(f"{pill.title} · {pill.origin}")
        existing = lake.get_concept(pill.tracked_node_id) if pill.tracked_node_id else lake.get_concept(bname)
        if existing is not None:
            node = lake.update_concept(
                existing.node_id,
                val,
                summary=summ,
                source_agent_id=agent_id,
                provenance_type="operator_crud",
                turn_id=int(pill.turn_id or 0),
                pinned=True if pin else bool(existing.pinned),
                category=cat,
                canonical_name=bname,
            )
        else:
            node = lake.create_concept(
                canonical_name=bname,
                category=cat,
                value=val,
                summary=summ,
                source_agent_id=agent_id,
                provenance_type="operator_crud",
                turn_id=int(pill.turn_id or 0),
                pinned=bool(pin),
            )
        pill.tracked_node_id = node.node_id
        pill.tracked_name = node.canonical_name
        pill.pinned = bool(node.pinned)
        pill.kind = kind
        return node


if not _HAS_XRAY_PILL_VIEW:  # pragma: no cover - exercised only before sibling branches merge
    @dataclass
    class PlacedPill:  # type: ignore[no-redef]
        pill: Any
        group_title: str
        x: int
        y: int
        w: int
        h: int
        row_idx: int
        col_idx: int

    @dataclass
    class PillWallLayout:  # type: ignore[no-redef]
        placed: List[PlacedPill]
        groups: List[Tuple[str, int]]
        total_height: int
        width: int

    def layout_pill_wall(  # type: ignore[no-redef]
        pills: Sequence[Any],
        width: int,
        *,
        filter_mode: str = "all",
    ) -> PillWallLayout:
        w = max(12, int(width))
        groups_map: Dict[str, List[Any]] = {}
        for p in pills:
            trk = bool(getattr(p, "tracked", False))
            if filter_mode == "tracked" and not trk:
                continue
            if filter_mode == "ephemeral" and trk:
                continue
            groups_map.setdefault(str(getattr(p, "group", "PILLS")), []).append(p)
        placed: List[PlacedPill] = []
        groups: List[Tuple[str, int]] = []
        y = 0
        row_idx = 0
        for gtitle, gpills in groups_map.items():
            groups.append((gtitle, y))
            y += 2
            x = 0
            col_idx = 0
            pw = max(24, min(w, (w - 1) // 2 if w >= 54 else w))
            for p in gpills:
                if x > 0 and x + pw > w:
                    row_idx += 1
                    y += 3
                    x = 0
                    col_idx = 0
                placed.append(PlacedPill(p, gtitle, x, y, min(pw, w), 2, row_idx, col_idx))
                x += pw + 1
                col_idx += 1
            row_idx += 1
            y += 3
        return PillWallLayout(placed=placed, groups=groups, total_height=max(0, y - 1), width=w)

    def navigate_pill_wall(  # type: ignore[no-redef]
        layout: PillWallLayout,
        current_pill_id: Optional[str],
        direction: str,
    ) -> Optional[str]:
        if not layout.placed:
            return None
        cur_idx = next(
            (i for i, pp in enumerate(layout.placed) if getattr(pp.pill, "pill_id", None) == current_pill_id),
            0,
        )
        cur = layout.placed[cur_idx]
        if direction == "left":
            return getattr(layout.placed[max(0, cur_idx - 1)].pill, "pill_id", None)
        if direction == "right":
            return getattr(layout.placed[min(len(layout.placed) - 1, cur_idx + 1)].pill, "pill_id", None)
        if direction in ("up", "down"):
            target_row = cur.row_idx + (-1 if direction == "up" else 1)
            cands = [pp for pp in layout.placed if pp.row_idx == target_row]
            if not cands:
                return getattr(cur.pill, "pill_id", None)
            best = min(cands, key=lambda pp: abs(pp.x - cur.x))
            return getattr(best.pill, "pill_id", None)
        return getattr(cur.pill, "pill_id", None)

    def render_pill_wall(  # type: ignore[no-redef]
        layout: PillWallLayout,
        *,
        selected_pill_id: Optional[str],
        width: int,
        height: int,
        scroll: int = 0,
        mode: str = "dark",
        bg: str = "#0d1210",
        ink: str = "#d8e6df",
        ink45: str = "#7a9086",
        ink16: str = "#232e29",
        header_title: str = "",
    ) -> Tuple[Text, int]:
        w, h = max(12, width), max(3, height)
        g = CellGrid(w, h, Style(color=ink, bgcolor=bg))
        g.fill(0, 0, w, h, _st(ink, bg))
        top = 0
        if header_title:
            g.put(0, 0, header_title[:w], _st(ink, bg, True))
            top = 2 if h >= 5 else 1
        for pp in layout.placed:
            vy = top + pp.y - scroll
            if top <= vy < h:
                pid = str(getattr(pp.pill, "pill_id", ""))
                kind = str(getattr(pp.pill, "kind", "fact"))
                pal = KIND_COLORS[mode].get(kind, KIND_COLORS[mode]["fact"])
                sel = pid == selected_pill_id
                trk = bool(getattr(pp.pill, "tracked", False))
                bgc, fgc = (ink, bg) if sel else ((pal[0], pal[1]) if trk else (pal[2], pal[3]))
                meta = _click_meta("select_pill", pid)
                g.fill(pp.x, vy, pp.w, min(pp.h, h - vy), _st(fgc, bgc, meta=meta))
                title = str(getattr(pp.pill, "tracked_name", None) or getattr(pp.pill, "title", ""))
                g.put(pp.x + 1, vy, GLYPH.get(kind, "■"), _st(fgc, bgc, True, meta))
                g.put(pp.x + 3, vy, title[: max(1, pp.w - 6)], _st(fgc, bgc, sel or trk, meta))
                g.put(pp.x + pp.w - 2, vy, "●" if trk else "○", _st(fgc, bgc, True, meta))
        return g.to_text(), scroll


def _fallback_inspector_from_pill(
    pill: Any,
    *,
    custom_name: Optional[str] = None,
    kind_override: Optional[str] = None,
) -> InspectorContent:
    kind = kind_override or getattr(pill, "kind", None) or "fact"
    if kind not in KIND_COLORS["dark"]:
        kind = "fact"
    tracked = bool(getattr(pill, "tracked", False))
    pinned = bool(getattr(pill, "pinned", False))
    badges = (["● TRACKED"] + (["● PINNED"] if pinned else [])) if tracked else ["○ EPHEMERAL"]
    title = custom_name or getattr(pill, "tracked_name", None) or getattr(pill, "title", "")
    bname = custom_name or getattr(pill, "tracked_name", None) or getattr(pill, "suggested_slug", "")
    tokens = int(getattr(pill, "tokens", 1) or 1)
    origin = getattr(pill, "origin", "") or ""
    return InspectorContent(
        kind=kind,
        key=str(getattr(pill, "pill_id", title)),
        title=title,
        subtitle=f"{kind} · ~{fmt_tokens(tokens)} tok · {origin}",
        glyph=GLYPH.get(kind, "■"),
        kind_color_key=kind,
        badges=badges,
        body=getattr(pill, "content", "") or "",
        sections=[
            ("what this pill is", getattr(pill, "what_it_is", "") or ""),
            ("block name & provenance", f"name: {bname}\norigin: {origin}"),
        ],
        hint="[space] track ● · [n] name (~10w) · [p] pin · [w] raw",
        quote=False,
        body_limit=400,
        section_limit=6,
    )


def _pill_to_inspector(
    pill: Any,
    *,
    custom_name: Optional[str] = None,
    kind_override: Optional[str] = None,
) -> InspectorContent:
    if inspector_from_pill is not None:
        return inspector_from_pill(pill, custom_name=custom_name, kind_override=kind_override)
    return _fallback_inspector_from_pill(pill, custom_name=custom_name, kind_override=kind_override)


def _click(action: str, *args: Any) -> Style:
    return Style(meta={"@click": (f"screen.{action}", tuple(args)) if args else f"screen.{action}"})


class SessionXRayScreen(ModalScreen[Optional[str]]):
    """
    3-column Session Context X-Ray modal:
    Strata rail (`#xray-layers`) + spatial Knowledge Pill wall (`#xray-pills`) + inspector (`#xray-detail`),
    plus an inline ~10-word block naming input (`#xray-name-input`).
    """

    ALLOW_SELECT = False

    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("q", "close_modal", "Close", show=False),
        Binding("1", "pick_layer('capsule')", show=False),
        Binding("2", "pick_layer('checkpoint')", show=False),
        Binding("3", "pick_layer('rules')", show=False),
        Binding("4", "pick_layer('files')", show=False),
        Binding("5", "pick_layer('turns')", show=False),
        Binding("left", "nav('left')", show=False),
        Binding("h", "nav('left')", show=False),
        Binding("right", "nav('right')", show=False),
        Binding("l", "nav('right')", show=False),
        Binding("up", "nav('up')", show=False),
        Binding("k", "nav('up')", show=False),
        Binding("down", "nav('down')", show=False),
        Binding("j", "nav('down')", show=False),
        Binding("pageup", "scroll(-8)", show=False),
        Binding("pagedown", "scroll(8)", show=False),
        Binding("w", "toggle_view", "Raw/Pills", show=False),
        Binding("f", "cycle_filter", "Filter", show=False),
        Binding("t", "cycle_kind", "Kind", show=False),
        Binding("n", "name_block", "Name block", show=False),
        Binding("space", "track_pill", "Track", show=False),
        Binding("b", "track_pill", "Track", show=False),
        Binding("p", "pin_pill", "Pin", show=False),
        Binding("r", "toggle_fidelity_or_raw", "Fidelity/Raw", show=False),
        Binding("o", "open_block", "Open block", show=False),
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
        width: 94%;
        height: 90%;
        max-width: 172;
        max-height: 48;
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
    #xray-layers {{ width: 30; height: 100%; }}
    #xray-pills {{ width: 1fr; height: 100%; }}
    #xray-detail {{ width: 35%; min-width: 36; max-width: 62; height: 100%; }}
    SessionXRayScreen.raw-mode #xray-pills {{ display: none; }}
    SessionXRayScreen.raw-mode #xray-detail {{ width: 1fr; max-width: 999; }}
    #xray-name-input {{
        display: none;
        height: 3;
        background: {DARK_BG};
        color: {DARK_INK};
        border: round {DARK_INK_45};
        padding: 0 1;
    }}
    SessionXRayScreen.theme-light #xray-name-input {{
        background: {LIGHT_BG};
        color: {LIGHT_INK};
        border: round {LIGHT_INK_45};
    }}
    SessionXRayScreen.naming-open #xray-name-input {{ display: block; }}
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
        initial_view_mode: str = "pills",
    ) -> None:
        super().__init__()
        self.tui = tui
        self.agent_id = agent_id
        self._cache = cache
        self._explicit_report = report is not None
        self.report: Optional[Dict[str, Any]] = report or (cache.peek(agent_id) if cache else None)
        self.layer_key = initial_layer if initial_layer in LAYER_ORDER else "capsule"
        self._view_mode: str = initial_view_mode if initial_view_mode in ("pills", "raw") else "pills"
        self._filter_mode: str = "all"
        self._pills_by_stratum: Dict[str, List[KnowledgePill]] = {}
        self._selected_pill_id: Optional[str] = None
        self._last_layout: Optional[PillWallLayout] = None
        self._pills_version: int = 0
        self._layout_cache_key: Optional[Tuple[str, str, int, int]] = None
        self._chrome_painted: bool = False
        self._pill_hdr_meta: Optional[Tuple[str, int, str, int, int]] = None
        self._wall_scroll = 0
        self._detail_scroll = 0
        self._scroll = 0
        self._kind_override: Optional[str] = None
        self._custom_block_name: Optional[str] = None
        self._naming_open: bool = False
        self._status_note: str = ""
        self._mutated: bool = False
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
                yield Static(id="xray-pills")
                yield Static(id="xray-detail")
            yield Input(
                value="",
                placeholder="Block name (~10 words, up to 120 chars) · Enter save & track · Esc cancel",
                max_length=120,
                disabled=True,
                id="xray-name-input",
            )
            yield Static(id="xray-footer")

    def on_mount(self) -> None:
        self.set_class(self.theme_name == "light", "theme-light")
        self.set_class(self._view_mode == "raw", "raw-mode")
        self.set_class(self._naming_open, "naming-open")
        inp = self.query_one("#xray-name-input", Input)
        inp.can_focus = self._naming_open
        inp.disabled = not self._naming_open
        for wid in ("#xray-header", "#xray-layers", "#xray-pills", "#xray-detail", "#xray-footer"):
            self.query_one(wid).auto_links = False  # @click layers/pills must not render as underlined links
        if self.report is not None:
            self._rebuild_pills()
        if self._cache is None and getattr(self.tui, "lake", None) is not None:
            self._cache = SessionReportCache(lambda: self.tui.lake, post=self.app.call_from_thread)
        if not self._explicit_report and self._cache is not None:
            self._cache.request(self.agent_id, self._ready, force=True, turn_limit=40)
        else:
            self._loading = False
        self.call_after_refresh(self._paint)

    def on_resize(self, event: Any) -> None:
        self._chrome_painted = False
        self.call_after_refresh(self._paint)

    def _ready(self, report: Dict[str, Any]) -> None:
        self.report = report
        self._loading = False
        self._rebuild_pills()
        if self.is_mounted:
            self._paint()

    # ------------------------------------------------------------------ pill state
    def _current_well(self) -> Any:
        lake = getattr(self.tui, "lake", None)
        if lake is None or not hasattr(lake, "get_agent_session"):
            return None
        try:
            sess = lake.get_agent_session(self.agent_id)
        except Exception:
            return None
        if sess is None:
            return None
        wells = build_wells([sess])
        return wells[0] if wells else None

    def _rebuild_pills(self) -> None:
        self._pills_version += 1
        if self.report is None:
            self._pills_by_stratum = {k: [] for k in LAYER_ORDER}
            self._selected_pill_id = None
            return
        lake = getattr(self.tui, "lake", None)
        well = self._current_well()
        self._pills_by_stratum = build_all_xray_pills(self.report, lake=lake, well=well)
        self._ensure_selected_pill()

    def _visible_pills(self, stratum: Optional[str] = None) -> List[KnowledgePill]:
        key = stratum or self.layer_key
        pills = self._pills_by_stratum.get(key, [])
        if self._filter_mode == "tracked":
            return [p for p in pills if p.tracked]
        if self._filter_mode == "ephemeral":
            return [p for p in pills if not p.tracked]
        return list(pills)

    def _ensure_selected_pill(self) -> None:
        vis = self._visible_pills()
        if not vis:
            self._selected_pill_id = None
            return
        if self._selected_pill_id and any(p.pill_id == self._selected_pill_id for p in vis):
            return
        self._selected_pill_id = vis[0].pill_id

    def _selected_pill(self) -> Optional[KnowledgePill]:
        if not self._selected_pill_id:
            return None
        for p in self._pills_by_stratum.get(self.layer_key, []):
            if p.pill_id == self._selected_pill_id:
                return p
        for plist in self._pills_by_stratum.values():
            for p in plist:
                if p.pill_id == self._selected_pill_id:
                    return p
        return None

    def _find_pill_and_stratum(self, pill_id: str) -> Tuple[Optional[KnowledgePill], Optional[str]]:
        for stratum in LAYER_ORDER:
            for p in self._pills_by_stratum.get(stratum, []):
                if p.pill_id == pill_id:
                    return p, stratum
        return None, None

    def _select_pill_id(self, pill_id: Optional[str]) -> None:
        if pill_id != self._selected_pill_id:
            self._selected_pill_id = pill_id
            self._detail_scroll = 0
            self._scroll = 0
            self._kind_override = None
            self._custom_block_name = None

    def _invalidate_caches(self) -> None:
        if self._cache is not None:
            try:
                self._cache.invalidate(self.agent_id)
            except Exception:
                pass
        app = getattr(self, "app", None)
        if app is not None:
            for scr in getattr(app, "screen_stack", ()):
                if scr is not self and hasattr(scr, "_xray_cache"):
                    try:
                        scr._xray_cache.invalidate(self.agent_id)
                    except Exception:
                        pass

    def _ensure_layout(self) -> PillWallLayout:
        pw = 72
        if self.is_mounted:
            try:
                pw = max(24, self.query_one("#xray-pills", Static).size.width or 72)
            except Exception:
                pw = 72
        key = (self.layer_key, self._filter_mode, pw, self._pills_version)
        if self._last_layout is not None and self._layout_cache_key == key:
            return self._last_layout
        layout = layout_pill_wall(
            self._pills_by_stratum.get(self.layer_key, []),
            pw,
            filter_mode=self._filter_mode,
        )
        self._last_layout = layout
        self._layout_cache_key = key
        return layout

    # ------------------------------------------------------------------ render
    def layer_list(self) -> List[Layer]:
        return build_layers(self.report) if self.report else []

    def _current(self) -> Optional[Layer]:
        return next((l for l in self.layer_list() if l.key == self.layer_key), None)

    def _paint_pills_and_detail(self) -> None:
        if not self.is_mounted or self.report is None or self._view_mode != "pills":
            self._paint()
            return
        th = get_theme(self.theme_name)
        mode = self.theme_name
        pills_w = self.query_one("#xray-pills", Static)
        detail = self.query_one("#xray-detail", Static)

        pw = max(24, pills_w.size.width or 72)
        ph = max(6, pills_w.size.height or 28)
        layout = self._ensure_layout()

        if (
            self._pill_hdr_meta is not None
            and self._pill_hdr_meta[0] == self.layer_key
            and self._pill_hdr_meta[1] == self._pills_version
        ):
            _, _, lbl, trk, tot = self._pill_hdr_meta
        else:
            layer_pills = self._pills_by_stratum.get(self.layer_key, [])
            trk = sum(1 for p in layer_pills if p.tracked)
            tot = len(layer_pills)
            cur = self._current()
            lbl = cur.label.upper() if cur else self.layer_key.upper()
            self._pill_hdr_meta = (self.layer_key, self._pills_version, lbl, trk, tot)

        hdr = f"{lbl} PILLS  {trk}/{tot} ● tracked  [{self._filter_mode}]"
        wall_text, eff_scroll = render_pill_wall(
            layout,
            selected_pill_id=self._selected_pill_id,
            width=pw,
            height=ph,
            scroll=self._wall_scroll,
            mode=mode,
            bg=th.bg,
            ink=th.ink,
            ink45=th.ink_45,
            ink16=th.ink_16,
            header_title=hdr,
        )
        self._wall_scroll = eff_scroll
        pills_w.update(wall_text)

        dw, dh = max(20, detail.size.width or 48), max(8, detail.size.height or 24)
        selected_pill = self._selected_pill()
        if selected_pill is not None:
            c = _pill_to_inspector(
                selected_pill,
                custom_name=self._custom_block_name,
                kind_override=self._kind_override,
            )
            self._detail_scroll = max(0, min(self._detail_scroll, inspector_scroll_max(c, dw, dh)))
            self._scroll = self._detail_scroll
            detail.update(
                render_inspector(c, dw, dh, mode, th.bg, th.ink, th.ink_45, th.ink_16, scroll=self._detail_scroll)
            )
        else:
            cur = self._current()
            if cur is not None:
                c = inspector_from_session_layer(self.report, cur)
                self._detail_scroll = max(0, min(self._detail_scroll, inspector_scroll_max(c, dw, dh)))
                self._scroll = self._detail_scroll
                detail.update(
                    render_inspector(c, dw, dh, mode, th.bg, th.ink, th.ink_45, th.ink_16, scroll=self._detail_scroll)
                )

    def _paint(self, scoped_pill_nav: bool = False) -> None:
        if not self.is_mounted:
            return
        if scoped_pill_nav and self._chrome_painted and self._view_mode == "pills" and self.report is not None:
            self._paint_pills_and_detail()
            return
        self.set_class(self._view_mode == "raw", "raw-mode")
        self.set_class(self._naming_open, "naming-open")

        th = get_theme(self.theme_name)
        mode = self.theme_name
        header = self.query_one("#xray-header", Static)
        lay_w = self.query_one("#xray-layers", Static)
        pills_w = self.query_one("#xray-pills", Static)
        detail = self.query_one("#xray-detail", Static)
        footer = self.query_one("#xray-footer", Static)

        nav_hint = (
            "1-5 strata · ←→↑↓ pill · space track · n name (~10w) · p pin · t kind · f filter · w raw · o block · ⏎ chat · esc"
        )
        if self._status_note:
            footer.update(Text.assemble((self._status_note, th.s_strong), ("  ·  " + nav_hint, th.s_45)))
        else:
            footer.update(Text(nav_hint, style=th.s_45))

        if self.report is None:
            self._chrome_painted = False
            header.update(Text(f"SESSION X-RAY · {self.agent_id}", style=th.s_strong))
            detail.update(Text("loading session context…", style=th.s_45))
            lay_w.update(Text(""))
            pills_w.update(Text(""))
            return

        if not self._pills_by_stratum:
            self._rebuild_pills()
        self._ensure_selected_pill()

        counts = pill_tracking_counts(self._pills_by_stratum)
        total_tracked = sum(c[0] for c in counts.values())
        total_pills = sum(c[1] for c in counts.values())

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
        t.append(f"  {total_tracked}/{total_pills} ● tracked", style=th.s_strong)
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
            bar.append("█" * n, style=Style(color=_layer_color(mode, th, i)) + _click("select_layer", l.key))
        bar.append("░" * max(0, total_cells - cells_used), style=th.s_28)
        subline = Text(
            f"strata fill {used_frac * 100:.1f}% of window  ·  [w] view: {self._view_mode}  ·  [f] filter: {self._filter_mode}",
            style=th.s_45,
        )
        header.update(Text.assemble(t, "\n", bar, "\n", subline))

        # Keep EXACTLY 2 rows per stratum (rows 0..9) so coordinate clicks on #xray-layers stay deterministic.
        lt = Text(no_wrap=True)
        for i, l in enumerate(layers):
            sel = l.key == self.layer_key
            trk, tot = counts.get(l.key, (0, 0))
            line = Text(no_wrap=True, overflow="ellipsis")
            style = _click("select_layer", l.key)
            mark = "▌" if sel else " "
            line.append(mark, style=Style(color=_layer_color(mode, th, i)) + style)
            body = f" {i + 1} {l.label:<10}{fmt_tokens(l.tokens):>6} "
            line.append(body, style=Style.parse(th.s_strong if sel else (th.s_ink if l.present else th.s_45)) + style)
            if i:
                lt.append("\n")
            lt.append_text(line)
            lt.append("\n")
            meta_line = f"   {tot}p ({trk}●) · {l.summary}"[:29]
            lt.append_text(Text(meta_line, style=Style.parse(th.s_45) + style))
        lt.append("\n\n")
        lt.append_text(Text(" ● tracked   ○ ephemeral", style=th.s_60))
        lt.append("\n")
        lt.append_text(Text(f" mode: {self._view_mode} · filter: {self._filter_mode}", style=th.s_45))
        lay_w.update(lt)

        cur = self._current()
        if self._view_mode == "pills":
            pw = max(24, pills_w.size.width or 72)
            ph = max(6, pills_w.size.height or 28)
            layout = self._ensure_layout()
            trk, tot = counts.get(self.layer_key, (0, 0))
            lbl = cur.label.upper() if cur else self.layer_key.upper()
            self._pill_hdr_meta = (self.layer_key, self._pills_version, lbl, trk, tot)
            hdr = f"{lbl} PILLS  {trk}/{tot} ● tracked  [{self._filter_mode}]"
            wall_text, eff_scroll = render_pill_wall(
                layout,
                selected_pill_id=self._selected_pill_id,
                width=pw,
                height=ph,
                scroll=self._wall_scroll,
                mode=mode,
                bg=th.bg,
                ink=th.ink,
                ink45=th.ink_45,
                ink16=th.ink_16,
                header_title=hdr,
            )
            self._wall_scroll = eff_scroll
            pills_w.update(wall_text)
        else:
            self._last_layout = None
            self._layout_cache_key = None

        dw, dh = max(20, detail.size.width or 48), max(8, detail.size.height or 24)
        selected_pill = self._selected_pill()
        if self._view_mode == "pills" and selected_pill is not None:
            c = _pill_to_inspector(
                selected_pill,
                custom_name=self._custom_block_name,
                kind_override=self._kind_override,
            )
            self._detail_scroll = max(0, min(self._detail_scroll, inspector_scroll_max(c, dw, dh)))
            self._scroll = self._detail_scroll
            detail.update(
                render_inspector(c, dw, dh, mode, th.bg, th.ink, th.ink_45, th.ink_16, scroll=self._detail_scroll)
            )
        elif cur is not None:
            c = inspector_from_session_layer(self.report, cur)
            self._detail_scroll = max(0, min(self._detail_scroll, inspector_scroll_max(c, dw, dh)))
            self._scroll = self._detail_scroll
            detail.update(
                render_inspector(c, dw, dh, mode, th.bg, th.ink, th.ink_45, th.ink_16, scroll=self._detail_scroll)
            )
        self._chrome_painted = True

    # ------------------------------------------------------------------ actions
    def action_pick_layer(self, key: str) -> None:
        self.action_select_layer(key)

    def action_select_layer(self, key: str) -> None:
        if key in LAYER_ORDER:
            self.layer_key = key
            self._wall_scroll = 0
            self._detail_scroll = 0
            self._scroll = 0
            self._kind_override = None
            self._custom_block_name = None
            self._selected_pill_id = None
            self._ensure_selected_pill()
            self._paint()

    def action_layer(self, delta: int) -> None:
        i = LAYER_ORDER.index(self.layer_key) if self.layer_key in LAYER_ORDER else 0
        self.action_select_layer(LAYER_ORDER[(i + delta) % len(LAYER_ORDER)])

    def action_select_pill(self, pill_id: str) -> None:
        pill, stratum = self._find_pill_and_stratum(pill_id)
        if pill is None:
            return
        same_layer = stratum == self.layer_key
        if stratum and stratum != self.layer_key:
            self.layer_key = stratum
            self._wall_scroll = 0
        self._select_pill_id(pill.pill_id)
        self._paint(scoped_pill_nav=same_layer)

    def action_nav(self, direction: str) -> None:
        if self._naming_open:
            return
        d = (direction or "").strip().lower()
        vis = self._visible_pills()
        if self._view_mode == "raw" or not vis:
            self.action_layer(-1 if d in ("up", "left") else 1)
            return
        layout = self._ensure_layout()
        if not layout.placed:
            self.action_layer(-1 if d in ("up", "left") else 1)
            return
        nxt = navigate_pill_wall(layout, self._selected_pill_id, d)
        if d in ("left", "right"):
            if nxt and nxt != self._selected_pill_id:
                self._select_pill_id(nxt)
                self._paint(scoped_pill_nav=True)
            return
        if nxt and nxt != self._selected_pill_id:
            self._select_pill_id(nxt)
            self._paint(scoped_pill_nav=True)
            return
        self.action_layer(-1 if d == "up" else 1)

    def action_scroll(self, delta: int) -> None:
        self._detail_scroll = max(0, self._detail_scroll + delta)
        self._scroll = self._detail_scroll
        self._paint()

    def action_toggle_view(self) -> None:
        self._view_mode = "raw" if self._view_mode == "pills" else "pills"
        self._detail_scroll = 0
        self._scroll = 0
        self._status_note = f"View: {self._view_mode}"
        self._paint()

    def action_cycle_filter(self) -> None:
        idx = PILL_FILTER_MODES.index(self._filter_mode) if self._filter_mode in PILL_FILTER_MODES else 0
        self._filter_mode = PILL_FILTER_MODES[(idx + 1) % len(PILL_FILTER_MODES)]
        self._wall_scroll = 0
        self._selected_pill_id = None
        self._ensure_selected_pill()
        self._status_note = f"Filter: {self._filter_mode}"
        self._paint()

    def action_cycle_kind(self) -> None:
        pill = self._selected_pill()
        if pill is None:
            return
        cur = self._kind_override or getattr(pill, "kind", "fact") or "fact"
        idx = KINDS_CYCLE.index(cur) if cur in KINDS_CYCLE else 0
        self._kind_override = KINDS_CYCLE[(idx + 1) % len(KINDS_CYCLE)]
        self._status_note = f"Kind: {self._kind_override}"
        self._paint()

    def _track_pill_obj(
        self,
        pill: KnowledgePill,
        *,
        custom_name: Optional[str] = None,
        pin: bool = False,
    ) -> Any:
        lake = getattr(self.tui, "lake", None)
        if lake is None:
            self._status_note = "No ContextLake attached"
            return None
        eff_name = custom_name if custom_name is not None else self._custom_block_name
        node = track_pill_as_block(
            lake,
            pill,
            kind_override=self._kind_override,
            custom_name=eff_name,
            pin=pin,
            agent_id=self.agent_id,
        )
        self._pills_version += 1
        self._mutated = True
        self._invalidate_caches()
        return node

    def _close_name_input(self) -> None:
        self._naming_open = False
        self.set_class(False, "naming-open")
        if self.is_mounted:
            inp = self.query_one("#xray-name-input", Input)
            inp.disabled = True
            inp.can_focus = False
            self.set_focus(None)

    def action_name_block(self, name: Optional[str] = None) -> None:
        pill = self._selected_pill()
        if name is not None:
            normalized = normalize_block_name(name, max_words=12, max_chars=120, allow_spaces=True)
            self._custom_block_name = normalized or None
            self._pills_version += 1
            self._close_name_input()
            if pill is not None and normalized:
                node = self._track_pill_obj(pill, custom_name=normalized)
                if node is not None:
                    self._status_note = f"Tracked '{node.canonical_name}' -> Lake"
            elif normalized:
                self._status_note = f"Block name: {normalized}"
            self._paint()
            return

        if pill is None:
            return
        self._naming_open = True
        self.set_class(True, "naming-open")
        default_name = (
            self._custom_block_name
            or getattr(pill, "tracked_name", None)
            or getattr(pill, "suggested_slug", None)
            or suggest_block_name(f"{pill.title} {pill.content}", max_words=10)
        )
        inp = self.query_one("#xray-name-input", Input)
        inp.disabled = False
        inp.can_focus = True
        inp.value = str(default_name or "")[:120]
        inp.cursor_position = len(inp.value)
        inp.focus()
        self._paint()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "xray-name-input":
            return
        event.stop()
        raw = event.value.strip()
        self._close_name_input()
        if raw:
            self.action_name_block(raw)
        else:
            self._paint()

    def action_track_pill(self, pill_id: Optional[str] = None) -> None:
        if pill_id is not None:
            pill, stratum = self._find_pill_and_stratum(pill_id)
            if pill is not None and stratum:
                self.layer_key = stratum
                self._select_pill_id(pill.pill_id)
        else:
            pill = self._selected_pill()
        if pill is None:
            self._status_note = "No pill selected"
            self._paint()
            return
        node = self._track_pill_obj(pill)
        if node is not None:
            self._status_note = f"Tracked '{node.canonical_name}' -> Lake"
        self._paint()

    def action_pin_pill(self) -> None:
        pill = self._selected_pill()
        if pill is None:
            return
        lake = getattr(self.tui, "lake", None)
        if lake is None:
            return
        if not pill.tracked:
            node = self._track_pill_obj(pill, pin=True)
            if node is not None:
                self._status_note = f"Tracked & pinned '{node.canonical_name}'"
            self._paint()
            return
        target_pin = not bool(pill.pinned)
        if pill.tracked_node_id and hasattr(lake, "pin_concept"):
            node = lake.pin_concept(pill.tracked_node_id, pinned=target_pin)
            pill.pinned = bool(node.pinned)
            self._pills_version += 1
            self._mutated = True
            self._invalidate_caches()
            state = "Pinned" if pill.pinned else "Unpinned"
            self._status_note = f"{state} '{pill.tracked_name}'"
        else:
            node = self._track_pill_obj(pill, pin=target_pin)
            if node is not None:
                self._status_note = f"Pinned '{node.canonical_name}'"
        self._paint()

    def action_toggle_fidelity_or_raw(self) -> None:
        pill = self._selected_pill()
        lake = getattr(self.tui, "lake", None)
        if (
            self.layer_key == "capsule"
            and pill is not None
            and pill.tracked_name
            and lake is not None
            and hasattr(lake, "get_agent_session")
            and hasattr(self.tui, "execute_key_action")
        ):
            sess = lake.get_agent_session(self.agent_id)
            if sess is not None:
                new_fid = "full" if getattr(pill, "fidelity", "full") == "summary" else "summary"
                try:
                    self.tui.execute_key_action(
                        "d",
                        {
                            "op": "lake_to_window",
                            "node_id_or_name": pill.tracked_name,
                            "agent_id": self.agent_id,
                            "fidelity": new_fid,
                        },
                    )
                    pill.fidelity = new_fid
                    self._pills_version += 1
                    self._mutated = True
                    self._invalidate_caches()
                    self._status_note = f"Fidelity '{pill.tracked_name}' -> {new_fid}"
                    self._paint()
                    return
                except Exception:
                    pass
        self.action_toggle_view()

    def action_open_block(self) -> None:
        pill = self._selected_pill()
        if pill is None or not pill.tracked:
            self._status_note = "Track pill first ([space]) to open block"
            self._paint()
            return
        ref = pill.tracked_name or pill.tracked_node_id
        if ref:
            self.dismiss(f"block:{ref}")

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
        if self._naming_open:
            return
        pill = self._selected_pill()
        if pill is not None and getattr(pill, "turn_id", None) is not None:
            self.dismiss(f"chat:{int(pill.turn_id)}")
            return
        if self.layer_key != "turns" or not self.report:
            return
        turns = self.report.get("turns") or []
        tid = int(turns[-1].get("turn_id") or 0) if turns else 0
        self.dismiss(f"chat:{tid}")

    def action_close_modal(self) -> None:
        self.dismiss(None)

    def action_close(self) -> None:
        if self._naming_open:
            self._close_name_input()
            self._paint()
            return
        self.dismiss(None)


def _layer_color(mode: str, th: Any, i: int) -> str:
    return _blend(th.ink, th.bg, 0.25 + 0.15 * (i % 5))
