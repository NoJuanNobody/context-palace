"""
Blocks view model + renderer for the Textual `BlocksScreen`.

Every concept in the lake is a *block*: a coloured brick whose width is its token footprint.
The lake is drawn as a wall of bricks (newest course on top, settled consensus at the bottom),
and every live agent window is a well whose fill level is its real context utilisation, with the
blocks injected into it stacked on top.

Pure functions only (no Textual imports) so the layout and rendering can be unit tested.
"""

from __future__ import annotations

import functools
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rich.segment import Segment
from rich.style import Style
from rich.text import Text

from context_palace.summarizer import summarize_concept

# --------------------------------------------------------------------------- kinds
# The lake's categories collapse into five block kinds (what sort of thought it is).
KIND_OF_CATEGORY: Dict[str, str] = {
    "architecture": "belief",
    "entity": "belief",
    "constraint": "belief",
    "decision": "decision",
    "task": "idea",
    "config": "fact",
    "test": "fact",
    "tool": "fact",
    "hook": "fact",
    "security": "fact",
    "secret": "fact",
}
KINDS: Tuple[str, ...] = ("belief", "idea", "decision", "fact", "conflict")

BLOCK_SORT_MODES: Tuple[str, ...] = ("recent", "color", "pinned", "tokens")
BLOCK_SORT_LABELS: Dict[str, str] = {
    "recent": "newest",
    "color": "color",
    "pinned": "pinned",
    "tokens": "size",
}
_KIND_ORDER: Dict[str, int] = {k: i for i, k in enumerate(KINDS)}
GLYPH: Dict[str, str] = {"belief": "◆", "idea": "✦", "decision": "▲", "fact": "■", "conflict": "✕"}

# (hot bg, hot fg, cold bg, cold fg, glyph colour on the pane background)
KIND_COLORS: Dict[str, Dict[str, Tuple[str, str, str, str, str]]] = {
    "light": {
        "belief": ("#2f7a57", "#f1f6ef", "#c6dccd", "#2b4a3a", "#2f7a57"),
        "idea": ("#6a5aa8", "#f3f1fa", "#d5d0ea", "#40366a", "#6a5aa8"),
        "decision": ("#a8741a", "#fbf6ec", "#e6d6b4", "#5a4210", "#a8741a"),
        "fact": ("#2e6690", "#eef4f9", "#c6d6e3", "#22445e", "#2e6690"),
        "conflict": ("#b0413e", "#fbefee", "#e8c9c7", "#6e2624", "#b0413e"),
    },
    "dark": {
        "belief": ("#2d7a58", "#eaf6ef", "#173a2b", "#8fc4a8", "#5fbf92"),
        "idea": ("#5e4fa0", "#efecfb", "#272247", "#b3a8e6", "#a596ec"),
        "decision": ("#94661a", "#fbf3e3", "#3a2d12", "#dcc08a", "#e0aa4a"),
        "fact": ("#2a5f88", "#e9f2fa", "#15293a", "#93b9d6", "#6aa8d8"),
        "conflict": ("#9c3a37", "#fbeceb", "#3d1a19", "#e0a3a0", "#e07470"),
    },
}
WARN = {"light": "#b0413e", "dark": "#e07470"}

HOT_SECONDS = 24 * 3600          # blocks touched in the last day stay "hot" (full colour)
COMPACT_AT = 0.80                # matches AgentSession.needs_compaction
MIN_W, MAX_W = 12, 46            # brick width clamp (cells)
WELL_MIN_W = 18                  # narrowest well column before dropping to fewer full wells
MIN_WELL_H = 5
LABEL_W = 34                     # names up to 30 chars are never truncated


def kind_for(category: str, conflicted: bool = False) -> str:
    if conflicted:
        return "conflict"
    return KIND_OF_CATEGORY.get((category or "").strip().lower(), "belief")


def estimate_tokens(text: str) -> int:
    """~4 characters per token, the usual rough estimate for English + code."""
    return max(1, math.ceil(len(text or "") / 4))


def brick_width(tokens: int) -> int:
    """Width grows with the log of the token footprint so tiny and huge blocks both stay legible."""
    w = MIN_W + round(6 * math.log2(max(tokens, 32) / 32))
    return max(MIN_W, min(MAX_W, w))


def fmt_tokens(tokens: int) -> str:
    if tokens >= 1000:
        return f"{tokens / 1000:.1f}K"
    return str(tokens)


def fmt_age(seconds: float) -> str:
    s = max(0.0, seconds)
    if s < 300:
        return "now"
    if s < 3600:
        return f"{int(s // 60)}m"
    if s < 86400:
        return f"{int(s // 3600)}h"
    if s < 7 * 86400:
        return f"{int(s // 86400)}d"
    if s < 30 * 86400:
        return f"{int(s // (7 * 86400))}w"
    return f"{int(s // (30 * 86400))}mo"


# --------------------------------------------------------------------------- model
@dataclass
class Block:
    node_id: str
    name: str
    kind: str
    category: str
    tokens: int
    confidence: float
    pinned: bool
    updated_at: float
    hot: bool
    value: str = ""
    summary: str = ""
    summary_tokens: int = 0     # footprint of a summary-only drop (short_topic + plain_english)

    @property
    def width(self) -> int:
        # token-sized, but never so narrow that the name is unreadable
        return max(brick_width(self.tokens), min(len(self.name) + 4, LABEL_W))


@dataclass
class Placed:
    x: int
    w: int
    block: Block


@dataclass
class Well:
    key: str
    agent_id: str
    model_id: str
    used: int
    max_tokens: int
    injected: List[str] = field(default_factory=list)
    fidelity: Dict[str, str] = field(default_factory=dict)   # canonical name -> "summary" (absent = full)
    label: str = ""
    location: str = ""
    model_label: str = ""
    updated_at: float = 0.0

    @property
    def pct(self) -> float:
        return (self.used / self.max_tokens) if self.max_tokens > 0 else 0.0

    @property
    def hot(self) -> bool:
        return self.pct >= COMPACT_AT


def sort_blocks(
    blocks: Sequence[Block],
    sort_by: str = "recent",
    kind_filter: Optional[str] = None,
) -> List[Block]:
    """Filter and sort an already-built sequence of Blocks in memory (<1 ms for 1k+ blocks)."""
    out = [b for b in blocks if b.kind == kind_filter] if kind_filter else list(blocks)
    mode = (sort_by or "recent").strip().lower()
    if mode in ("color", "colour", "kind"):
        out.sort(
            key=lambda b: (
                _KIND_ORDER.get(b.kind, len(KINDS)),
                0 if b.pinned else 1,
                -b.updated_at,
                b.name.lower(),
            )
        )
    elif mode == "pinned":
        out.sort(key=lambda b: (0 if b.pinned else 1, -b.updated_at, b.name.lower()))
    elif mode in ("tokens", "size"):
        out.sort(key=lambda b: (-b.tokens, -b.updated_at, b.name.lower()))
    else:
        out.sort(key=lambda b: b.updated_at, reverse=True)
    return out


_SUMMARY_TLS = threading.local()


@functools.lru_cache(maxsize=4096)
def _cached_summary_tokens(
    canonical_name: str,
    category: str,
    active_len: int,
    active_hash: int,
    summary_len: int,
    summary_hash: int,
) -> int:
    pending = getattr(_SUMMARY_TLS, "pending", None)
    active_val, summary_str = pending if pending is not None else ("", "")
    sum_info = summarize_concept(canonical_name, active_val, summary_str, category)
    return estimate_tokens(f"{sum_info['short_topic']} {sum_info['plain_english']}")


def _summary_tokens_for(
    canonical_name: str,
    category: str,
    active_val: str,
    summary_str: str,
) -> int:
    _SUMMARY_TLS.pending = (active_val, summary_str)
    try:
        return _cached_summary_tokens(
            canonical_name,
            category,
            len(active_val),
            hash(active_val),
            len(summary_str),
            hash(summary_str),
        )
    finally:
        _SUMMARY_TLS.pending = None


def ensure_summary_tokens(block: Block) -> int:
    """Compute and cache `block.summary_tokens` lazily when needed."""
    if block.summary_tokens <= 0:
        block.summary_tokens = _summary_tokens_for(
            block.name, block.category, block.value, block.summary
        )
    return block.summary_tokens


def build_blocks(
    nodes: Iterable[Any],
    conflicted_node_ids: Optional[Set[str]] = None,
    now: Optional[float] = None,
    kind_filter: Optional[str] = None,
    sort_by: str = "recent",
    lazy_summary: bool = False,
) -> List[Block]:
    """Concepts → blocks, ordered by ``sort_by`` ('recent', 'color', 'pinned', 'tokens')."""
    now = time.time() if now is None else now
    conflicted = conflicted_node_ids or set()
    out: List[Block] = []
    for n in nodes:
        is_conf = n.node_id in conflicted
        kind = kind_for(n.category, is_conf)
        if kind_filter and kind != kind_filter:
            continue
        active_val = str(getattr(n, "active_value", "") or "")
        summary_str = str(getattr(n, "summary", "") or "")
        cname = str(getattr(n, "canonical_name", "") or "")
        cat = str(getattr(n, "category", "") or "")
        text = " ".join(x for x in (n.canonical_name, n.active_value, getattr(n, "summary", "")) if x)
        updated = float(n.updated_at or n.created_at or 0.0)
        hot = bool(n.pinned or is_conf or (now - updated) < HOT_SECONDS)
        sum_toks = 0 if lazy_summary else _summary_tokens_for(cname, cat, active_val, summary_str)
        out.append(
            Block(
                node_id=n.node_id,
                name=n.canonical_name,
                kind=kind,
                category=n.category,
                tokens=estimate_tokens(text),
                confidence=float(n.confidence),
                pinned=bool(n.pinned),
                updated_at=updated,
                hot=hot,
                value=n.active_value or "",
                summary=getattr(n, "summary", "") or "",
                summary_tokens=sum_toks,
            )
        )
    return sort_blocks(out, sort_by=sort_by)


def layout_wall(blocks: Sequence[Block], width: int) -> List[List[Placed]]:
    """Lay blocks left→right into courses; the last brick of a course stretches to close it."""
    courses: List[List[Placed]] = []
    cur: List[Placed] = []
    used = 0
    width = max(MIN_W, width)
    for b in blocks:
        bw = min(b.width, width)
        if cur and used + bw > width:
            courses.append(cur)
            cur, used = [], 0
        cur.append(Placed(used, bw, b))
        used += bw + 1
    if cur:
        courses.append(cur)
    for c in courses:
        last = c[-1]
        slack = width - (last.x + last.w)
        if slack > 0:
            c[-1] = Placed(last.x, last.w + slack, last.block)
    return courses


def build_wells(sessions: Iterable[Any]) -> List[Well]:
    """Live agent windows → wells, keyed 1..N in a stable order (highest utilisation first).

    Every window gets a key. Keys 1-9 are also number-key shortcuts; the rest are reached by cycling (`[` `]`).
    """
    from context_palace.window_identity import describe_window

    ss = sorted(sessions, key=lambda s: (-(s.used_tokens / s.max_context_tokens if s.max_context_tokens else 0), s.agent_id))
    wells: List[Well] = []
    for i, s in enumerate(ss, start=1):
        meta = s.metadata if isinstance(getattr(s, "metadata", None), dict) else {}
        desc = describe_window(s)
        wells.append(
            Well(
                key=str(i),
                agent_id=s.agent_id,
                model_id=s.model_id,
                used=int(s.used_tokens),
                max_tokens=int(s.max_context_tokens),
                injected=list(meta.get("injected_concepts") or []),
                fidelity=dict(meta.get("injected_fidelity") or {}),
                label=desc["name"],
                location=desc["compact_location"],
                model_label=desc["model_label"],
                updated_at=float(getattr(s, "updated_at", 0.0) or 0.0),
            )
        )
    return wells


def neighbor(courses: Sequence[Sequence[Placed]], pos: Tuple[int, int], move: str) -> Tuple[int, int]:
    """Arrow-key navigation over the wall. pos = (course index, brick index)."""
    if not courses:
        return (0, 0)
    ci, bi = pos
    ci = max(0, min(ci, len(courses) - 1))
    bi = max(0, min(bi, len(courses[ci]) - 1))
    if move == "left":
        return (ci, max(0, bi - 1))
    if move == "right":
        return (ci, min(len(courses[ci]) - 1, bi + 1))
    if move in ("up", "down"):
        nci = ci - 1 if move == "up" else ci + 1
        if not 0 <= nci < len(courses):
            return (ci, bi)
        p = courses[ci][bi]
        mid = p.x + p.w / 2
        best = min(range(len(courses[nci])), key=lambda j: abs(courses[nci][j].x + courses[nci][j].w / 2 - mid))
        return (nci, best)
    return (ci, bi)


# --------------------------------------------------------------------------- rendering
class CellGrid:
    """A tiny terminal canvas: one glyph + one Rich style per cell, exported as Rich Text."""

    def __init__(self, width: int, height: int, base: Style) -> None:
        self.w, self.h = max(1, width), max(1, height)
        self.base = base
        self.ch = [[" "] * self.w for _ in range(self.h)]
        self.st: List[List[Style]] = [[base] * self.w for _ in range(self.h)]

    def put(self, x: int, y: int, s: str, style: Optional[Style] = None) -> None:
        if not 0 <= y < self.h:
            return
        for i, c in enumerate(s):
            xx = x + i
            if 0 <= xx < self.w:
                self.ch[y][xx] = c
                if style is not None:
                    self.st[y][xx] = style

    def fill(self, x: int, y: int, w: int, h: int, style: Style, char: str = " ") -> None:
        for yy in range(y, y + h):
            self.put(x, yy, char * max(0, w), style)

    def to_segment_lines(self) -> List[List[Segment]]:
        """Convert the grid directly into per-row Rich Segment lists (no Text/Console overhead)."""
        lines: List[List[Segment]] = []
        for y in range(self.h):
            row_ch = self.ch[y]
            row_st = self.st[y]
            segs: List[Segment] = []
            run_start = 0
            run_style = row_st[0]
            for x in range(1, self.w):
                st = row_st[x]
                if st is not run_style and st != run_style:
                    segs.append(Segment("".join(row_ch[run_start:x]), run_style))
                    run_start = x
                    run_style = st
            segs.append(Segment("".join(row_ch[run_start:]), run_style))
            lines.append(segs)
        return lines

    def to_text(self) -> Text:
        out = Text(no_wrap=True, overflow="crop")
        append = out.append
        base = self.base
        last_y = self.h - 1
        for y in range(self.h):
            row_ch = self.ch[y]
            row_st = self.st[y]
            run_start = 0
            run_style = row_st[0]
            for x in range(1, self.w):
                st = row_st[x]
                if st is not run_style and st != run_style:
                    append("".join(row_ch[run_start:x]), run_style)
                    run_start = x
                    run_style = st
            append("".join(row_ch[run_start:]), run_style)
            if y < last_y:
                append("\n", base)
        return out


def _st(fg: str, bg: str, bold: bool = False, meta: Optional[Dict[str, Any]] = None) -> Style:
    s = Style(color=fg, bgcolor=bg, bold=bold)
    if meta:
        s = s + Style(meta=meta)
    return s


def _click_meta(action: str, *args: Any, **extra: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"@click": (f"screen.{action}", tuple(args)) if args else f"screen.{action}"}
    meta.update(extra)
    return meta


def draw_brick(
    g: CellGrid,
    x: int,
    y: int,
    w: int,
    block: Block,
    mode: str,
    bg: str,
    ink: str,
    state: str = "auto",
    rows: int = 2,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    hb, hf, cb, cf, gc = KIND_COLORS[mode][block.kind]
    if state == "auto":
        state = "hot" if block.hot else "cold"
    if state == "hole":
        dash = _st(gc, bg, meta=meta)
        g.put(x, y, "┌" + "┄" * max(0, w - 2) + "┐", dash)
        if rows > 1:
            g.put(x, y + 1, "└" + "┄" * max(0, w - 2) + "┘", dash)
        g.put(x + 2, y, " lifted ", _st(gc, bg, True, meta))
        return
    if state == "selected":
        bgc, fgc, glc = ink, bg, gc
    elif state == "hot":
        bgc, fgc, glc = hb, hf, hf
    else:
        bgc, fgc, glc = cb, cf, cf
    g.fill(x, y, w, rows, _st(fgc, bgc, meta=meta))
    label = block.name if len(block.name) <= w - 4 else block.name[: max(1, w - 5)] + "…"
    g.put(x + 1, y, GLYPH[block.kind], _st(glc if state != "selected" else gc, bgc, True, meta))
    g.put(x + 3, y, label, _st(fgc, bgc, state != "cold", meta))
    if rows > 1:
        meta_txt = f"{fmt_tokens(block.tokens)}  {block.confidence:.2f}"
        if block.pinned:
            meta_txt += "  ● pin"
        dim = _blend(fgc, bgc, 0.3)
        if w - 4 >= len(meta_txt):
            g.put(x + 3, y + 1, meta_txt, _st(dim, bgc, meta=meta))
        elif w - 4 >= 5:
            g.put(x + 3, y + 1, fmt_tokens(block.tokens), _st(dim, bgc, meta=meta))


@functools.lru_cache(maxsize=256)
def _blend(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


LAKE_GUTTER = 10


def lake_geometry(courses: Sequence[Sequence[Placed]], height: int) -> Tuple[int, int]:
    """(canvas height, top row of the first course); a short wall sits on the floor."""
    rows_needed = 3 * len(courses)
    h = max(height, rows_needed)
    return h, max(0, h - rows_needed)


def brick_rect(courses: Sequence[Sequence[Placed]], ci: int, bi: int, height: int) -> Any:
    """Lake-widget-relative `Region` of brick (ci, bi): the 2 rows `draw_brick` paints."""
    from textual.geometry import Region

    _, top = lake_geometry(courses, height)
    p = courses[ci][bi]
    return Region(LAKE_GUTTER + p.x, top + ci * 3, p.w, 2)


def render_lake(
    courses: Sequence[Sequence[Placed]],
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
) -> Text:
    """The wall: newest course on top, bedrock at the bottom; sits on the floor when it is short."""
    now = time.time() if now is None else now
    gutter = LAKE_GUTTER
    h, top = lake_geometry(courses, height)
    g = CellGrid(width, h, Style(color=ink, bgcolor=bg))
    if not courses:
        g.put(2, max(0, h // 2), "(lake is empty — run `context-palace scan-agents --ingest` or [c] Create)", _st(ink45, bg))
        return g.to_text()
    for ci, course in enumerate(courses):
        y = top + ci * 3
        last = ci == len(courses) - 1 and len(courses) > 1
        age = "bedrock" if last else fmt_age(now - max(p.block.updated_at for p in course))
        g.put(0, y, f"{age:>8}", _st(ink45, bg))
        g.put(gutter - 1, y, "┤", _st(ink16, bg))
        if ci < len(courses) - 1:
            g.put(gutter - 1, y + 1, "│", _st(ink16, bg))
            g.put(gutter - 1, y + 2, "│", _st(ink16, bg))
        for bi, p in enumerate(course):
            state = "auto"
            if selected == (ci, bi):
                state = "selected"
            if lifted_node_id and p.block.node_id == lifted_node_id:
                state = "hole"
            draw_brick(g, gutter + p.x, y, p.w, p.block, mode, bg, ink, state,
                       meta=_click_meta("click_block", ci, bi, block=f"{ci}:{bi}"))
    return g.to_text()


def render_lake_line_segments(
    y: int,
    courses: Sequence[Sequence[Placed]],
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
) -> List[Segment]:
    """Render a single row `y` of the lake wall directly into Rich Segments (O(bricks_in_row))."""
    w = max(1, width)
    base = Style(color=ink, bgcolor=bg)
    h, top = lake_geometry(courses, height)
    if y < 0 or y >= h:
        return [Segment(" " * w, base)]

    if not courses:
        if y == max(0, h // 2):
            msg = "(lake is empty — run `context-palace scan-agents --ingest` or [c] Create)"
            avail = max(0, w - 2)
            shown = msg[:avail]
            segs = [Segment("  ", base), Segment(shown, Style(color=ink45, bgcolor=bg))]
            rem = w - 2 - len(shown)
            if rem > 0:
                segs.append(Segment(" " * rem, base))
            return segs
        return [Segment(" " * w, base)]

    rel = y - top
    if rel < 0:
        return [Segment(" " * w, base)]
    ci = rel // 3
    sub = rel % 3
    if ci >= len(courses):
        return [Segment(" " * w, base)]

    course = courses[ci]
    gutter = LAKE_GUTTER
    segs: List[Segment] = []

    # Left gutter (cols 0..9)
    if sub == 0:
        now_ts = time.time() if now is None else now
        last = ci == len(courses) - 1 and len(courses) > 1
        age = "bedrock" if last else fmt_age(now_ts - max(p.block.updated_at for p in course))
        age_s = f"{age:>8}"
        if w <= 8:
            return [Segment(age_s[:w], Style(color=ink45, bgcolor=bg))]
        segs.append(Segment(age_s, Style(color=ink45, bgcolor=bg)))
        if w == 9:
            segs.append(Segment(" ", base))
            return segs
        segs.append(Segment(" ", base))
        segs.append(Segment("┤", Style(color=ink16, bgcolor=bg)))
    else:
        if w < gutter:
            return [Segment(" " * w, base)]
        segs.append(Segment(" " * (gutter - 1), base))
        if ci < len(courses) - 1:
            segs.append(Segment("│", Style(color=ink16, bgcolor=bg)))
        else:
            segs.append(Segment(" ", base))

    if sub == 2:
        rem = w - gutter
        if rem > 0:
            segs.append(Segment(" " * rem, base))
        return segs

    cur_x = gutter
    kind_palette = KIND_COLORS[mode]

    for bi, p in enumerate(course):
        bx = gutter + p.x
        if bx >= w:
            break
        if bx > cur_x:
            segs.append(Segment(" " * (bx - cur_x), base))
            cur_x = bx
        bw = min(p.w, w - cur_x)
        if bw <= 0:
            continue
        block = p.block
        if lifted_node_id and block.node_id == lifted_node_id:
            state = "hole"
        elif selected == (ci, bi):
            state = "selected"
        else:
            state = "hot" if block.hot else "cold"

        hb, hf, cb, cf, gc = kind_palette[block.kind]
        meta = _click_meta("click_block", ci, bi, block=f"{ci}:{bi}")

        if state == "hole":
            dash = Style(color=gc, bgcolor=bg, meta=meta)
            if sub == 0:
                if p.w >= 2:
                    raw = "┌" + "┄" * (p.w - 2) + "┐"
                else:
                    raw = "┌"[:p.w]
                if p.w > 2:
                    lifted_lbl = " lifted "
                    # Overwrite at offset 2 just like draw_brick
                    l_end = min(p.w, 2 + len(lifted_lbl))
                    pre = raw[:min(2, bw)]
                    mid = lifted_lbl[:max(0, min(bw, l_end) - 2)]
                    post = raw[min(bw, l_end):bw]
                    if pre:
                        segs.append(Segment(pre, dash))
                    if mid:
                        segs.append(Segment(mid, Style(color=gc, bgcolor=bg, bold=True, meta=meta)))
                    if post:
                        segs.append(Segment(post, dash))
                else:
                    segs.append(Segment(raw[:bw], dash))
            else:
                raw = ("└" + "┄" * (p.w - 2) + "┘") if p.w >= 2 else "└"[:p.w]
                segs.append(Segment(raw[:bw], dash))
            cur_x += bw
            continue

        if state == "selected":
            bgc, fgc, glc = ink, bg, gc
        elif state == "hot":
            bgc, fgc, glc = hb, hf, hf
        else:
            bgc, fgc, glc = cb, cf, cf

        fill_st = Style(color=fgc, bgcolor=bgc, meta=meta)
        if sub == 0:
            label = block.name if len(block.name) <= p.w - 4 else block.name[: max(1, p.w - 5)] + "…"
            gl_st = Style(color=(glc if state != "selected" else gc), bgcolor=bgc, bold=True, meta=meta)
            lbl_st = Style(color=fgc, bgcolor=bgc, bold=(state != "cold"), meta=meta)
            # Layout within brick: [0]=' ', [1]=glyph, [2]=' ', [3..3+len(label)]=label, rest=' '
            if bw >= 1:
                segs.append(Segment(" ", fill_st))
            if bw >= 2:
                segs.append(Segment(GLYPH[block.kind], gl_st))
            if bw >= 3:
                segs.append(Segment(" ", fill_st))
            if bw > 3:
                shown = label[: bw - 3]
                if shown:
                    segs.append(Segment(shown, lbl_st))
                pad = (bw - 3) - len(shown)
                if pad > 0:
                    segs.append(Segment(" " * pad, fill_st))
        else:
            meta_txt = f"{fmt_tokens(block.tokens)}  {block.confidence:.2f}"
            if block.pinned:
                meta_txt += "  ● pin"
            shown_meta = ""
            if p.w - 4 >= len(meta_txt):
                shown_meta = meta_txt
            elif p.w - 4 >= 5:
                shown_meta = fmt_tokens(block.tokens)
            if shown_meta and bw > 3:
                dim = _blend(fgc, bgc, 0.3)
                dim_st = Style(color=dim, bgcolor=bgc, meta=meta)
                segs.append(Segment("   ", fill_st))
                shown = shown_meta[: bw - 3]
                segs.append(Segment(shown, dim_st))
                pad = (bw - 3) - len(shown)
                if pad > 0:
                    segs.append(Segment(" " * pad, fill_st))
            else:
                segs.append(Segment(" " * bw, fill_st))
        cur_x += bw

    if cur_x < w:
        segs.append(Segment(" " * (w - cur_x), base))
    return segs


@dataclass
class StratumSeg:
    """One session-context layer drawn inside a well (see `session_xray.build_layers`)."""
    key: str
    label: str
    tokens: int


def allocate_strata_rows(segs: Sequence[StratumSeg], rows: int) -> List[Tuple[StratumSeg, int]]:
    """Split `rows` among `segs` proportionally to tokens (largest remainder, >=1 row each when they fit).

    When there are more layers than rows, the smallest layers are dropped. Result keeps the input order and
    always sums to `rows` (when `segs` is non-empty and rows > 0)."""
    segs = list(segs)
    if rows <= 0 or not segs:
        return []
    if rows < len(segs):
        keep = set(sorted(range(len(segs)), key=lambda i: -segs[i].tokens)[:rows])
        segs = [sg for i, sg in enumerate(segs) if i in keep]
    weights = [max(0, sg.tokens) for sg in segs]
    if not sum(weights):
        weights = [1] * len(segs)
    total = sum(weights)
    alloc = [1] * len(segs)
    spare = rows - len(segs)
    if spare > 0:
        raw = [spare * w / total for w in weights]
        base = [int(r) for r in raw]
        left = spare - sum(base)
        order = sorted(range(len(segs)), key=lambda i: -(raw[i] - base[i]))
        for i in order[:left]:
            base[i] += 1
        alloc = [a + b for a, b in zip(alloc, base)]
    return list(zip(segs, alloc))


def _well_subtitle(wl: Well, max_len: int) -> str:
    """Format a compact well subtitle (`@host:tty · Model` or `Model`) within `max_len` chars."""
    mdl = wl.model_label or wl.model_id
    loc = wl.location
    if not loc:
        return mdl[:max_len]
    full = f"{loc} · {mdl}"
    if len(full) <= max_len:
        return full
    # Compress `owner-MBP:ttys000` -> `MBP:ttys000` in tight well columns so the model stays visible
    if ":" in loc:
        host_p, tty_p = loc.split(":", 1)
        brief_host = host_p.rsplit("-", 1)[-1] if "-" in host_p else host_p
        compact = f"{brief_host}:{tty_p} · {mdl}"
        if len(compact) <= max_len or len(brief_host) + len(tty_p) + 4 < max_len:
            return compact[:max_len]
    return full[:max_len]


def full_well_count(width: int, max_wells: int = 3) -> int:
    """How many full wells fit side by side in a pane `width` cells wide."""
    return max(1, min(max_wells, width // WELL_MIN_W))


def well_viewport(n_wells: int, n_full: int, offset: int, target_index: Optional[int]) -> int:
    """Slide the full-well viewport so `target_index` is inside it; otherwise keep (and clamp) `offset`."""
    if n_wells <= 0:
        return 0
    top = max(0, n_wells - n_full)
    offset = max(0, min(offset, top))
    if target_index is not None and 0 <= target_index < n_wells:
        if target_index < offset:
            offset = target_index
        elif target_index >= offset + n_full:
            offset = target_index - n_full + 1
    return max(0, min(offset, top))


def _render_wells_grid(
    wells: Sequence[Well],
    blocks_by_name: Dict[str, Block],
    width: int,
    height: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    target_key: Optional[str] = None,
    ghost: Optional[Block] = None,
    max_wells: int = 3,
    strata: Optional[Dict[str, Sequence[StratumSeg]]] = None,
    strata_loading: Optional[Set[str]] = None,
    offset: int = 0,
) -> CellGrid:
    """Wells as vertical stacks (fill = real utilisation, injected blocks on top) + compact rows for the rest."""
    warn = WARN[mode]
    g = CellGrid(width, height, Style(color=ink, bgcolor=bg))
    if not wells:
        g.put(1, 1, "(no live agent windows — launch `agy` or `claude`, then [m] refresh)", _st(ink45, bg))
        return g
    # Narrow panes show fewer full wells (>= WELL_MIN_W cells each); the rest become compact rows.
    n_full = full_well_count(width, max_wells)
    offset = well_viewport(len(wells), n_full, offset, None)
    shown = list(wells[offset:offset + n_full])
    rest = list(wells[:offset]) + list(wells[offset + n_full:])   # outside the viewport -> compact rows
    # Keep the full wells + footer on screen first; compact rows only get what is left over.
    avail = height - (3 + MIN_WELL_H + 3) - 1   # rows left for compact rows after the separator
    hidden = 0
    if len(rest) > avail:
        keep = max(0, avail - 1)
        hidden = len(rest) - keep
        rest = rest[:keep]
        if avail <= 0:
            rest, hidden = [], 0
    extra_rows = (len(rest) + 1 + (1 if hidden else 0)) if (rest or hidden) else 0
    ww = max(14, min(26, width // max(1, len(shown))))
    well_h = max(MIN_WELL_H, height - 7 - extra_rows)   # header 2 rows + footer 3 rows + spacing
    for wi, wl in enumerate(shown):
        wx = wi * ww
        is_t = target_key == wl.key
        meta = _click_meta("click_well", wl.agent_id, well=wl.agent_id)
        key_st = _st(bg, ink, True, meta) if is_t else _st(ink, bg, True, meta)
        g.put(wx, 0, f"[{wl.key}]", key_st)
        kw = len(wl.key) + 2
        g.put(wx + kw + 1, 0, (wl.label or wl.agent_id)[: max(1, ww - kw - 3)], _st(ink, bg, True, meta))
        g.put(wx, 1, _well_subtitle(wl, max(4, ww - 2)), _st(ink45, bg, meta=meta))
        col = ink if is_t else (warn if wl.hot else ink45)
        top_y, inner_w, inner_h = 3, ww - 3, well_h - 2
        h_line, v_line = ("═", "║") if is_t else ("━", "┃") if wl.hot else ("─", "│")
        corners = ("╔", "╗", "╚", "╝") if is_t else ("┏", "┓", "┗", "┛") if wl.hot else ("╭", "╮", "╰", "╯")
        bst = _st(col, bg, meta=meta)
        g.put(wx, top_y, corners[0] + h_line * inner_w + corners[1], bst)
        for yy in range(top_y + 1, top_y + well_h - 1):
            g.put(wx, yy, v_line, bst)
            g.put(wx + inner_w + 1, yy, v_line, bst)
            g.put(wx + 1, yy, " " * inner_w, _st(ink, bg, meta=meta))
        g.put(wx, top_y + well_h - 1, corners[2] + h_line * inner_w + corners[3], bst)
        # fill: real utilisation. Injected blocks load from the floor up (first injected at the bottom,
        # newest on top of them); the rest of the used context sits above as "session context".
        floor_y = top_y + well_h - 2
        inj = [blocks_by_name[n] for n in wl.injected if n in blocks_by_name]
        rows_filled = min(inner_h, max(round(inner_h * wl.pct), len(inj)))
        n_inj = min(len(inj), rows_filled)
        stack = list(reversed(inj[:n_inj]))  # wl.injected is newest-first
        for r in range(rows_filled):
            yy = floor_y - r
            if r < n_inj:
                b = stack[r]
                hb, hf, *_ = KIND_COLORS[mode][b.kind]
                bm = _click_meta("click_well", wl.agent_id, well=wl.agent_id)
                g.fill(wx + 1, yy, inner_w, 1, _st(hf, hb, meta=bm))
                g.put(wx + 1, yy, GLYPH[b.kind], _st(hf, hb, True, bm))
                nm = ("≈ " + b.name) if wl.fidelity.get(b.name) == "summary" else b.name
                g.put(wx + 3, yy, nm[: inner_w - 3], _st(hf, hb, False, bm))
            else:
                g.fill(wx + 1, yy, inner_w, 1, _st(ink45, _blend(ink16, bg, 0.35), meta=meta))
        ctx_rows = rows_filled - n_inj
        segs = (strata or {}).get(wl.agent_id)
        if segs and ctx_rows > 0:
            # Layers stack bottom-up (capsule just above the injected blocks, turns on top). Cells keep the
            # `well=` meta so a drop released over a stratum still lands on the window.
            r0 = n_inj
            for si, (sg, nrows) in enumerate(allocate_strata_rows(segs, ctx_rows)):
                sm = _click_meta("click_stratum", wl.agent_id, sg.key, well=wl.agent_id, stratum=sg.key)
                tint = _blend(ink16, bg, 0.28 + 0.14 * (si % 3))
                for k in range(nrows):
                    yy = floor_y - (r0 + k)
                    g.fill(wx + 1, yy, inner_w, 1, _st(ink45, tint, meta=sm))
                top_row = floor_y - (r0 + nrows - 1)
                g.put(wx + 2, top_row, f"{sg.label} {fmt_tokens(sg.tokens)}"[: max(0, inner_w - 2)],
                      _st(ink, tint, True, sm))
                r0 += nrows
        elif ctx_rows >= 3:
            lbl = "loading strata…" if (strata_loading and wl.agent_id in strata_loading) else "session context"
            g.put(wx + 2, floor_y - n_inj - (ctx_rows // 2), lbl[: inner_w - 2],
                  _st(ink45, _blend(ink16, bg, 0.35), meta=meta))
        # 80% compaction line
        ly = max(top_y + 1, min(floor_y, floor_y - int(inner_h * COMPACT_AT)))
        lc = warn if wl.hot else ink45
        for xx in range(max(0, wx + 1), min(g.w, wx + 1 + inner_w)):
            if not 0 <= ly < g.h:
                break
            cur = g.st[ly][xx]
            g.put(xx, ly, "┄", Style(color=lc, bgcolor=cur.bgcolor, meta=cur.meta))
        g.put(wx + inner_w - 3, ly - 1 if ly - 1 > top_y else ly, "80%", _st(lc, bg, True, meta))
        # ghost landing preview while carrying a block
        if is_t and ghost is not None:
            gy = floor_y - n_inj  # lands on top of the injected stack, at the bottom of the window
            if gy > top_y:
                gc = KIND_COLORS[mode][ghost.kind][4]
                g.fill(wx + 1, gy, inner_w, 1, _st(gc, bg, meta=meta), "░")
                g.put(wx + 2, gy, f" lands here +{fmt_tokens(ghost.tokens)} "[: inner_w - 1], _st(bg, gc, True, meta))
                for yy in range(top_y + 1, min(gy, floor_y - rows_filled + 1)):
                    g.put(wx + 1, yy, "┊", _st(gc, bg, meta=meta))
                    g.put(wx + inner_w, yy, "┊", _st(gc, bg, meta=meta))
        fy = top_y + well_h
        pct_txt = f"{wl.pct * 100:.0f}%"
        g.put(wx, fy, f"{fmt_tokens(wl.used)}/{fmt_tokens(wl.max_tokens)}", _st(ink, bg, True))
        g.put(wx + inner_w + 2 - len(pct_txt), fy, pct_txt, _st(warn if wl.hot else ink, bg, True))
        bar_w = inner_w + 2
        filled = round(bar_w * min(1.0, wl.pct))
        g.put(wx, fy + 1, "━" * filled, _st(warn if wl.hot else ink, bg))
        g.put(wx + filled, fy + 1, "━" * (bar_w - filled), _st(ink16, bg))
        xmeta = _click_meta("open_xray", wl.agent_id, well=wl.agent_id)
        btn = " [v] X-RAY "
        btn_x = wx + inner_w + 2 - len(btn)
        left = " COMPACT NOW " if wl.hot else "( HEALTHY )"
        room = btn_x >= wx + len(left) + 1
        if wl.hot:
            g.put(wx, fy + 2, left, _st(bg, ink, True))
        elif room:
            g.put(wx, fy + 2, left, _st(ink45, bg))
        if room or not wl.hot:
            g.put(max(wx, btn_x), fy + 2, btn, _st(ink, _blend(ink16, bg, 0.5), True, xmeta))
    if rest or hidden:
        n_rows = len(rest) + (1 if hidden else 0)
        oy = height - n_rows
        g.put(0, oy - 1, "─" * width, _st(ink16, bg))
        wide = width >= 66
        for i, wl in enumerate(rest):
            yy = oy + i
            meta = _click_meta("click_well", wl.agent_id, well=wl.agent_id)
            is_t = target_key == wl.key
            g.put(0, yy, f"[{wl.key}]", _st(bg, ink, True, meta) if is_t else _st(ink, bg, True, meta))
            nx = len(wl.key) + 3   # name column starts after "[k] " (one cell wider for 2-digit keys)
            wname = wl.label or wl.agent_id
            wsub = _well_subtitle(wl, 16)
            if wide:
                g.put(nx, yy, f"{wname[:20]:<21}{wsub[:16]:<17}"[: 42 - nx - 1], _st(ink, bg, meta=meta))
                bar_x, bar_w = 42, max(4, min(18, width - 61))
            else:  # no model column: name + bar + pct, all inside `width`
                bar_w = 6
                name_w = max(4, width - nx - 1 - bar_w - 1 - 4)
                g.put(nx, yy, wname[:name_w], _st(ink, bg, meta=meta))
                bar_x = nx + name_w + 1
            filled = round(bar_w * min(1.0, wl.pct))
            g.put(bar_x, yy, "━" * filled, _st(warn if wl.hot else ink, bg, meta=meta))
            g.put(bar_x + filled, yy, "━" * (bar_w - filled), _st(ink16, bg, meta=meta))
            g.put(bar_x + bar_w + 1, yy, f"{wl.pct * 100:.0f}%", _st(warn if wl.hot else ink, bg, True, meta))
            if wl.hot and wide:
                g.put(bar_x + bar_w + 6, yy, " COMPACT NOW ", _st(bg, ink, True, meta))
        if hidden:
            g.put(0, height - 1, f"+{hidden} more windows ([ ] cycle · w lists all)", _st(ink45, bg))
    return g


def render_wells(
    wells: Sequence[Well],
    blocks_by_name: Dict[str, Block],
    width: int,
    height: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    target_key: Optional[str] = None,
    ghost: Optional[Block] = None,
    max_wells: int = 3,
    strata: Optional[Dict[str, Sequence[StratumSeg]]] = None,
    strata_loading: Optional[Set[str]] = None,
    offset: int = 0,
) -> Text:
    """Wells as vertical stacks (fill = real utilisation, injected blocks on top) + compact rows for the rest."""
    return _render_wells_grid(
        wells,
        blocks_by_name,
        width,
        height,
        mode,
        bg,
        ink,
        ink45,
        ink16,
        target_key=target_key,
        ghost=ghost,
        max_wells=max_wells,
        strata=strata,
        strata_loading=strata_loading,
        offset=offset,
    ).to_text()


def render_wells_segment_lines(
    wells: Sequence[Well],
    blocks_by_name: Dict[str, Block],
    width: int,
    height: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    target_key: Optional[str] = None,
    ghost: Optional[Block] = None,
    max_wells: int = 3,
    strata: Optional[Dict[str, Sequence[StratumSeg]]] = None,
    strata_loading: Optional[Set[str]] = None,
    offset: int = 0,
) -> List[List[Segment]]:
    """Direct Segment-list rendering of the wells pane (bypasses Rich Text/Console)."""
    return _render_wells_grid(
        wells,
        blocks_by_name,
        width,
        height,
        mode,
        bg,
        ink,
        ink45,
        ink16,
        target_key=target_key,
        ghost=ghost,
        max_wells=max_wells,
        strata=strata,
        strata_loading=strata_loading,
        offset=offset,
    ).to_segment_lines()


def drop_token_cost(block: Block, summary: bool = False) -> int:
    """Token footprint for dropping `block` at full or summary fidelity."""
    if summary:
        return ensure_summary_tokens(block) or block.tokens
    return block.tokens


def drop_preview(block: Block, well: Well, fidelity: str = "full") -> Tuple[str, bool]:
    """Human readout of what a drop would do to the target window (`fidelity` = "full" | "summary")."""
    summary = fidelity == "summary"
    toks = drop_token_cost(block, summary=summary)
    after = (well.used + toks) / well.max_tokens if well.max_tokens else 0.0
    fits = after < COMPACT_AT
    who = well.label or well.agent_id
    if well.location:
        who = f"{who} @{well.location}"
    line = (
        f"{block.name} → [{well.key}] {who}  ·  {'summary ' if summary else ''}+{fmt_tokens(toks)} tok  ·  "
        f"{well.pct * 100:.2f}% → {after * 100:.2f}%  ·  "
        + ("fits under 80%" if fits else "over the 80% compaction line")
    )
    return line, fits


def suggest_blocks_for_well(
    blocks: Sequence[Block],
    well: Optional[Well],
    cycle_offset: int = 0,
    limit: int = 3,
) -> List[Block]:
    """Rank uninjected blocks suited for `well` (pinned, hot, high-confidence) rotated by `cycle_offset`."""
    already = set(well.injected) if well is not None else set()
    headroom = max(0, int(well.max_tokens * COMPACT_AT) - well.used) if well is not None else 0
    pool = [b for b in blocks if b.name not in already]
    if not pool:
        pool = list(blocks)
    if not pool:
        return []

    def _score(b: Block) -> Tuple[int, int, int, float, float]:
        if well is None or b.tokens <= headroom:
            fits = 1
        elif headroom <= 0:
            fits = 0
        else:
            fits = 1 if ensure_summary_tokens(b) <= headroom else 0
        return (
            1 if b.pinned else 0,
            fits,
            1 if b.hot else 0,
            b.confidence,
            b.updated_at,
        )

    ranked = sorted(pool, key=_score, reverse=True)
    off = cycle_offset % len(ranked)
    rotated = ranked[off:] + ranked[:off]
    return rotated[: max(1, limit)]


def _render_next_strip_grid(
    suggested: Sequence[Block],
    target_well: Optional[Well],
    width: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
) -> CellGrid:
    """Render the 3-row v3 `NEXT suggested for [k] ... [n] cycle · space grab` queue strip."""
    w = max(20, width)
    g = CellGrid(w, 3, Style(color=ink, bgcolor=bg))
    g.put(0, 0, "─" * w, _st(ink16, bg))
    g.put(0, 1, "NEXT", _st(ink, bg, True))
    if target_well is not None:
        who = target_well.label or target_well.agent_id
        sub = f"  suggested for [{target_well.key}] {who}  ·  "
    else:
        sub = "  suggested blocks  ·  "
    nx_hdr = 4
    g.put(nx_hdr, 1, sub[: max(0, w - nx_hdr)], _st(ink45, bg))
    cyc_x = nx_hdr + len(sub)
    cyc_meta = _click_meta("cycle_suggested")
    if cyc_x + 10 <= w:
        g.put(cyc_x, 1, "[n] cycle", _st(ink, bg, True, cyc_meta))
        rest_x = cyc_x + 9
        if rest_x + 14 <= w:
            g.put(rest_x, 1, "  ·  space grab", _st(ink45, bg))
    x = 0
    for b in suggested:
        if x + MIN_W > w:
            break
        bw = min(max(MIN_W, min(26, len(b.name) + 6)), w - x)
        if bw < MIN_W:
            break
        draw_brick(
            g, x, 2, bw, b, mode, bg, ink, state="hot", rows=1,
            meta=_click_meta("click_suggested", b.node_id),
        )
        x += bw + 1
    return g


def render_next_strip(
    suggested: Sequence[Block],
    target_well: Optional[Well],
    width: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
) -> Text:
    """Render the 3-row v3 `NEXT suggested for [k] ... [n] cycle · space grab` queue strip."""
    return _render_next_strip_grid(
        suggested, target_well, width, mode, bg, ink, ink45, ink16
    ).to_text()


def render_next_strip_segment_lines(
    suggested: Sequence[Block],
    target_well: Optional[Well],
    width: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
) -> List[List[Segment]]:
    """Direct Segment-list rendering of the NEXT queue strip."""
    return _render_next_strip_grid(
        suggested, target_well, width, mode, bg, ink, ink45, ink16
    ).to_segment_lines()

