"""
Shared inspector content + renderer for the Blocks tab.

One content shape (`InspectorContent`) feeds every small "what is this block?" surface (the floating
peek card today, the X-ray / context menus later). The renderer is pure: it returns a Rich `Text`
drawn on `blocks.CellGrid`, so it is unit-testable without Textual.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text

from context_palace.block_detail import _wrap_lines
from context_palace.blocks import GLYPH, KIND_COLORS, CellGrid, _st, fmt_age, fmt_tokens

PEEK_HINT = "⏎ open · space grab · esc hide"
_COMPACT_BODY_LINES = 4
_FULL_BODY_LINES = 12
_SECTION_LINES = 3


@dataclass
class InspectorContent:
    kind: str                       # belief / idea / decision / fact / conflict (or a layer key)
    key: str                        # stable identity (node_id, layer key)
    title: str
    subtitle: str = ""
    glyph: str = "■"
    kind_color_key: str = "fact"    # key into KIND_COLORS
    badges: List[str] = field(default_factory=list)
    body: str = ""
    sections: List[Tuple[str, str]] = field(default_factory=list)
    hint: str = ""
    quote: bool = True              # wrap the body in curly quotes (blocks) vs. plain text (X-ray layers)
    body_limit: Optional[int] = None     # wrapped-line cap for the body (None = compact/full default)
    section_limit: Optional[int] = None


# --------------------------------------------------------------------------- adapters
def inspector_from_block(block: Any, meta: Optional[dict] = None) -> InspectorContent:
    """Instant (no I/O) content for a `blocks.Block`, using the screen's `_block_meta` row."""
    meta = meta or {}
    prov = meta.get("provenance", "lake")
    if block.category == "secret":
        from context_palace.secrets import format_secret_block_line

        body = format_secret_block_line(block.name, block.value)
    else:
        body = (block.value or block.summary or "").strip()
    badges = ["● pinned"] if block.pinned else []
    if block.kind == "conflict":
        badges.append("contested")
    sections: List[Tuple[str, str]] = []
    if block.summary and block.summary.strip() != body:
        sections.append(("summary", block.summary.strip()))
    n_agents = meta.get("agent_count", 1)
    n_turns = meta.get("turn_count", 1)
    sections.append((
        "footprint",
        f"{fmt_tokens(block.tokens)} full / {fmt_tokens(block.summary_tokens or block.tokens)} summary · "
        f"{n_agents} {'trajectory' if n_agents == 1 else 'trajectories'} · {n_turns} turns · "
        f"rev #{meta.get('rev_count', 1)} · updated {fmt_age(time.time() - block.updated_at)}",
    ))
    return InspectorContent(
        kind=block.kind,
        key=block.node_id,
        title=block.name,
        subtitle=f"conf {block.confidence:.2f} · {fmt_tokens(block.tokens)} tok · {prov}",
        glyph=GLYPH.get(block.kind, "■"),
        kind_color_key=block.kind,
        badges=badges,
        body=body,
        sections=sections,
        hint=PEEK_HINT,
    )


def inspector_from_block_model(model: Any, compact: bool = True) -> InspectorContent:
    """Content from a full `BlockDetailModel` (Context-tab compressed view)."""
    kind = model.kind if model.kind in KIND_COLORS["dark"] else "fact"
    badges: List[str] = []
    if model.pinned:
        badges.append("● pinned")
    if model.contested:
        badges.append("contested")
    if model.tombstoned:
        badges.append("tombstoned")
    sections: List[Tuple[str, str]] = []
    if not compact:
        if model.plain_english:
            sections.append(("plain english", model.plain_english))
        if model.supersedes_label:
            sections.append(("supersedes", model.supersedes_label))
        if model.convergence_banner:
            sections.append(("consensus", model.convergence_banner))
    return InspectorContent(
        kind=kind,
        key=model.node_id,
        title=model.canonical_name,
        subtitle=f"conf {model.confidence:.2f} · {fmt_tokens(model.full_tokens)} tok · {model.provenance}",
        glyph=GLYPH.get(kind, "■"),
        kind_color_key=kind,
        badges=badges,
        body=(model.full_value or model.plain_english or "").strip(),
        sections=sections,
        hint="" if not compact else PEEK_HINT,
    )


def inspector_from_session_layer(report: dict, layer: Any) -> InspectorContent:
    """Content for one X-ray layer (`session_xray.Layer`) of an `inspect_session_context` report."""
    from context_palace.session_xray import LAYER_BLURB, layer_text, split_utilisation

    split = split_utilisation(report)
    pct = split.get(layer.key, {}).get("fraction", 0.0) * 100
    return InspectorContent(
        kind=layer.key,
        key=layer.key,
        title=layer.label,
        subtitle=f"~{fmt_tokens(layer.tokens)} tok · {pct:.1f}% of window · {layer.summary}",
        glyph="▤",
        kind_color_key="fact",
        badges=[] if layer.present else ["empty"],
        body=layer_text(report, layer.key),
        sections=[("what is this", LAYER_BLURB.get(layer.key, ""))],
        hint="↑↓ layer · pgup/pgdn scroll · y copy · esc close",
        quote=False,
        body_limit=400,
        section_limit=4,
    )


def _is_pill_tracked(pill: Any) -> bool:
    tracked_attr = getattr(pill, "tracked", None)
    if tracked_attr is not None:
        return bool(tracked_attr)
    return bool(getattr(pill, "tracked_node_id", None) or getattr(pill, "tracked_name", None))


def inspector_from_pill(
    pill: Any,
    *,
    custom_name: Optional[str] = None,
    kind_override: Optional[str] = None,
) -> InspectorContent:
    """Content for one disconnected X-Ray `KnowledgePill` (or duck-typed pill object)."""
    raw_kind = kind_override or getattr(pill, "kind", None) or "fact"
    kind = raw_kind if raw_kind in KIND_COLORS["dark"] else "fact"
    tracked = _is_pill_tracked(pill)
    pinned = bool(getattr(pill, "pinned", False))
    badges = (["● TRACKED"] + (["● PINNED"] if pinned else [])) if tracked else ["○ EPHEMERAL"]
    tokens = int(getattr(pill, "tokens", 1) or 1)
    origin = getattr(pill, "origin", "") or ""
    tracked_name = getattr(pill, "tracked_name", None)
    suggested_slug = getattr(pill, "suggested_slug", "") or ""
    pill_title = getattr(pill, "title", "") or ""
    title = custom_name or tracked_name or pill_title
    block_name = custom_name or tracked_name or suggested_slug
    what_it_is = getattr(pill, "what_it_is", "") or ""
    content = getattr(pill, "content", "") or ""
    pill_id = getattr(pill, "pill_id", None) or title
    return InspectorContent(
        kind=kind,
        key=str(pill_id),
        title=title,
        subtitle=f"{kind} · ~{fmt_tokens(tokens)} tok · {origin}",
        glyph=GLYPH.get(kind, "■"),
        kind_color_key=kind,
        badges=badges,
        body=content,
        sections=[
            ("what this pill is", what_it_is),
            (
                "block name & provenance",
                f"name: {block_name}\n"
                f"origin: {origin}\n"
                f"kind: [t] ◆ Belief  ✦ Idea  ▲ Decision  ■ Fact  ✕ Conflict",
            ),
        ],
        hint="[space] track ● · [n] name (~10w) · [p] pin · [w] raw",
        quote=False,
        body_limit=400,
        section_limit=6,
    )


def _title_lines(c: InspectorContent, tw: int) -> List[str]:
    """Wrap `c.title` up to 2 header lines when it exceeds the single-line `name_w`."""
    tag = c.kind.upper()
    name_w = tw - 2 - (len(tag) + 1 if len(c.title) + 2 + len(tag) + 1 <= tw else 0)
    if len(c.title) <= name_w:
        return [c.title]
    return _wrap_lines(c.title, max(1, name_w), 2)


def inspector_scroll_max(c: InspectorContent, width: int, height: int, border: bool = True) -> int:
    """Largest useful `scroll` for `render_inspector(c, width, height, ...)`."""
    width = max(12, width)
    inset = 2 if border else 0
    tw = max(8, width - 2 * inset)
    rows = _rows(c, tw, False)
    fixed = 2 + len(_title_lines(c, tw)) + (1 if c.hint else 0)
    mid_h = max(height, fixed + (2 if border else 0) + 1) - fixed - (2 if border else 0)
    return max(0, len(rows) - mid_h)


# --------------------------------------------------------------------------- layout + render
def _crop(s: str, w: int) -> str:
    return s if len(s) <= w else s[: max(0, w - 1)] + "…"


def _rows(c: InspectorContent, tw: int, compact: bool) -> List[Tuple[str, str]]:
    """Scrollable middle rows as (style key, text)."""
    rows: List[Tuple[str, str]] = []
    if c.body:
        body = f"“{c.body}”" if c.quote else c.body
        limit = c.body_limit if c.body_limit is not None else (_COMPACT_BODY_LINES if compact else _FULL_BODY_LINES)
        rows += [("body", ln) for ln in _wrap_lines(body.replace("\n", " ") if compact else body, tw, limit)]
    else:
        rows.append(("dim", "(no value)"))
    if not compact:
        for title, text in c.sections:
            rows.append(("sep", ""))
            rows.append(("head", title.upper()))
            rows += [("dim", ln) for ln in _wrap_lines(text, tw, c.section_limit or _SECTION_LINES)]
    return rows


def inspector_height(c: InspectorContent, width: int, compact: bool = True) -> int:
    """Natural card height (border included) for `render_inspector(..., height=None)`."""
    tw = max(8, max(12, width) - 4)
    fixed = 2 + len(_title_lines(c, tw)) + (1 if c.hint else 0)
    return len(_rows(c, tw, compact)) + fixed + 2


def render_inspector(
    c: InspectorContent,
    width: int,
    height: Optional[int],
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    *,
    compact: bool = False,
    scroll: int = 0,
    border: bool = True,
) -> Text:
    """Boxed card: glyph + name, conf/tokens/provenance line, value text, hint line."""
    width = max(12, width)
    inset = 2 if border else 0
    tw = max(8, width - 2 * inset)
    rows = _rows(c, tw, compact)
    title_lines = _title_lines(c, tw)
    fixed = 2 + len(title_lines) + (1 if c.hint else 0)
    natural = len(rows) + fixed + (2 if border else 0)
    h = natural if height is None else max(fixed + (2 if border else 0) + 1, height)
    mid_h = h - fixed - (2 if border else 0)
    scroll = max(0, min(scroll, max(0, len(rows) - mid_h)))
    rows = rows[scroll: scroll + mid_h]

    palette = KIND_COLORS[mode].get(c.kind_color_key) or KIND_COLORS[mode]["fact"]
    gc = palette[4]
    g = CellGrid(width, h, Style(color=ink, bgcolor=bg))
    g.fill(0, 0, width, h, _st(ink, bg))
    x0, y = inset, (1 if border else 0)
    if border:
        bs = _st(gc, bg)
        g.put(0, 0, "╭" + "─" * (width - 2) + "╮", bs)
        for yy in range(1, h - 1):
            g.put(0, yy, "│", bs)
            g.put(width - 1, yy, "│", bs)
        g.put(0, h - 1, "╰" + "─" * (width - 2) + "╯", bs)

    # header: glyph + name (up to 2 wrapped lines), kind tag right-aligned when single line fits
    tag = c.kind.upper()
    g.put(x0, y, c.glyph, _st(gc, bg, True))
    show_tag = len(title_lines) == 1 and len(c.title) + 2 + len(tag) + 1 <= tw
    name_w = max(1, tw - 2 - (len(tag) + 1 if show_tag else 0))
    for idx, tline in enumerate(title_lines):
        g.put(x0 + 2, y + idx, _crop(tline, name_w), _st(ink, bg, True))
    if show_tag:
        g.put(x0 + tw - len(tag), y, tag, _st(gc, bg, True))
    y += len(title_lines)
    sub = c.subtitle + ("  " + "  ".join(c.badges) if c.badges else "")
    g.put(x0, y, _crop(sub, tw), _st(ink45, bg))
    y += 1
    sep = _st(ink16, bg)
    g.put(x0, y, "┄" * tw, sep)
    y += 1
    for kind, text in rows:
        if kind == "sep":
            g.put(x0, y, "┄" * tw, sep)
        elif kind == "head":
            g.put(x0, y, text, _st(ink45, bg, True))
        elif kind == "dim":
            g.put(x0, y, _crop(text, tw), _st(ink45, bg))
        else:
            g.put(x0, y, _crop(text, tw), _st(ink, bg))
        y += 1
    if c.hint:
        g.put(x0, h - 1 - (1 if border else 0), _crop(c.hint, tw), _st(ink45, bg))
    return g.to_text()
