"""Unit tests for `xray_pill_view`, 10-word block widths, and `inspector_from_pill`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

from rich.text import Text

from context_palace.blocks import (
    GLYPH,
    KIND_COLORS,
    LABEL_W,
    MAX_W,
    MIN_W,
    Block,
    brick_width,
    layout_wall,
)
from context_palace.inspector import (
    InspectorContent,
    inspector_from_block,
    inspector_from_pill,
    inspector_height,
    inspector_scroll_max,
    render_inspector,
)
from context_palace.xray_pill_view import (
    PillWallLayout,
    PlacedPill,
    layout_pill_wall,
    navigate_pill_wall,
    render_pill_wall,
)

DARK = dict(mode="dark", bg="#0d1210", ink="#d8e6df", ink45="#7a9086", ink16="#232e29")
LIGHT = dict(mode="light", bg="#fbfaf6", ink="#1a1f1c", ink45="#7b807a", ink16="#c7cdc6")


def _pill(
    pill_id: str,
    title: str,
    *,
    group: str = "RESUMPTION FRAME & USER REQUESTS",
    kind: str = "idea",
    summary: str = "idea · 42t · L0",
    content: str = "Exact pill excerpt text.",
    what_it_is: str = "Explains why this segment sits in the window.",
    tokens: int = 42,
    origin: str = "checkpoint · step 12",
    suggested_slug: str = "compaction resumption frame context window",
    tracked_node_id: Optional[str] = None,
    tracked_name: Optional[str] = None,
    pinned: bool = False,
    with_tracked_prop: bool = True,
) -> Any:
    class _DuckPill:
        def __init__(self) -> None:
            self.pill_id = pill_id
            self.stratum = "checkpoint"
            self.group = group
            self.kind = kind
            self.title = title
            self.summary = summary
            self.content = content
            self.what_it_is = what_it_is
            self.tokens = tokens
            self.origin = origin
            self.suggested_slug = suggested_slug
            self.tracked_node_id = tracked_node_id
            self.tracked_name = tracked_name
            self.pinned = pinned
            self.turn_id = None
            self.fidelity = "full"

        @property
        def tracked(self) -> bool:
            return bool(self.tracked_node_id or self.tracked_name)

    if with_tracked_prop:
        return _DuckPill()
    return SimpleNamespace(
        pill_id=pill_id,
        stratum="checkpoint",
        group=group,
        kind=kind,
        title=title,
        summary=summary,
        content=content,
        what_it_is=what_it_is,
        tokens=tokens,
        origin=origin,
        suggested_slug=suggested_slug,
        tracked_node_id=tracked_node_id,
        tracked_name=tracked_name,
        pinned=pinned,
        turn_id=None,
        fidelity="full",
    )


def _cell_styles(text: Text) -> List[List[Tuple[str, Any]]]:
    """Expand a Rich `Text` into per-line lists of `(char, style)`."""
    from rich.style import Style

    out: List[List[Tuple[str, Any]]] = []
    for line in text.split("\n"):
        base = line.style if isinstance(line.style, Style) else Style.null()
        row: List[Tuple[str, Any]] = [(ch, base) for ch in line.plain]
        for sp in line._spans:
            st = sp.style if isinstance(sp.style, Style) else Style.parse(sp.style)
            for i in range(max(0, sp.start), min(len(line.plain), sp.end)):
                row[i] = (line.plain[i], row[i][1] + st)
        out.append(row)
    return out


# --------------------------------------------------------------------------- blocks & inspector 10-word support
def test_blocks_label_w_supports_ten_word_names_without_breaking_max_w() -> None:
    assert MIN_W == 12 and MAX_W == 46
    assert LABEL_W == 76
    assert brick_width(10**9) == MAX_W

    ten_word_name = "Continuing work on task after losing full conversation history summary"
    b = Block(
        node_id="n-10w",
        name=ten_word_name,
        kind="idea",
        category="task",
        tokens=40,
        confidence=0.9,
        pinned=False,
        updated_at=0.0,
        hot=True,
    )
    assert len(ten_word_name) == 70
    assert b.width == 74  # len + 4 <= LABEL_W (76)

    narrow = layout_wall([b], 50)
    assert narrow[0][0].w == 50  # clamped cleanly on narrow walls


def test_inspector_wraps_long_ten_word_title_and_keeps_short_title_unchanged() -> None:
    short = InspectorContent(
        kind="belief",
        key="k1",
        title="auth-flow",
        subtitle="conf 0.92 · 1.2K tok · lake",
        glyph="◆",
        kind_color_key="belief",
        body="Short body",
        hint="⏎ open",
    )
    # Single-line title keeps fixed=4 (with hint) + 2 border + 1 body = 7
    assert inspector_height(short, 54, compact=True) == 7

    ten_word = "Continuing work on task after losing full conversation history summary"
    long_c = InspectorContent(
        kind="idea",
        key="k2",
        title=ten_word,
        subtitle="idea · ~42t · checkpoint",
        glyph="✦",
        kind_color_key="idea",
        body="Full compaction frame body text.",
        hint="[space] track ● · [n] name (~10w) · [p] pin · [w] raw",
    )
    # On width=54, tw=50, name_w=48, so 70-char title wraps to 2 header lines (+1 row vs short)
    assert inspector_height(long_c, 54, compact=True) == 8
    rendered = render_inspector(long_c, 54, None, **DARK, compact=True).plain
    assert "Continuing work on task after losing full" in rendered
    assert "conversation history summary" in rendered
    assert all(len(ln) == 54 for ln in rendered.splitlines())

    # Scroll max respects the 2-line title header height
    scroll_max = inspector_scroll_max(long_c, 54, 10)
    scrolled = render_inspector(long_c, 54, 10, **DARK, compact=False, scroll=scroll_max).plain
    assert all(len(ln) == 54 for ln in scrolled.splitlines())
    assert "[space] track" in scrolled


def test_inspector_from_pill_builds_ephemeral_and_tracked_cards() -> None:
    eph = _pill("p1", "Compaction Resumption Frame", kind="idea", pinned=False)
    c_eph = inspector_from_pill(eph)
    assert c_eph.kind == "idea"
    assert c_eph.glyph == GLYPH["idea"]
    assert c_eph.title == "Compaction Resumption Frame"
    assert "○ EPHEMERAL" in c_eph.badges
    assert c_eph.subtitle == "idea · ~42 tok · checkpoint · step 12"
    assert c_eph.sections[0][0] == "what this pill is"
    assert c_eph.sections[1][0] == "block name & provenance"
    assert "name: compaction resumption frame context window" in c_eph.sections[1][1]
    assert "[space] track ●" in c_eph.hint

    trk = _pill(
        "p2",
        "Original Title",
        kind="belief",
        tracked_node_id="node-1",
        tracked_name="Tracked Ten Word Block Name For Spatial Wall Verification",
        pinned=True,
        with_tracked_prop=False,
    )
    c_trk = inspector_from_pill(trk, custom_name="Custom Override Ten Word Name Here For Testing", kind_override="decision")
    assert c_trk.kind == "decision"
    assert c_trk.glyph == GLYPH["decision"]
    assert c_trk.title == "Custom Override Ten Word Name Here For Testing"
    assert c_trk.badges == ["● TRACKED", "● PINNED"]
    assert "name: Custom Override Ten Word Name Here For Testing" in c_trk.sections[1][1]


# --------------------------------------------------------------------------- pill wall layout & navigation
def test_layout_pill_wall_groups_filters_and_adapts_height_and_columns() -> None:
    ten_word = "Continuing work on task after losing full conversation history summary"
    pills = [
        _pill("p1", "Session Goal", group="GROUP A", kind="idea"),
        _pill("p2", "Auth Decision", group="GROUP A", kind="decision", tracked_node_id="n2", tracked_name="Auth Decision"),
        _pill("p3", "Files Read", group="GROUP A", kind="fact"),
        _pill("p4", ten_word, group="GROUP B", kind="belief"),
        _pill("p5", "Conflict Alert", group="GROUP B", kind="conflict"),
    ]

    wide = layout_pill_wall(pills, 90, filter_mode="all")
    assert [g[0] for g in wide.groups] == ["GROUP A", "GROUP B"]
    assert wide.groups[0][1] == 0
    # Group A header=0, rule=1, pills start at y=2
    row0 = [pp for pp in wide.placed if pp.group_title == "GROUP A" and pp.row_idx == 0]
    assert len(row0) == 3  # 3 columns on 90-col wall for short pills
    assert all(pp.y == 2 and pp.h == 2 for pp in row0)
    assert all(a.x + a.w + 1 == b.x for a, b in zip(row0, row0[1:]))

    # Group B contains the 70-char ~10-word title -> wraps onto h=3
    b_pills = [pp for pp in wide.placed if pp.group_title == "GROUP B"]
    assert b_pills[0].h == 3
    assert b_pills[0].w < 90  # fits 2 columns on 90-col wall

    # Narrower wall drops to 1-2 columns cleanly within width
    narrow = layout_pill_wall(pills, 42, filter_mode="all")
    assert all(pp.x + pp.w <= 42 for pp in narrow.placed)
    assert all(pp.col_idx == 0 for pp in narrow.placed)

    # Filter modes
    trk = layout_pill_wall(pills, 90, filter_mode="tracked")
    assert [pp.pill.pill_id for pp in trk.placed] == ["p2"]
    eph = layout_pill_wall(pills, 90, filter_mode="ephemeral")
    assert [pp.pill.pill_id for pp in eph.placed] == ["p1", "p3", "p4", "p5"]


def test_navigate_pill_wall_directions_and_edges() -> None:
    pills = [
        _pill("p1", "One", group="G1"),
        _pill("p2", "Two", group="G1"),
        _pill("p3", "Three", group="G1"),
        _pill("p4", "Four", group="G2"),
        _pill("p5", "Five", group="G2"),
    ]
    layout = layout_pill_wall(pills, 90)
    assert navigate_pill_wall(layout, "p1", "right") == "p2"
    assert navigate_pill_wall(layout, "p1", "left") == "p1"
    assert navigate_pill_wall(layout, "p3", "right") == "p3"
    assert navigate_pill_wall(layout, "p1", "down") == "p4"
    assert navigate_pill_wall(layout, "p2", "down") == "p5"
    assert navigate_pill_wall(layout, "p5", "up") == "p2"
    assert navigate_pill_wall(layout, "p5", "down") == "p5"
    assert navigate_pill_wall(layout, "p3", "last") == "p5"
    assert navigate_pill_wall(layout, "p5", "first") == "p1"
    assert navigate_pill_wall(layout, None, "down") == "p1"

    empty = layout_pill_wall([], 90)
    assert navigate_pill_wall(empty, None, "right") is None


# --------------------------------------------------------------------------- pill wall rendering & click metadata
def test_render_pill_wall_colors_click_meta_and_ten_word_wrapping() -> None:
    ten_word = "Continuing work on task after losing full conversation history summary"
    pills = [
        _pill("p_sel", "Selected Pill", group="FRAME", kind="idea"),
        _pill("p_trk", "Tracked Belief", group="FRAME", kind="belief", tracked_node_id="n1", tracked_name="Tracked Belief"),
        _pill("p_eph", ten_word, group="FRAME", kind="decision"),
    ]
    layout = layout_pill_wall(pills, 90)
    text, eff_scroll = render_pill_wall(
        layout,
        selected_pill_id="p_sel",
        width=90,
        height=14,
        header_title="CHECKPOINT · 1/3 ● TRACKED",
        **DARK,
    )
    assert eff_scroll == 0
    plain = text.plain
    assert "CHECKPOINT · 1/3 ● TRACKED" in plain
    assert "FRAME" in plain
    assert "Selected Pill" in plain
    assert "Tracked Belief" in plain
    assert "Continuing work on task after losing" in plain
    assert "conversation history summary" in plain
    assert "○" in plain and "●" in plain

    grid = _cell_styles(text)
    body_top = 2
    for pp in layout.placed:
        kind = pp.pill.kind
        hb, hf, cb, cf, _ = KIND_COLORS["dark"][kind]
        expected_bg = (
            DARK["ink"]
            if pp.pill.pill_id == "p_sel"
            else (hb if pp.pill.tracked else cb)
        )
        for dy in range(pp.h):
            vy = body_top + pp.y + dy
            for dx in range(pp.w):
                ch, st = grid[vy][pp.x + dx]
                assert st.bgcolor is not None and st.bgcolor.name == expected_bg
                assert st.meta.get("@click") == ("screen.select_pill", (pp.pill.pill_id,))


def test_render_pill_wall_auto_scrolls_to_keep_selected_pill_visible() -> None:
    pills = [_pill(f"p{i}", f"Pill Item {i}", group=f"GROUP {i // 3}") for i in range(15)]
    layout = layout_pill_wall(pills, 90)
    text, eff_scroll = render_pill_wall(
        layout,
        selected_pill_id="p14",
        width=90,
        height=10,
        scroll=0,
        **LIGHT,
    )
    assert eff_scroll > 0
    assert "Pill Item 14" in text.plain
    assert len(text.plain.splitlines()) == 10
