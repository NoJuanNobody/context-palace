"""
Layout hardening for the `[b] Blocks` view: no wrapping / overflow / crashes at 200x52, 160x45,
120x40 and 100x30 in both themes, theme flips with `k`, and degenerate inputs (tiny widths, 0/1 windows,
0 blocks) for the pure renderers.
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any, Awaitable, Callable, List

import pytest
from rich.color import Color
from rich.console import Console
from rich.text import Text

from context_palace.blocks import (
    KIND_COLORS,
    Block,
    Well,
    layout_wall,
    render_lake,
    render_wells,
)

pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp, get_theme  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402

SIZES = [(200, 52), (160, 45), (120, 40), (100, 30)]
THEMES = ["dark", "light"]
PAL = {
    "dark": dict(mode="dark", bg="#0b0d0c", ink="#e8efe6", ink45="#7d857f", ink16="#2a2f2c"),
    "light": dict(mode="light", bg="#e8efe6", ink="#1c1c1c", ink45="#8c908b", ink16="#c7cdc6"),
}


@pytest.fixture
def comps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _run(comps: dict, size: tuple, theme: str, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]]) -> None:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode=theme)

    async def _go() -> None:
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            await pilot.pause()
            assert isinstance(app.screen, BlocksScreen)
            await scenario(app, pilot)

    asyncio.run(_go())


def _lines(renderable: Any, width: int) -> List[str]:
    c = Console(width=width, record=True, file=io.StringIO(), color_system=None)
    c.print(renderable)
    return c.export_text().rstrip("\n").split("\n")


def _hexes(text: Text, attr: str) -> set:
    out = set()
    for span in text.spans:
        st = span.style
        col = getattr(st, attr, None) if not isinstance(st, str) else None
        if col is not None:
            out.add(col.get_truecolor().hex)
    return out


def _check_fits(scr: BlocksScreen) -> None:
    lake_pane = scr.query_one("#blocks-lake-pane")
    win_pane = scr.query_one("#blocks-win-pane")
    for sid, pane in (("#blocks-lake", lake_pane), ("#blocks-windows", win_pane)):
        st = scr.query_one(sid)
        text = st.content
        rows = text.plain.split("\n")
        assert max(len(r) for r in rows) <= pane.content_size.width, f"{sid} wider than its pane"
        assert st.size.width <= pane.content_size.width
        assert st.size.height == len(rows), f"{sid} wrapped ({st.size.height} rows for {len(rows)} lines)"
    # the windows column must fit its pane vertically too (nothing silently clipped)
    assert scr.query_one("#blocks-windows").size.height <= win_pane.content_size.height
    th = get_theme(scr.theme_name)
    assert len(_lines(scr._header(th), scr.query_one("#blocks-header").content_size.width)) == 2
    assert len(_lines(scr._footer(th), scr.query_one("#blocks-footer").content_size.width)) == 1
    # 3 lines normally; carrying a block adds the second ([s] summary) drop-preview line
    expected = 4 if scr.grabbed is not None else 3
    insp = scr.query_one("#blocks-inspector")
    assert len(_lines(scr._inspector(th), insp.content_size.width)) == expected <= insp.content_size.height


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_blocks_screen_fits_without_wrapping(comps: dict, size: tuple, theme: str) -> None:
    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        assert scr.has_class("theme-light") == (theme == "light")
        _check_fits(scr)
        # target marker: the targeted well is drawn with the double-line frame (or a reversed `[n]` chip)
        assert "╔" in scr.query_one("#blocks-windows").content.plain
        # selected marker: the selected brick is painted with the ink colour as background
        th = get_theme(theme)
        assert th.ink.lower() in {h.lower() for h in _hexes(scr.query_one("#blocks-lake").content, "bgcolor")}
        # moving the selection and re-rendering keeps everything inside the panes
        await pilot.press("down", "right", "space")
        await pilot.pause()
        _check_fits(scr)
        await pilot.press("escape")

    _run(comps, size, theme, scenario)


@pytest.mark.parametrize("start", THEMES)
@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_theme_flip_switches_class_and_brick_palette(comps: dict, size: tuple, start: str) -> None:
    other = "light" if start == "dark" else "dark"

    def brick_bgs(scr: BlocksScreen) -> set:
        return {h.lower() for h in _hexes(scr.query_one("#blocks-lake").content, "bgcolor")}

    def palette(mode: str) -> set:
        return {c.lower() for k in KIND_COLORS[mode].values() for c in (k[0], k[2])}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        before = brick_bgs(scr)
        assert before & palette(start) and not before & (palette(other) - palette(start))
        await pilot.press("k")
        await pilot.pause()
        await pilot.pause()
        assert scr.has_class("theme-light") == (other == "light")
        after = brick_bgs(scr)
        assert after & palette(other) and not after & (palette(start) - palette(other))
        # windows column recoloured too: ink-45 of the old theme must be gone
        win = scr.query_one("#blocks-windows").content
        old45, new45 = get_theme(start).ink_45.lower(), get_theme(other).ink_45.lower()
        fg = {h.lower() for h in _hexes(win, "color")}
        assert new45 in fg and old45 not in fg
        _check_fits(scr)
        await pilot.press("k")
        await pilot.pause()
        await pilot.pause()
        assert scr.has_class("theme-light") == (start == "light")
        assert brick_bgs(scr) & palette(start)

    _run(comps, size, start, scenario)


@pytest.mark.parametrize("width", [20, 30, 41, 60])
@pytest.mark.parametrize("height", [3, 8, 12])
@pytest.mark.parametrize("theme", THEMES)
def test_renderers_survive_tiny_panes(width: int, height: int, theme: str) -> None:
    p = PAL[theme]
    args = (p["mode"], p["bg"], p["ink"], p["ink45"], p["ink16"])
    blocks = [Block(f"n{i}", f"concept_{i}_with_a_long_name", "belief", "architecture", 40 * (i + 1), 0.9,
                    i == 0, 1000.0 + i, i % 2 == 0) for i in range(12)]
    wells = [Well(str(i + 1), f"agent-number-{i}", "some-model-9000", 10_000 * (i + 1), 100_000,
                  [blocks[0].name]) for i in range(6)]
    by_name = {b.name: b for b in blocks}
    courses = layout_wall(blocks, max(12, width - 10))
    lake = render_lake(courses, width, height, *args, selected=(0, 0), lifted_node_id=blocks[1].node_id)
    assert all(len(r) <= width for r in lake.plain.split("\n"))
    for ww in (wells, wells[:1], wells[:2], []):
        for target in ("1", "6", None):
            t = render_wells(ww, by_name, width, height, *args, target_key=target, ghost=blocks[2])
            rows = t.plain.split("\n")
            assert len(rows) == height and all(len(r) <= width for r in rows)


@pytest.mark.parametrize("theme", THEMES)
def test_empty_lake_and_window_counts(theme: str) -> None:
    p = PAL[theme]
    args = (p["mode"], p["bg"], p["ink"], p["ink45"], p["ink16"])
    assert "lake is empty" in render_lake([], 60, 10, *args).plain
    assert "no live agent windows" in render_wells([], {}, 40, 20, *args).plain
    one = [Well("1", "solo", "m", 90, 100)]
    t = render_wells(one, {}, 50, 20, *args, target_key="1").plain
    assert "╔" in t and "COMPACT NOW" in t and "more windows" not in t


def test_narrow_windows_pane_uses_fewer_wells_and_compact_rows() -> None:
    p = PAL["dark"]
    args = (p["mode"], p["bg"], p["ink"], p["ink45"], p["ink16"])
    wells = [Well(str(i + 1), f"agent-{i}", "model", 10 * (i + 1), 100) for i in range(4)]
    narrow = render_wells(wells, {}, 31, 16, *args, target_key="1").plain.split("\n")
    wide = render_wells(wells, {}, 71, 38, *args, target_key="1").plain.split("\n")
    assert sum(r.count("╔") + r.count("╭") + r.count("┏") for r in narrow) == 1
    assert sum(r.count("╔") + r.count("╭") + r.count("┏") for r in wide) == 3
    assert any(r.startswith("[4]") for r in narrow) and any(r.startswith("[2]") for r in narrow)
    assert all(len(r) <= 31 for r in narrow)
    # the compact rows sit below the wells: no row of the compact list is drawn over a well frame
    sep = next(i for i, r in enumerate(narrow) if r.startswith("─"))
    assert not any("║" in r or "│" in r for r in narrow[sep:])
