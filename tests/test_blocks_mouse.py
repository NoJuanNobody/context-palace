"""Mouse interaction tests for BlocksScreen: click-select, click-open, click-well, keyboard-grab + click, and drag-and-drop."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Tuple

import pytest

textual = pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from textual.events import MouseMove  # noqa: E402
from context_palace.tui_app import BlockDetailScreen, BlocksScreen, ContextPalaceApp  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))  # dnd writes capsule sidecars under ~/.context_palace
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _run(comps: dict, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]]) -> None:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode="light")

    async def _go() -> None:
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())


def _find(widget: Any, key: str, value: Any) -> Optional[Tuple[int, int]]:
    """Widget-relative (x, y) of the first cell whose Rich style meta[key] == value."""
    w, h = widget.size
    for y in range(h):
        for x in range(w):
            meta = getattr(widget.get_style_at(x, y), "meta", None) or {}
            if meta.get(key) == value:
                return (x, y)
    return None


def _brick_xy(scr: BlocksScreen, ci: int, bi: int) -> Tuple[int, int]:
    xy = _find(scr.query_one("#blocks-lake"), "block", f"{ci}:{bi}")
    assert xy is not None, f"brick {ci}:{bi} not rendered"
    return xy


def _well_xy(scr: BlocksScreen, agent_id: str) -> Tuple[int, int]:
    xy = _find(scr.query_one("#blocks-windows"), "well", agent_id)
    assert xy is not None, f"well {agent_id} not rendered"
    return xy


def _other_brick(scr: BlocksScreen) -> Tuple[int, int]:
    for ci, course in enumerate(scr.courses):
        for bi in range(len(course)):
            if (ci, bi) != scr.sel and _find(scr.query_one("#blocks-lake"), "block", f"{ci}:{bi}"):
                return ci, bi
    raise AssertionError("no second visible brick")


async def _drag_to(pilot: Any, widget: str, offset: Tuple[int, int]) -> None:
    """Move with the primary button held (Pilot.hover hardcodes button=0; real terminals report button=1 mid-drag)."""
    await pilot._post_mouse_events([MouseMove], widget, offset, button=1)
    await pilot.pause()


def _injected(demo: dict, agent_id: str) -> list:
    return list(demo["lake"].get_agent_session(agent_id).metadata.get("injected_concepts", []))


def test_click_brick_selects_it(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _other_brick(scr)
        x, y = _brick_xy(scr, ci, bi)
        await pilot.click("#blocks-lake", offset=(x, y))
        await pilot.pause()
        seen["want"] = (ci, bi)
        seen["sel"] = scr.sel
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["sel"] == seen["want"]
    assert seen["screen"] == "BlocksScreen"


def test_click_selected_brick_opens_detail_and_escape_returns(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _other_brick(scr)
        x, y = _brick_xy(scr, ci, bi)
        await pilot.click("#blocks-lake", offset=(x, y))
        await pilot.pause()
        seen["after_first"] = type(app.screen).__name__
        await pilot.click("#blocks-lake", offset=(x, y))
        await pilot.pause()
        seen["after_second"] = type(app.screen).__name__
        await pilot.press("escape")
        await pilot.pause()
        seen["after_escape"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["after_first"] == "BlocksScreen"
    assert seen["after_second"] == BlockDetailScreen.__name__
    assert seen["after_escape"] == "BlocksScreen"


def test_click_well_sets_target(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        seen["multi"] = len(scr.wells) >= 2
        other = next(w for w in scr.wells if w.key != scr.target_key)
        x, y = _well_xy(scr, other.agent_id)
        await pilot.click("#blocks-windows", offset=(x, y))
        await pilot.pause()
        seen["want"] = other.key
        seen["target"] = scr.target_key
        seen["grabbed"] = scr.grabbed

    _run(demo, scenario)
    assert seen["multi"]
    assert seen["target"] == seen["want"]
    assert seen["grabbed"] is None


def test_keyboard_grab_then_click_well_injects(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        seen["block"] = scr.selected_block().name
        seen["agent"] = scr.wells[-1].agent_id
        await pilot.press("space")
        assert scr.grabbed is not None
        x, y = _well_xy(scr, seen["agent"])
        await pilot.click("#blocks-windows", offset=(x, y))
        await pilot.pause()
        seen["grabbed"] = scr.grabbed

    _run(demo, scenario)
    assert seen["grabbed"] is None
    assert seen["block"] in _injected(demo, seen["agent"])


def test_mouse_drag_brick_onto_well_injects(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _other_brick(scr)
        seen["block"] = scr.courses[ci][bi].block.name
        seen["agent"] = scr.wells[-1].agent_id
        bx, by = _brick_xy(scr, ci, bi)
        wx, wy = _well_xy(scr, seen["agent"])
        await pilot.mouse_down("#blocks-lake", offset=(bx, by))
        await _drag_to(pilot, "#blocks-windows", (wx, wy))
        seen["dragging"] = scr._mouse_dragging
        seen["grabbed_mid"] = scr.grabbed is not None
        await pilot.mouse_up("#blocks-windows", offset=(wx, wy))
        await pilot.pause()
        seen["grabbed_end"] = scr.grabbed
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["dragging"] and seen["grabbed_mid"]
    assert seen["grabbed_end"] is None and seen["screen"] == "BlocksScreen"
    assert seen["block"] in _injected(demo, seen["agent"])


def test_mouse_drag_released_over_empty_space_cancels(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        seen["before"] = {w.agent_id: _injected(demo, w.agent_id) for w in scr.wells}
        ci, bi = _other_brick(scr)
        bx, by = _brick_xy(scr, ci, bi)
        lake = scr.query_one("#blocks-lake")
        empty = next((x, y) for y in range(lake.size.height) for x in range(lake.size.width)
                     if not (getattr(lake.get_style_at(x, y), "meta", None) or {}).get("block"))
        await pilot.mouse_down("#blocks-lake", offset=(bx, by))
        await _drag_to(pilot, "#blocks-lake", empty)
        seen["dragging"] = scr._mouse_dragging
        await pilot.mouse_up("#blocks-lake", offset=empty)
        await pilot.pause()
        seen["grabbed"] = scr.grabbed
        seen["still_dragging"] = scr._mouse_dragging

    _run(demo, scenario)
    assert seen["dragging"]
    assert seen["grabbed"] is None and not seen["still_dragging"]
    for agent, injected in seen["before"].items():
        assert _injected(demo, agent) == injected


def test_click_right_after_a_drag_is_ignored(demo: dict) -> None:
    """A drag released over another brick may be followed by a Click there; it must not select or open it."""
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _other_brick(scr)
        bx, by = _brick_xy(scr, ci, bi)
        sel_before = scr.sel
        sx, sy = _brick_xy(scr, *sel_before)
        await pilot.mouse_down("#blocks-lake", offset=(bx, by))
        await _drag_to(pilot, "#blocks-lake", (sx, sy))
        await pilot.mouse_up("#blocks-lake", offset=(sx, sy))
        await pilot.pause()
        seen["sel_after_drag"] = scr.sel
        scr.action_click_block(*sel_before)  # the trailing Click a real terminal can deliver
        await pilot.pause()
        seen["sel"] = scr.sel
        seen["screen"] = type(app.screen).__name__
        seen["dragged"] = (ci, bi)

    _run(demo, scenario)
    assert seen["screen"] == "BlocksScreen"
    assert seen["sel"] == seen["sel_after_drag"] == seen["dragged"]
