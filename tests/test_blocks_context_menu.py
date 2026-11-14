"""Right-click / keyboard context menu on the Blocks tab."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Tuple

import pytest

textual = pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from context_palace.context_menu import ContextMenu  # noqa: E402
from textual.events import MouseDown  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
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
    w, h = widget.size
    for y in range(h):
        for x in range(w):
            meta = getattr(widget.get_style_at(x, y), "meta", None) or {}
            if meta.get(key) == value:
                return (x, y)
    return None


def _brick_xy(scr: BlocksScreen, ci: int, bi: int) -> Tuple[int, int]:
    xy = _find(scr.query_one("#blocks-lake"), "block", f"{ci}:{bi}")
    assert xy is not None
    return xy


async def _right_click(pilot: Any, widget: str, offset: Tuple[int, int]) -> None:
    await pilot._post_mouse_events([MouseDown], widget, offset, button=3)
    await pilot.pause()


def _open_menus(scr: BlocksScreen) -> list:
    return [m for m in scr.query(ContextMenu) if m.is_open]


def _labels(menu: ContextMenu) -> list:
    return [str(o.prompt) for o in menu.options]


def test_right_click_brick_opens_menu_without_detail_modal(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        x, y = _brick_xy(scr, 0, 0)
        await _right_click(pilot, "#blocks-lake", (x, y))
        seen["screen"] = type(app.screen).__name__
        menus = _open_menus(scr)
        seen["n"] = len(menus)
        seen["labels"] = _labels(menus[0]) if menus else []
        seen["sel"] = scr.sel
        await pilot.press("escape")
        await pilot.pause()
        scr.sel = (0, 0)
        # A full right-button click must not select/open anything either (only the MouseDown opens the menu).
        await pilot.click("#blocks-lake", offset=(x, y), button=3)
        await pilot.pause()
        seen["screen_after_click"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "BlocksScreen"
    assert seen["screen_after_click"] == "BlocksScreen"
    assert seen["n"] == 1
    assert seen["labels"][:3] == ["Open", "Grab", "Summary"]
    assert seen["labels"][3] in ("Pin", "Unpin")
    assert seen["labels"][4:] == ["Inject", "Evict"]
    assert seen["sel"] == (0, 0)


def test_choose_pin_toggles_pin_in_lake(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        x, y = _brick_xy(scr, 0, 0)
        b = scr.courses[0][0].block
        seen["before"] = bool(demo["lake"].get_concept(b.name).pinned)
        await _right_click(pilot, "#blocks-lake", (x, y))
        menu = scr.query_one(ContextMenu)
        idx = next(i for i, o in enumerate(menu.options) if o.id == "pin")
        menu.highlighted = idx
        await pilot.press("enter")
        await pilot.pause()
        seen["after"] = bool(demo["lake"].get_concept(b.name).pinned)
        seen["menus"] = len(_open_menus(scr))
        seen["focused"] = app.screen.focused

    _run(demo, scenario)
    assert seen["after"] is (not seen["before"])
    assert seen["menus"] == 0
    assert seen["focused"] is None


def test_escape_closes_then_down_moves_selection(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        x, y = _brick_xy(scr, 0, 0)
        await _right_click(pilot, "#blocks-lake", (x, y))
        assert len(_open_menus(scr)) == 1
        await pilot.press("escape")
        await pilot.pause()
        seen["menus"] = len(_open_menus(scr))
        seen["screen"] = type(app.screen).__name__
        scr.set_focus(None)
        before = scr.sel
        await pilot.press("down")
        await pilot.pause()
        seen["moved"] = scr.sel != before or len(scr.courses) == 1

    _run(demo, scenario)
    assert seen["menus"] == 0
    assert seen["screen"] == "BlocksScreen"
    assert seen["moved"]


def test_click_outside_closes_menu(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        x, y = _brick_xy(scr, 0, 0)
        await _right_click(pilot, "#blocks-lake", (x, y))
        assert len(_open_menus(scr)) == 1
        await pilot.click("#blocks-header", offset=(1, 0))
        await pilot.pause()
        seen["menus"] = len(_open_menus(scr))

    _run(demo, scenario)
    assert seen["menus"] == 0


def test_keyboard_dot_opens_menu_at_selected_brick(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        await pilot.press(".")
        await pilot.pause()
        menus = _open_menus(scr)
        seen["n"] = len(menus)
        if menus:
            seen["labels"] = _labels(menus[0])
            lake = scr.query_one("#blocks-lake")
            bx, by = _brick_xy(scr, *scr.sel)
            seen["near"] = (abs(menus[0].region.x - (lake.region.x + bx)) <= 3, menus[0].region.y >= 0 and menus[0].region.bottom <= app.screen.size.height)
        await pilot.press("escape")
        await pilot.pause()
        seen["closed"] = len(_open_menus(scr)) == 0

    _run(demo, scenario)
    assert seen["n"] == 1
    assert seen["labels"][0] == "Open"
    assert seen["near"] == (True, True)
    assert seen["closed"]


def test_right_click_well_opens_well_menu(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        if not scr.wells:
            seen["skip"] = True
            return
        agent = scr.wells[0].agent_id
        xy = _find(scr.query_one("#blocks-windows"), "well", agent)
        assert xy is not None
        await _right_click(pilot, "#blocks-windows", xy)
        menus = _open_menus(scr)
        seen["labels"] = _labels(menus[0]) if menus else []
        await pilot.press("escape")
        await pilot.pause()

    _run(demo, scenario)
    if not seen.get("skip"):
        assert seen["labels"] == ["Read X-Ray", "Compact", "Undo", "Transplant"]
