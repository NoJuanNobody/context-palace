"""Hover tooltip tests for BlocksScreen."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

textual = pytest.importorskip("textual")
from context_palace.blocks_widgets import HoverTip  # noqa: E402
from context_palace.cli import _load_components  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from textual.events import MouseMove  # noqa: E402
from tests.test_blocks_mouse import _brick_xy, _other_brick  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402

LONG = "an_extraordinarily_long_concept_name_for_tooltip_testing"


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(BlocksScreen, "TIP_DELAY", 0.01)
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _run(comps: dict, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]]) -> None:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode="dark")

    async def _go() -> None:
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())


async def _hover(pilot: Any, xy: Any) -> None:
    await pilot._post_mouse_events([MouseMove], "#blocks-lake", xy, button=0)
    await pilot.pause(0.15)


def _pick(scr: BlocksScreen, long: bool) -> tuple:
    """Pick a visible, unselected brick; optionally give it a long (truncated) name."""
    ci, bi = _other_brick(scr)
    if long:
        scr.courses[ci][bi].block.name = LONG
        scr.render_all()
    return ci, bi


def test_tip_shows_full_name_for_truncated_brick(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _pick(scr, long=True)
        await pilot.pause()
        await _hover(pilot, _brick_xy(scr, ci, bi))
        tip = scr.query_one(HoverTip)
        seen["shown"], seen["text"] = tip.display, tip.text

    _run(demo, scenario)
    assert seen["shown"] and seen["text"] == LONG


def test_no_tip_for_short_name(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _pick(scr, long=False)
        await _hover(pilot, _brick_xy(scr, ci, bi))
        seen["shown"] = scr.query_one(HoverTip).display

    _run(demo, scenario)
    assert not seen["shown"]


def test_tip_hidden_on_mouse_down(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        ci, bi = _pick(scr, long=True)
        await pilot.pause()
        xy = _brick_xy(scr, ci, bi)
        await _hover(pilot, xy)
        seen["before"] = scr.query_one(HoverTip).display
        await pilot.mouse_down("#blocks-lake", offset=xy)
        await pilot.pause()
        seen["after"] = scr.query_one(HoverTip).display

    _run(demo, scenario)
    assert seen["before"] and not seen["after"]
