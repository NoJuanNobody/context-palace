"""Command-palette provider tests for BlocksScreen."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable, List

import pytest

textual = pytest.importorskip("textual")
from context_palace.blocks_commands import BlocksCommands  # noqa: E402
from context_palace.cli import _load_components  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from textual.command import CommandPalette  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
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


async def _hits(scr: BlocksScreen, query: str) -> List[Any]:
    return [h async for h in BlocksCommands(scr).search(query)]


def test_search_block_jumps_and_clears_filter(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        target = next(b for b in scr._all_blocks if b.name == "auth_strategy")
        other = next(k for k in ("fact", "architecture", "constraint", "tool", "hook") if k != target.kind)
        scr.kind_filter = other
        scr.reload()
        scr.render_all()
        await pilot.pause()
        hits = await _hits(scr, "auth_strategy")
        seen["n"] = len(hits)
        hits[0].command()
        await pilot.pause()
        seen["filter"] = scr.kind_filter
        seen["sel"] = scr.sel_node_id
        seen["want"] = target.node_id

    _run(demo, scenario)
    assert seen["n"] >= 1
    assert seen["filter"] is None and seen["sel"] == seen["want"]


def test_search_windows_and_xray(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        other = next(w for w in scr.wells if w.key != scr.target_key)
        name = other.label or other.agent_id
        hits = await _hits(scr, name)
        win = next(h for h in hits if "X-Ray" not in str(h.text))
        win.command()
        await pilot.pause()
        seen["target"], seen["want"] = scr.target_key, other.key
        xr = next(h for h in await _hits(scr, "Read X-Ray") if name in str(h.text))
        xr.command()
        await pilot.pause(0.2)
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["target"] == seen["want"]
    assert seen["screen"] == "SessionXRayScreen"


def test_ctrl_p_opens_palette(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("ctrl+p")
        await pilot.pause()
        seen["palette"] = isinstance(app.screen, CommandPalette)

    _run(demo, scenario)
    assert seen["palette"]
