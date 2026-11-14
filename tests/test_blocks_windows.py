"""Cycling + viewport paging of the wells pane, and the all-windows overview modal (`w`)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Tuple

import pytest

textual = pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from context_palace.models import AgentSession  # noqa: E402
from context_palace.session_xray_screen import SessionXRayScreen  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from context_palace.windows_overview_screen import WindowsOverviewScreen  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402

EXTRA = [  # (agent_id, harness, model, max, used) -- with the 4 fixture sessions: 11 windows
    ("gemini-cli-a", "gemini", "gemini-2.5-pro", 1_000_000, 410_000),
    ("claude-code-b", "claude_code", "claude-opus-4", 200_000, 120_000),
    ("claude-code-c", "claude_code", "claude-sonnet-4-5", 200_000, 60_000),
    ("codex-side", "codex", "gpt-4o", 128_000, 90_000),
    ("ollama-llama", "ollama", "llama3.1:70b", 131_072, 12_000),
    ("agy-worker-1", "antigravity", "gemini-4-argon", 1_000_000, 300_000),
    ("cursor-main", "custom", "gpt-4.1", 1_000_000, 5_000),
]
N_WINDOWS = 4 + len(EXTRA)


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    db = str(tmp_path / "context_lake.db")
    lake = _populate_test_lake(db)
    now = time.time()
    for i, (aid, harness, model, mx, used) in enumerate(EXTRA):
        lake.upsert_agent_session(
            AgentSession(
                agent_id=aid, harness_type=harness, model_id=model, max_context_tokens=mx,
                used_tokens=used, last_processed_turn=10 + i, last_byte_offset=1000 * (i + 1), updated_at=now - 600 * i,
            )
        )
    lake.close()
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


def _blocks(app: ContextPalaceApp) -> BlocksScreen:
    assert isinstance(app.screen, BlocksScreen)
    return app.screen


def test_all_sessions_become_windows(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        seen["n"] = len(_blocks(app).wells)
        seen["keys"] = [w.key for w in _blocks(app).wells]

    _run(demo, scenario)
    assert seen["n"] == N_WINDOWS
    assert seen["keys"] == [str(i) for i in range(1, N_WINDOWS + 1)]


def test_bracket_cycles_and_wraps(demo: dict) -> None:
    seen: dict = {"fwd": []}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr = _blocks(app)
        first = scr.target_key
        for _ in range(N_WINDOWS):
            await pilot.press("right_square_bracket")
            await pilot.pause()
            seen["fwd"].append(scr.target_key)
        seen["first"] = first
        await pilot.press("left_square_bracket")
        await pilot.pause()
        seen["back"] = scr.target_key
        await pilot.press("tab")
        await pilot.pause()
        seen["tab"] = scr.target_key
        await pilot.press("shift+tab")
        await pilot.pause()
        seen["shift_tab"] = scr.target_key
        seen["selected_agent"] = scr.tui.selected_agent_id == scr.target_well().agent_id

    _run(demo, scenario)
    assert len(set(seen["fwd"])) == N_WINDOWS            # visits every window
    assert seen["fwd"][-1] == seen["first"]              # wraps back to the start
    assert seen["back"] == str(N_WINDOWS)                # [ from first wraps to last
    assert seen["tab"] == seen["first"] and seen["shift_tab"] == str(N_WINDOWS)
    assert seen["selected_agent"]


def test_cycling_past_third_well_shifts_viewport(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr = _blocks(app)
        assert scr.well_offset == 0
        seen["full0"] = [w.key for w in scr.visible_wells()]
        for _ in range(3):  # 1 -> 2 -> 3 -> 4
            await pilot.press("right_square_bracket")
            await pilot.pause()
        seen["target"] = scr.target_key
        seen["offset"] = scr.well_offset
        seen["full"] = [w.key for w in scr.visible_wells()]
        seen["well_drawn"] = _find(scr.query_one("#blocks-windows"), "well", scr.target_well().agent_id)
        # numeric keys still map to absolute windows, and the viewport follows them back
        await pilot.press("1")
        await pilot.pause()
        seen["after_1"] = (scr.target_key, scr.well_offset)
        seen["pager"] = scr.query_one("#blocks-win-pane").border_subtitle
        # '[' from window 1 wraps to the last window; the viewport slides to the end
        await pilot.press("left_square_bracket")
        await pilot.pause()
        seen["last"] = (scr.target_key, scr.well_offset)
        seen["pager_last"] = scr.query_one("#blocks-win-pane").border_subtitle

    _run(demo, scenario)
    assert seen["full0"] == ["1", "2", "3"]
    assert seen["target"] == "4" and seen["offset"] == 1 and seen["full"] == ["2", "3", "4"]
    assert seen["well_drawn"] is not None
    assert seen["after_1"] == ("1", 0)
    assert seen["pager"].startswith("windows 1–3 of 11") and "cycle" in seen["pager"]
    assert seen["last"] == (str(N_WINDOWS), N_WINDOWS - 3)
    assert f"windows {N_WINDOWS - 2}–{N_WINDOWS} of {N_WINDOWS}" in seen["pager_last"]


def test_clicking_compact_row_scrolls_it_into_view(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr = _blocks(app)
        win = scr.query_one("#blocks-windows")
        outside = scr.wells[5].agent_id          # not in the 3-well viewport -> compact row
        xy = _find(win, "well", outside)
        assert xy is not None, "compact row not rendered"
        seen["offset_before"] = scr.well_offset
        await pilot.click("#blocks-windows", offset=xy)
        await pilot.pause()
        seen["target"] = scr.target_well().agent_id
        seen["visible"] = [w.agent_id for w in scr.visible_wells()]
        seen["outside"] = outside

    _run(demo, scenario)
    assert seen["offset_before"] == 0
    assert seen["target"] == seen["outside"] and seen["outside"] in seen["visible"]


def test_w_opens_overview_listing_all_sessions(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("w")
        await pilot.pause()
        scr = app.screen
        assert isinstance(scr, WindowsOverviewScreen)
        seen["ids"] = scr.row_ids
        seen["expected"] = {w.agent_id for w in scr.owner.wells}
        # every row is clickable (one click target per window)
        lst = scr.query_one("#win-list")
        seen["clickable"] = {a for a in seen["expected"] if _find(lst, "@click", ("screen.pick", (a,)))}
        # sort cycles heat -> name -> recent without losing rows
        await pilot.press("o")
        await pilot.pause()
        seen["by_name"] = [w.label.lower() or w.agent_id for w in scr.rows]
        await pilot.press("o")
        await pilot.pause()
        seen["sort"] = scr.sort_mode
        await pilot.press("escape")
        await pilot.pause()
        seen["closed"] = isinstance(app.screen, BlocksScreen)

    _run(demo, scenario)
    assert len(seen["ids"]) == N_WINDOWS and set(seen["ids"]) == seen["expected"]
    assert seen["clickable"] == seen["expected"]
    assert seen["by_name"] == sorted(seen["by_name"])
    assert seen["sort"] == "recent" and seen["closed"]


def test_enter_targets_highlighted_window_and_closes(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        blocks = _blocks(app)
        await pilot.press("w")
        await pilot.pause()
        ov = app.screen
        assert isinstance(ov, WindowsOverviewScreen)
        for _ in range(5):
            await pilot.press("j")
        await pilot.pause()
        want = ov.cursor_id
        assert want == ov.row_ids[ov.row_ids.index(ov.cursor_id)]
        await pilot.press("enter")
        await pilot.pause()
        seen["closed"] = isinstance(app.screen, BlocksScreen)
        seen["target"] = blocks.target_well().agent_id
        seen["want"] = want
        seen["in_view"] = want in [w.agent_id for w in blocks.visible_wells()]

    _run(demo, scenario)
    assert seen["closed"] and seen["target"] == seen["want"] and seen["in_view"]


def test_click_row_targets_it(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        blocks = _blocks(app)
        await pilot.press("w")
        await pilot.pause()
        ov = app.screen
        aid = ov.row_ids[-1]
        xy = _find(ov.query_one("#win-list"), "@click", ("screen.pick", (aid,)))
        assert xy is not None
        await pilot.click("#win-list", offset=xy)
        await pilot.pause()
        seen["closed"] = isinstance(app.screen, BlocksScreen)
        seen["ok"] = blocks.target_well().agent_id == aid

    _run(demo, scenario)
    assert seen["closed"] and seen["ok"]


def test_slash_filter_narrows_rows(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("w")
        await pilot.pause()
        ov = app.screen
        assert isinstance(ov, WindowsOverviewScreen)
        await pilot.press("slash")
        await pilot.pause()
        for ch in "codex":
            await pilot.press(ch)  # letters like 'o' / 'z' must go to the box, not trigger sort/compact
        await pilot.pause()
        seen["narrowed"] = ov.row_ids
        seen["sort"] = ov.sort_mode
        await pilot.press("enter")  # keep the filter, return keys to the list
        await pilot.pause()
        seen["still"] = ov.row_ids
        await pilot.press("escape")  # clears the filter
        await pilot.pause()
        seen["cleared"] = len(ov.row_ids)
        seen["open"] = isinstance(app.screen, WindowsOverviewScreen)
        await pilot.press("escape")
        await pilot.pause()
        seen["closed"] = isinstance(app.screen, BlocksScreen)

    _run(demo, scenario)
    assert 0 < len(seen["narrowed"]) < N_WINDOWS and all("codex" in a for a in seen["narrowed"])
    assert seen["sort"] == "heat" and seen["still"] == seen["narrowed"]
    assert seen["cleared"] == N_WINDOWS and seen["open"] and seen["closed"]


def test_v_from_overview_opens_xray_and_z_compacts(demo: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {"compacted": []}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        blocks = _blocks(app)
        monkeypatch.setattr(blocks, "_compaction", lambda op, agent_id=None: seen["compacted"].append((op, agent_id)))
        await pilot.press("w")
        await pilot.pause()
        ov = app.screen
        await pilot.press("down")
        cur = ov.cursor_id
        await pilot.press("z")
        await pilot.pause()
        seen["cur"] = cur
        await pilot.press("v")
        await pilot.pause()
        seen["xray"] = isinstance(app.screen, SessionXRayScreen)
        seen["xray_agent"] = getattr(app.screen, "agent_id", None)
        await pilot.press("escape")
        await pilot.pause()
        seen["back_in_overview"] = isinstance(app.screen, WindowsOverviewScreen)

    _run(demo, scenario)
    assert seen["compacted"] == [("compact_window", seen["cur"])]
    assert seen["xray"] and seen["xray_agent"] == seen["cur"] and seen["back_in_overview"]
