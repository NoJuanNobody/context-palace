"""Performance regression & visual-equivalence tests for Context Palace TUI key response latency."""

from __future__ import annotations

import asyncio
import statistics
import time
from pathlib import Path
from typing import Any, List

import pytest

textual = pytest.importorskip("textual")
from textual import events  # noqa: E402

from context_palace.blocks import (  # noqa: E402
    Block,
    build_blocks,
    layout_wall,
    render_lake,
    render_lake_line_segments,
    sort_blocks,
)
from context_palace.lake import ContextLake  # noqa: E402
from context_palace.models import AgentSession, ConceptNode  # noqa: E402
from context_palace.tui import MemoryPalaceTUI  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from context_palace.windows_overview_screen import WindowsOverviewScreen  # noqa: E402


def _make_large_lake(db_path: str, n_nodes: int = 1200, n_sessions: int = 50) -> ContextLake:
    lake = ContextLake(db_path)
    now = time.time()
    cats = ("architecture", "decision", "task", "config", "tool")
    for i in range(n_nodes):
        lake.create_concept(
            canonical_name=f"concept_item_{i:04d}",
            category=cats[i % len(cats)],
            value=f"Value payload for concept {i} covering architecture and state details.",
            summary=f"Summary for concept {i}",
            confidence=0.92,
            pinned=(i < 10),
            source_agent_id=f"agy-{i % 5:02d}",
        )
    for j in range(n_sessions):
        lake.upsert_agent_session(
            AgentSession(
                agent_id=f"agy-win-{j:02d}",
                harness_type="antigravity",
                model_id="gemini-2.5-pro",
                used_tokens=20_000 + j * 12_000,
                max_context_tokens=1_000_000,
                updated_at=now - j * 10,
            )
        )
    return lake


def test_render_lake_line_segments_matches_render_lake() -> None:
    """Line-by-line virtualized renderer must match full CellGrid `render_lake` text row for row."""
    now = 1_750_000_000.0
    blocks = [
        Block(
            node_id=f"n-{i}",
            name=f"block_name_{i}",
            kind=("belief", "idea", "decision", "fact", "conflict")[i % 5],
            category="architecture",
            tokens=120 + i * 45,
            confidence=0.95,
            pinned=(i == 0),
            updated_at=now - i * 3600,
            hot=(i < 3),
            value="val",
            summary="sum",
            summary_tokens=20,
        )
        for i in range(12)
    ]
    courses = layout_wall(blocks, 70)
    width, height = 80, 14
    args = ("dark", "#0d1210", "#d8e6df", "#7a9086", "#232e29")

    full = render_lake(courses, width, height, *args, selected=(0, 1), lifted_node_id="n-3", now=now)
    full_lines = full.plain.split("\n")
    for y, expected_line in enumerate(full_lines):
        segs = render_lake_line_segments(
            y, courses, width, height, *args, selected=(0, 1), lifted_node_id="n-3", now=now
        )
        got_line = "".join(s.text for s in segs)
        assert got_line == expected_line, f"Row {y} mismatch:\n  got: {got_line!r}\n  exp: {expected_line!r}"


def test_sort_blocks_in_memory_is_fast() -> None:
    now = time.time()
    blocks = [
        Block(
            node_id=f"n-{i}",
            name=f"item_{i:04d}",
            kind=("belief", "idea", "decision", "fact")[i % 4],
            category="architecture",
            tokens=50 + (i * 17) % 500,
            confidence=0.9,
            pinned=(i % 20 == 0),
            updated_at=now - i,
            hot=(i < 100),
        )
        for i in range(1200)
    ]
    t0 = time.perf_counter()
    for mode in ("color", "pinned", "tokens", "recent"):
        res = sort_blocks(blocks, sort_by=mode)
        assert len(res) == 1200
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"4x in-memory sort of 1200 blocks took {elapsed_ms:.1f}ms"


async def _press_and_render(app: ContextPalaceApp, pilot: Any, key: str) -> float:
    char = key if len(key) == 1 else None
    ev = events.Key(key, char)
    ev.set_sender(app)
    t0 = time.perf_counter()
    await app._on_key(ev)
    await pilot._wait_for_screen()
    screen = app.screen
    screen._on_timer_update()
    await pilot._wait_for_screen()
    if getattr(screen, "_dirty_widgets", None) or getattr(screen, "_repaint_required", False):
        screen._on_timer_update()
    return (time.perf_counter() - t0) * 1000.0


def test_tui_arrow_and_key_latency_under_load(tmp_path: Path) -> None:
    """With 1,200 blocks and 50 windows, arrow and control keys must stay well under 25ms mean."""
    db_path = str(tmp_path / "perf_lake.db")
    lake = _make_large_lake(db_path, n_nodes=1200, n_sessions=50)

    async def _run() -> None:
        tui = MemoryPalaceTUI(lake)
        app = ContextPalaceApp(tui, refresh_seconds=0.0)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            assert isinstance(app.screen, BlocksScreen)
            scr = app.screen

            # Warmup
            await _press_and_render(app, pilot, "down")
            await _press_and_render(app, pilot, "right")

            # Blocks arrow keys
            arrow_ms: List[float] = []
            for k in ["down", "right", "down", "left", "down", "right", "up", "left"] * 2:
                arrow_ms.append(await _press_and_render(app, pilot, k))
            assert statistics.mean(arrow_ms) < 25.0, f"Blocks arrows too slow: {statistics.mean(arrow_ms):.2f}ms"

            # Blocks control keys
            ctrl_ms: List[float] = []
            for k in ["space", "right", "left", "space", "right_square_bracket", "n", "1", "o", "f"]:
                ctrl_ms.append(await _press_and_render(app, pilot, k))
            assert statistics.mean(ctrl_ms) < 25.0, f"Blocks keys too slow: {statistics.mean(ctrl_ms):.2f}ms"

            # WindowsOverviewScreen arrow keys
            await pilot.press("w")
            await pilot.pause()
            assert isinstance(app.screen, WindowsOverviewScreen)
            win_ms: List[float] = []
            for k in ["down", "down", "down", "up", "j", "k", "down", "up"]:
                win_ms.append(await _press_and_render(app, pilot, k))
            assert statistics.mean(win_ms) < 15.0, f"Windows arrows too slow: {statistics.mean(win_ms):.2f}ms"

    try:
        asyncio.run(_run())
    finally:
        lake.close()
