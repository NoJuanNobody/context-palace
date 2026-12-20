"""Performance regression & visual-equivalence tests for Context Palace TUI key response latency."""

from __future__ import annotations

import asyncio
import gc
import io
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

textual = pytest.importorskip("textual")
from rich.console import Console  # noqa: E402
from textual import events  # noqa: E402

import context_palace.blocks as blocks_mod  # noqa: E402
import context_palace.session_xray_screen as xray_screen_mod  # noqa: E402
from context_palace.blocks import (  # noqa: E402
    Block,
    build_blocks,
    ensure_summary_tokens,
    layout_wall,
    render_lake,
    render_lake_line_segments,
    sort_blocks,
)
from context_palace.lake import ContextLake  # noqa: E402
from context_palace.models import AgentSession, ConceptNode  # noqa: E402
from context_palace.session_xray_screen import SessionXRayScreen  # noqa: E402
from context_palace.tui import MemoryPalaceTUI  # noqa: E402
from context_palace.tui_app import BlockDetailScreen, BlocksScreen, ContextPalaceApp  # noqa: E402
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
            gc.collect()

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


def _pane_plain_text(app: ContextPalaceApp, widget_id: str) -> str:
    console = Console(width=200, record=True, file=io.StringIO(), color_system=None, force_terminal=False)
    console.print(app.pane_renderables[widget_id])
    return console.export_text()


def _widget_strip_text(app: ContextPalaceApp, widget_id: str) -> str:
    from textual.widgets import Static

    widget = app.query_one(f"#{widget_id}", Static)
    vis = getattr(widget, "visual", None)
    cached = getattr(vis, "_cached_strips", None)
    if cached is not None:
        return "\n".join("".join(seg.text for seg in st._segments) for st in cached)
    return _pane_plain_text(app, widget_id)


def test_palace_dashboard_keys_cached_and_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`[k]` and `[o]` on ContextPalaceApp must reuse `last_data` (<20ms mean) and match fresh refresh."""
    db_path = str(tmp_path / "palace_keys.db")
    lake = _make_large_lake(db_path, n_nodes=1200, n_sessions=50)
    fixed_lt = time.localtime(1_750_000_000.0)
    monkeypatch.setattr("context_palace.tui_view.time.localtime", lambda *_a: fixed_lt)

    async def _run() -> None:
        tui = MemoryPalaceTUI(lake)
        collect_calls = 0
        orig_collect = tui.collect_dashboard_data

        def _spy_collect(*args: Any, **kwargs: Any) -> Any:
            nonlocal collect_calls
            collect_calls += 1
            return orig_collect(*args, **kwargs)

        monkeypatch.setattr(tui, "collect_dashboard_data", _spy_collect)
        app = ContextPalaceApp(tui, refresh_seconds=0.0)

        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            baseline_calls = collect_calls
            assert baseline_calls >= 1

            # Warmup
            await _press_and_render(app, pilot, "k")
            await _press_and_render(app, pilot, "o")
            assert collect_calls == baseline_calls
            gc.collect()

            palace_ms: List[float] = []
            for key in ["k", "o", "k", "o", "o", "k"]:
                palace_ms.append(await _press_and_render(app, pilot, key))

            assert collect_calls == baseline_calls, (
                f"collect_dashboard_data() called {collect_calls - baseline_calls} times during [k]/[o]"
            )
            assert statistics.mean(palace_ms) < 20.0, (
                f"palace_keys too slow: mean={statistics.mean(palace_ms):.2f}ms samples={palace_ms}"
            )

            panes = ("header", "windows", "lake", "graph", "audit", "statusbar")
            cached_renderables = {p: _pane_plain_text(app, p) for p in panes}
            cached_strips = {p: _widget_strip_text(app, p) for p in panes}

            app.refresh_panes()
            app.screen._on_timer_update()
            await pilot._wait_for_screen()

            fresh_renderables = {p: _pane_plain_text(app, p) for p in panes}
            fresh_strips = {p: _widget_strip_text(app, p) for p in panes}
            for p in panes:
                assert cached_renderables[p] == fresh_renderables[p], f"Pane '{p}' renderable mismatch"
                assert cached_strips[p] == fresh_strips[p], f"Pane '{p}' rendered strip mismatch"

    try:
        asyncio.run(_run())
    finally:
        lake.close()


def test_open_blocks_startup_latency_under_load(tmp_path: Path) -> None:
    """Opening `BlocksScreen` via `[b]` on 1,200 blocks & 50 windows must take <80ms (key-to-frame)."""
    db_path = str(tmp_path / "open_blocks.db")
    lake = _make_large_lake(db_path, n_nodes=1200, n_sessions=50)

    async def _run() -> None:
        tui = MemoryPalaceTUI(lake)
        app = ContextPalaceApp(tui, refresh_seconds=0.0)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            gc.collect()
            open_ms = await _press_and_render(app, pilot, "b")
            assert isinstance(app.screen, BlocksScreen)
            assert open_ms < 80.0, f"open_blocks too slow: {open_ms:.2f}ms"
            assert len(app.screen._block_meta) <= 2, (
                f"Expected lazy per-node metadata, got {len(app.screen._block_meta)} eager entries"
            )

    try:
        asyncio.run(_run())
    finally:
        lake.close()


def test_build_blocks_memoization_invalidation_and_lazy_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_blocks()` caches summary tokens (<15ms warm), invalidates on field changes, and supports lazy_summary."""
    now = 1_750_000_000.0
    cats = ("architecture", "decision", "task", "config", "tool")
    nodes = [
        ConceptNode(
            node_id=f"memo-n-{i:04d}",
            canonical_name=f"memo_concept_{i:04d}",
            category=cats[i % len(cats)],
            active_value=f"Payload value {i}",
            summary=f"Summary {i}",
            confidence=0.9,
            pinned=(i < 5),
            source_agent_id="agy-00",
            created_at=now - 100,
            updated_at=now - i,
        )
        for i in range(1200)
    ]

    blocks_mod._cached_summary_tokens.cache_clear()
    summarize_calls = 0
    orig_summarize = blocks_mod.summarize_concept

    def _spy_summarize(*args: Any, **kwargs: Any) -> Dict[str, str]:
        nonlocal summarize_calls
        summarize_calls += 1
        return orig_summarize(*args, **kwargs)

    monkeypatch.setattr(blocks_mod, "summarize_concept", _spy_summarize)

    cold_blocks = build_blocks(nodes, now=now)
    assert len(cold_blocks) == 1200
    assert summarize_calls == 1200

    t0 = time.perf_counter()
    warm_blocks = build_blocks(nodes, now=now)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert len(warm_blocks) == 1200
    assert summarize_calls == 1200, "Warm build_blocks() should hit summary_tokens memo cache"
    assert warm_ms < 15.0, f"Warm build_blocks(1200) too slow: {warm_ms:.2f}ms"

    # Mutating canonical_name, active_value, summary, or category (without bumping updated_at) invalidates cache
    n0 = ConceptNode(**{**nodes[0].__dict__, "active_value": "", "summary": ""})
    _ = build_blocks([n0], now=now)
    calls_before_name = summarize_calls
    n0.canonical_name = "comprehensive_multi_token_canonical_architecture_name_for_invalidation"
    b_name = build_blocks([n0], now=now)[0]
    assert summarize_calls == calls_before_name + 1
    assert b_name.name == n0.canonical_name

    n1 = nodes[1]
    prev_val_toks = next(b.summary_tokens for b in warm_blocks if b.node_id == n1.node_id)
    calls_before_val = summarize_calls
    n1.active_value = "Substantially expanded architectural belief payload covering multi-region consensus"
    b_val = build_blocks([n1], now=now)[0]
    assert summarize_calls == calls_before_val + 1
    assert b_val.summary_tokens > prev_val_toks

    n2 = ConceptNode(**{**nodes[2].__dict__, "active_value": "", "summary": "brief"})
    b_sum_before = build_blocks([n2], now=now)[0]
    calls_before_sum = summarize_calls
    n2.summary = "Detailed summary explanation describing bitemporal revision semantics across layers"
    b_sum_after = build_blocks([n2], now=now)[0]
    assert summarize_calls == calls_before_sum + 1
    assert b_sum_after.summary_tokens > b_sum_before.summary_tokens

    n3 = nodes[3]
    calls_before_cat = summarize_calls
    n3.category = "decision" if n3.category != "decision" else "task"
    b_cat = build_blocks([n3], now=now)[0]
    assert summarize_calls == calls_before_cat + 1
    assert b_cat.category == n3.category

    # lazy_summary=True skips summary computation until ensure_summary_tokens() is called
    fresh = ConceptNode(
        node_id="memo-lazy-node",
        canonical_name="lazy_summary_target_concept",
        category="architecture",
        active_value="Lazy computation defers summary tokenization until inspected",
        summary="Lazy summary",
        confidence=0.95,
        pinned=True,
        source_agent_id="agy-00",
        created_at=now,
        updated_at=now,
    )
    calls_before_lazy = summarize_calls
    lazy_blk = build_blocks([fresh], now=now, lazy_summary=True)[0]
    assert summarize_calls == calls_before_lazy
    assert lazy_blk.summary_tokens == 0

    toks = ensure_summary_tokens(lazy_blk)
    assert summarize_calls == calls_before_lazy + 1
    assert toks > 0 and lazy_blk.summary_tokens == toks
    assert toks == build_blocks([fresh], now=now, lazy_summary=False)[0].summary_tokens


def _make_xray_report(agent_id: str = "agy-xray-00", n_turns: int = 45) -> Dict[str, Any]:
    return {
        "status": "ok",
        "session": {
            "agent_id": agent_id,
            "used_tokens": 120_000,
            "max_context_tokens": 1_000_000,
            "utilization_pct": 12.0,
            "model_id": "gemini-2.5-pro",
            "window": {"display_label": "xray-perf"},
        },
        "palace_context": {
            "injected_concepts": [
                {"name": f"injected_{i}", "fidelity": "full", "category": "decision", "summary": f"summary {i}"}
                for i in range(4)
            ],
            "sidecar_markdown": "- [belief] injected_0: summary 0\n",
            "sidecar_exists": True,
            "sidecar_facts_count": 4,
            "sidecar_digest": "abc",
            "last_injected_at": 1.0,
        },
        "instruction_files": [
            {"scope": "home", "name": "AGENTS.md", "path": "/nonexistent/AGENTS.md", "size_bytes": 1000, "est_tokens": 250}
        ],
        "transcript_context": {
            "size_bytes": 1024,
            "step_count": n_turns,
            "compaction_summaries": [{"kind": "compaction", "step_index": 2, "summary": "Earlier decision."}],
            "attachments": [],
            "tools_used": {"Read": 5},
            "files_touched": [{"path": f"src/file_{i}.py", "references": i + 1} for i in range(6)],
        },
        "turns_source": "transcript",
        "turns": [
            {
                "turn_id": i + 1,
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Turn {i + 1} discussion payload covering latency optimization and caching.",
            }
            for i in range(n_turns)
        ],
    }


def test_session_xray_arrow_navigation_latency_and_layout_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`SessionXRayScreen` arrow moves must stay <10ms mean and skip `layout_pill_wall` recomputation."""
    lake = ContextLake(str(tmp_path / "xray_perf.db"))
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-xray-00",
            harness_type="antigravity",
            model_id="gemini-2.5-pro",
            used_tokens=120_000,
            max_context_tokens=1_000_000,
            updated_at=time.time(),
        )
    )
    report = _make_xray_report("agy-xray-00", n_turns=48)

    layout_calls = 0
    orig_layout = xray_screen_mod.layout_pill_wall

    def _spy_layout(*args: Any, **kwargs: Any) -> Any:
        nonlocal layout_calls
        layout_calls += 1
        return orig_layout(*args, **kwargs)

    monkeypatch.setattr(xray_screen_mod, "layout_pill_wall", _spy_layout)

    async def _run() -> None:
        tui = MemoryPalaceTUI(lake)
        app = ContextPalaceApp(tui, refresh_seconds=0.0)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            xray = SessionXRayScreen(tui, "agy-xray-00", report=report, initial_layer="turns")
            app.push_screen(xray)
            await pilot.pause()
            assert isinstance(app.screen, SessionXRayScreen)
            assert len(xray._visible_pills("turns")) >= 40
            assert layout_calls == 1

            # Warmup intra-layer arrow moves
            await _press_and_render(app, pilot, "right")
            await _press_and_render(app, pilot, "down")
            assert layout_calls == 1
            gc.collect()

            xray_ms: List[float] = []
            for key in ["right", "down", "left", "up"] * 3:
                xray_ms.append(await _press_and_render(app, pilot, key))

            assert layout_calls == 1, f"layout_pill_wall recomputed during arrow moves ({layout_calls} calls)"
            assert statistics.mean(xray_ms) < 10.0, (
                f"SessionXRayScreen arrows too slow: mean={statistics.mean(xray_ms):.2f}ms samples={xray_ms}"
            )

            # Filter toggle, layer switch, and terminal resize must invalidate layout cache
            await _press_and_render(app, pilot, "f")
            assert layout_calls == 2
            await _press_and_render(app, pilot, "4")
            assert layout_calls == 3
            await pilot.resize_terminal(120, 40)
            await pilot.pause()
            assert layout_calls >= 4

    try:
        asyncio.run(_run())
    finally:
        lake.close()


def test_background_sync_disabled_when_refresh_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`ContextPalaceApp(..., refresh_seconds=0.0)` must not run OS session discovery on mount."""
    lake = ContextLake(str(tmp_path / "sync_zero.db"))
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-static",
            harness_type="antigravity",
            model_id="gemini-2.5-pro",
            used_tokens=10_000,
            max_context_tokens=1_000_000,
            updated_at=time.time(),
        )
    )
    tui = MemoryPalaceTUI(lake)
    discover_calls = 0
    sync_calls = 0

    def _spy_discover(*args: Any, **kwargs: Any) -> Any:
        nonlocal discover_calls
        discover_calls += 1
        return None, {}

    def _spy_sync(*args: Any, **kwargs: Any) -> Any:
        nonlocal sync_calls
        sync_calls += 1
        return []

    monkeypatch.setattr(tui, "discover_live_sessions_for_sync", _spy_discover)
    monkeypatch.setattr("context_palace.model_registry.sync_live_agent_sessions", _spy_sync)

    async def _run() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0.0)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            assert discover_calls == 0
            assert sync_calls == 0

    try:
        asyncio.run(_run())
    finally:
        lake.close()


def test_background_sync_off_thread_single_flight_toctou_and_unmount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Background sync runs off UI thread, enforces single-flight, protects concurrent edits, and unmounts cleanly."""
    lake = ContextLake(str(tmp_path / "sync_bg.db"))
    now = time.time()
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-live",
            harness_type="antigravity",
            model_id="gemini-2.5-pro",
            used_tokens=50_000,
            max_context_tokens=1_000_000,
            metadata={"injected_concepts": ["initial_concept"]},
            updated_at=now,
        )
    )
    lake.create_concept(
        canonical_name="initial_concept",
        category="architecture",
        value="Initial payload",
        confidence=0.9,
        pinned=True,
    )

    tui = MemoryPalaceTUI(lake)
    ui_thread_id = threading.get_ident()
    worker_thread_ids: List[int] = []
    active_lock = threading.Lock()
    active_workers = 0
    max_active_workers = 0
    started = threading.Event()
    proceed = threading.Event()
    sleep_mode = False

    def _mock_discover(existing_snapshot: Any, limit: int = 24) -> Any:
        nonlocal active_workers, max_active_workers
        with active_lock:
            active_workers += 1
            max_active_workers = max(max_active_workers, active_workers)
        try:
            worker_thread_ids.append(threading.get_ident())
            started.set()
            if sleep_mode:
                time.sleep(0.2)
            else:
                proceed.wait(timeout=2.0)
            fresh_sess = AgentSession(
                agent_id="agy-live",
                harness_type="antigravity",
                model_id="gemini-2.5-pro",
                used_tokens=65_000,
                max_context_tokens=1_000_000,
                metadata={"injected_concepts": []},
                updated_at=time.time(),
            )
            return [fresh_sess], {}
        finally:
            with active_lock:
                active_workers -= 1

    monkeypatch.setattr(tui, "discover_live_sessions_for_sync", _mock_discover)

    call_from_thread_calls = 0

    async def _run() -> None:
        nonlocal sleep_mode, call_from_thread_calls
        app = ContextPalaceApp(tui, refresh_seconds=5.0)
        orig_cft = app.call_from_thread

        def _spy_cft(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_from_thread_calls
            call_from_thread_calls += 1
            return orig_cft(*args, **kwargs)

        monkeypatch.setattr(app, "call_from_thread", _spy_cft)

        async with app.run_test(size=(160, 48)) as pilot:
            # Mount triggers off-thread background discovery
            assert started.wait(timeout=2.0)
            assert app._schedule_background_sync(explicit=False) is False  # single-flight guard

            # Concurrent UI edit while discovery is in-flight (TOCTOU test)
            cur = lake.get_agent_session("agy-live")
            assert cur is not None
            cur.metadata = {"injected_concepts": ["initial_concept", "concurrent_edit"]}
            lake.upsert_agent_session(cur)

            proceed.set()
            await pilot.pause(0.1)

            assert call_from_thread_calls >= 1
            assert worker_thread_ids and all(tid != ui_thread_id for tid in worker_thread_ids)
            assert max_active_workers == 1

            updated = lake.get_agent_session("agy-live")
            assert updated is not None
            assert updated.used_tokens == 65_000
            assert "concurrent_edit" in (updated.metadata or {}).get("injected_concepts", [])

            # `[m]` updates audit immediately without blocking UI even when discovery sleeps 0.2s
            sleep_mode = True
            started.clear()
            m_ms = await _press_and_render(app, pilot, "m")
            assert m_ms < 50.0, f"[m] blocked UI thread: {m_ms:.2f}ms"
            assert "palace$ m" in _pane_plain_text(app, "audit")
            assert started.wait(timeout=2.0)
            # Exit context immediately while discovery is still sleeping 0.2s to verify clean unmount

        assert app._sync_closed is True
        # Allow background worker to finish sleeping and verify it exits cleanly without errors
        time.sleep(0.25)

    try:
        asyncio.run(_run())
    finally:
        proceed.set()
        lake.close()


def test_block_detail_screen_skips_reload_on_nav_tab_and_theme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`BlockDetailScreen` must not call `_load_model()` on `action_nav`, `action_switch_tab`, or `action_toggle_theme`."""
    lake = ContextLake(str(tmp_path / "detail_cache.db"))
    now = time.time()
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-detail-00",
            harness_type="antigravity",
            model_id="gemini-2.5-pro",
            used_tokens=80_000,
            max_context_tokens=1_000_000,
            updated_at=now,
        )
    )
    n1 = lake.create_concept(
        canonical_name="detail_primary_concept",
        category="architecture",
        value="v1",
        confidence=0.8,
        source_agent_id="agy-detail-00",
        timestamp=now - 120,
    )
    lake.update_concept(
        "detail_primary_concept",
        "v2 updated",
        confidence=0.95,
        source_agent_id="agy-detail-00",
        timestamp=now - 60,
    )
    n2 = lake.create_concept(
        canonical_name="detail_related_concept",
        category="config",
        value="related",
        confidence=0.9,
        source_agent_id="agy-detail-00",
        timestamp=now - 30,
    )
    lake.add_edge(n1.node_id, n2.node_id, "depends_on")

    load_calls = 0
    orig_load = BlockDetailScreen._load_model

    def _spy_load(self: BlockDetailScreen) -> Any:
        nonlocal load_calls
        load_calls += 1
        return orig_load(self)

    monkeypatch.setattr(BlockDetailScreen, "_load_model", _spy_load)

    async def _run() -> None:
        tui = MemoryPalaceTUI(lake)
        app = ContextPalaceApp(tui, refresh_seconds=0.0)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            app.push_screen(BlockDetailScreen(tui, n1.node_id))
            await pilot.pause()
            assert isinstance(app.screen, BlockDetailScreen)
            assert load_calls == 1

            for key in ["right", "left", "2", "down", "3", "down", "4", "1", "k", "k"]:
                await _press_and_render(app, pilot, key)

            assert load_calls == 1, f"_load_model() unexpectedly called on nav/tab/theme ({load_calls} calls)"

    try:
        asyncio.run(_run())
    finally:
        lake.close()


def test_palace_theme_recolor_renderables_truecolor(tmp_path: Path) -> None:
    """Toggling `dark -> light` via `[k]` must update `pane_renderables`, `Static.content`, and resized strips."""
    from textual.widgets import Static

    lake = ContextLake(str(tmp_path / "theme_truecolor.db"))
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-theme-00",
            harness_type="antigravity",
            model_id="gemini-2.5-pro",
            used_tokens=45_000,
            max_context_tokens=1_000_000,
            updated_at=time.time(),
        )
    )
    lake.create_concept(
        canonical_name="theme_test_concept",
        category="architecture",
        value="Theme parity check",
        confidence=0.95,
        pinned=True,
    )

    def _render_truecolor(obj: Any) -> str:
        con = Console(width=120, record=True, file=io.StringIO(), color_system="truecolor", force_terminal=True)
        con.print(obj)
        return con.file.getvalue()

    async def _run() -> None:
        tui = MemoryPalaceTUI(lake, theme_mode="dark")
        app = ContextPalaceApp(tui, refresh_seconds=0.0)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            await _press_and_render(app, pilot, "k")
            assert app.tui.theme_mode == "light"

            win_widget = app.query_one("#windows", Static)
            ansi_pane = _render_truecolor(app.pane_renderables["windows"])
            ansi_content = _render_truecolor(win_widget.content)
            for label, ansi in (("pane_renderables['windows']", ansi_pane), ("#windows.content", ansi_content)):
                assert "232;239;230" in ansi, f"{label} missing LIGHT_BG (232;239;230) ANSI sequence"
                assert "13;18;16" not in ansi, f"{label} leaked stale DARK_BG (13;18;16) ANSI sequence"

            strips_90 = win_widget.content.render_strips(90, None, win_widget.visual_style, app.console_options)
            assert strips_90
            strip_ansi = _render_truecolor([seg for st in strips_90 for seg in st._segments])
            bg_names = {
                seg.style.bgcolor.name
                for st in strips_90
                for seg in st._segments
                if seg.style is not None and seg.style.bgcolor is not None
            }
            assert "#e8efe6" in bg_names or "232;239;230" in strip_ansi
            assert "#0d1210" not in bg_names and "13;18;16" not in strip_ansi

    try:
        asyncio.run(_run())
    finally:
        lake.close()


def test_explicit_sync_latched_during_inflight_auto_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pressing `[m]` while auto-sync is in-flight must latch explicit completion status and audit output."""
    lake = ContextLake(str(tmp_path / "sync_latch.db"))
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-latch-00",
            harness_type="antigravity",
            model_id="gemini-2.5-pro",
            used_tokens=40_000,
            max_context_tokens=1_000_000,
            updated_at=time.time(),
        )
    )
    tui = MemoryPalaceTUI(lake)
    started = threading.Event()
    proceed = threading.Event()

    def _mock_discover(existing_snapshot: Any, limit: int = 24) -> Any:
        started.set()
        proceed.wait(timeout=2.0)
        return [
            AgentSession(
                agent_id="agy-latch-00",
                harness_type="antigravity",
                model_id="gemini-2.5-pro",
                used_tokens=55_000,
                max_context_tokens=1_000_000,
                updated_at=time.time(),
            )
        ], {}

    monkeypatch.setattr(tui, "discover_live_sessions_for_sync", _mock_discover)

    async def _run() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=5.0)
        async with app.run_test(size=(160, 48)) as pilot:
            assert started.wait(timeout=2.0)
            assert app._sync_in_flight is True

            await _press_and_render(app, pilot, "m")
            assert app.tui.status_message == "Syncing live agent windows…"
            assert app._sync_explicit_pending is True

            proceed.set()
            await pilot.pause(0.1)

            assert app.tui.status_message.startswith("Synced ")
            assert "agent model windows" in app.tui.status_message
            assert any("palace$ m" in line for line in app.tui.last_output)
            assert "palace$ m" in _pane_plain_text(app, "audit")

    try:
        asyncio.run(_run())
    finally:
        proceed.set()
        lake.close()
