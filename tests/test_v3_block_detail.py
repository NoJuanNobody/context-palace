"""Tests for the v3 `BlockDetailScreen` (2-column, 4-tab modal) and v3 `BlocksScreen` navigation / NEXT queue."""

from __future__ import annotations

from tests.fixtures.fake_secrets import fake_openai_key
import asyncio
import io
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest
from rich.console import Console

from context_palace.block_detail import build_detail_model, render_block_detail
from context_palace.blocks import build_blocks, build_wells, render_next_strip, suggest_blocks_for_well
from context_palace.cli import _load_components
from context_palace.lake import ContextLake
from context_palace.models import AgentSession, ConflictResolutionEvent
from tests.test_tui_v2 import _populate_test_lake

pytest.importorskip("textual")
from context_palace.tui_app import BlockDetailScreen, BlocksScreen, ContextPalaceApp, InventoryScreen  # noqa: E402


LIGHT = dict(mode="light", bg="#e8efe6", ink="#1c1c1c", ink45="#8c908b", ink16="#c7cdc6")
DARK = dict(mode="dark", bg="#0d1210", ink="#d8e6df", ink45="#687a72", ink16="#232e29")


def _export(renderable: Any, width: int = 180) -> str:
    con = Console(width=width, record=True, file=io.StringIO(), color_system=None)
    con.print(renderable)
    return con.export_text()


def _make_rich_lake(tmp_path: Path) -> ContextLake:
    now = time.time()
    lake = ContextLake(str(tmp_path / "detail.db"))
    lake.upsert_agent_session(
        AgentSession(
            agent_id="claude-code-dev",
            harness_type="claude_code",
            model_id="claude-sonnet-4-5",
            max_context_tokens=200_000,
            used_tokens=168_400,
            last_processed_turn=14,
            metadata={"injected_concepts": ["sqlite_wal_bitemporal"]},
            updated_at=now,
        )
    )
    lake.upsert_agent_session(
        AgentSession(
            agent_id="antigravity-3ad3",
            harness_type="antigravity",
            model_id="gemini-4-argon",
            max_context_tokens=1_000_000,
            used_tokens=301_000,
            last_processed_turn=9,
            updated_at=now,
        )
    )
    n1 = lake.create_concept(
        canonical_name="federated_memory_topology",
        category="architecture",
        value="Initial thought — separate DB per agent?",
        confidence=0.65,
        pinned=True,
        provenance_type="agent_turn",
        source_agent_id="claude-code-dev",
        timestamp=now - 3600,
    )
    lake.update_concept(
        "federated_memory_topology",
        "Each agent gets its own 1M working window over one shared SQLite WAL bitemporal lake.",
        confidence=0.92,
        provenance_type="verified_test",
        source_agent_id="antigravity-3ad3",
        timestamp=now - 1800,
    )
    lake.update_concept(
        "federated_memory_topology",
        "Each agent gets its own 1M working window, all backed by one shared SQLite WAL bitemporal lake.",
        confidence=0.99,
        provenance_type="operator_crud",
        source_agent_id="operator_cli",
        timestamp=now - 600,
    )
    n2 = lake.create_concept(
        canonical_name="sqlite_wal_bitemporal",
        category="config",
        value="WAL mode + bitemporal valid_from/valid_to",
        confidence=0.98,
        pinned=True,
        provenance_type="verified_test",
        source_agent_id="claude-code-dev",
        timestamp=now - 3500,
    )
    n3 = lake.create_concept(
        canonical_name="capsule_4k_limit",
        category="constraint",
        value="Capsules <= 4K tokens",
        confidence=0.50,
        provenance_type="user_explicit",
        source_agent_id="user",
        timestamp=now - 1200,
    )
    lake.add_edge(n1.node_id, n2.node_id, "depends_on", weight=0.95)
    lake.add_edge(n3.node_id, n1.node_id, "conflicts_with", weight=0.70)
    revs = lake.get_belief_history(n1.node_id)
    lake.record_conflict_event(
        ConflictResolutionEvent(
            event_id="cre_detail_1",
            node_id=n1.node_id,
            winning_revision_id=revs[-1].revision_id,
            losing_revision_id=revs[0].revision_id,
            winning_agent_id="operator_cli",
            losing_agent_id="claude-code-dev",
            winning_score=0.99,
            losing_score=0.65,
            reason="Operator override",
            resolved_at=now - 500,
        )
    )
    return lake


def test_build_detail_model_and_all_four_tabs(tmp_path: Path) -> None:
    lake = _make_rich_lake(tmp_path)
    try:
        wells = build_wells(lake.list_agent_sessions())
        m = build_detail_model(
            lake,
            "federated_memory_topology",
            wells=wells,
            target_well=wells[0],
            db_path="~/.context_palace/context_lake.db",
            capsule_preview="FEDERATED LAKE CAPSULE: sqlite_wal_bitemporal",
        )
        assert m is not None
        assert m.rev_count == 3
        assert m.active_rev_num == 3
        assert "rev #2" in m.supersedes_label
        assert len(m.lanes) == 3
        assert len(m.relations) == 2
        assert round(sum(s.pct for s in m.consensus_segments)) == 100

        for pal in (LIGHT, DARK):
            for size in ((164, 46), (136, 36), (96, 26)):
                for tab in range(4):
                    rendered = render_block_detail(
                        m,
                        width=size[0],
                        height=size[1],
                        active_tab=tab,
                        sel_lane=0,
                        sel_event=-1,
                        **pal,
                    )
                    lines = rendered.plain.splitlines()
                    assert len(lines) == size[1]
                    assert max(len(ln) for ln in lines) <= size[0]
                    txt = rendered.plain
                    assert "BLOCK · federated_memory_topology" in txt
                    assert "esc close" in txt
                    assert "1 Context" in txt and "2 Trajectories" in txt
                    assert "3 Revisions" in txt and "4 Relations" in txt
                    assert "[s] inject summary" in txt and "[space] grab block" in txt
                    if tab == 0:
                        assert "CONTEXT & TOKEN FOOTPRINT" in txt
                        assert "CAPSULE INJECTION PREVIEW" in txt
                    elif tab == 1:
                        assert "TRAJECTORIES" in txt
                        assert "TURN" in txt and "RELATIONS · 1-hop" in txt
                        assert "sqlite_wal_bitemp" in txt
                    elif tab == 2:
                        assert "BITEMPORAL REVISIONS" in txt
                        assert "ACTIVE" in txt and "superseded" in txt
                    elif tab == 3:
                        assert "GRAPH RELATIONS" in txt
                        assert "depends_on" in txt
    finally:
        lake.close()


def test_block_detail_scrubs_accidental_secret_tokens(tmp_path: Path) -> None:
    lake = ContextLake(str(tmp_path / "sec.db"))
    try:
        fake_key = fake_openai_key()
        n = lake.create_concept(
            canonical_name="accidental_key_note",
            category="architecture",
            value=f"Using {fake_key} for staging",
            confidence=0.9,
        )
        m = build_detail_model(lake, n.node_id)
        assert m is not None
        out = render_block_detail(m, 148, 40, **LIGHT).plain
        assert fake_key not in out
    finally:
        lake.close()


def test_suggest_blocks_and_next_strip_rotate_cleanly(tmp_path: Path) -> None:
    lake = _make_rich_lake(tmp_path)
    try:
        blocks = build_blocks(lake.list_concepts())
        wells = build_wells(lake.list_agent_sessions())
        s0 = suggest_blocks_for_well(blocks, wells[0], cycle_offset=0, limit=3)
        s1 = suggest_blocks_for_well(blocks, wells[0], cycle_offset=1, limit=3)
        assert [b.name for b in s0] != [b.name for b in s1] or len(blocks) <= 1
        assert all(b.name != "sqlite_wal_bitemporal" for b in s0)
        strip = render_next_strip(s0, wells[0], 74, **LIGHT)
        lines = strip.plain.splitlines()
        assert len(lines) == 3
        assert max(len(ln) for ln in lines) <= 74
        assert "NEXT" in strip.plain and "[n] cycle" in strip.plain
    finally:
        lake.close()


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _run(comps: dict, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]]) -> ContextPalaceApp:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode="light")

    async def _go() -> None:
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())
    return app


def test_v3_blocks_nav_tabs_next_cycle_and_detail_interactions(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        hdr_txt = _export(scr._header(app.last_data and None or __import__("context_palace.tui_view", fromlist=["get_theme"]).get_theme("light")), 200)
        seen["has_nav"] = all(tab in hdr_txt for tab in ("Palace", "Blocks", "Graph", "List All"))
        seen["win_has_next"] = "NEXT" in scr.query_one("#blocks-windows").content.plain

        # Select auth_strategy (has 4 revisions across multiple agents + edge to ed25519_key_rotation)
        for ci, course in enumerate(scr.courses):
            for bi, p in enumerate(course):
                if p.block.name == "auth_strategy":
                    scr.sel = (ci, bi)
                    scr.sel_node_id = p.block.node_id
        scr.render_all()
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, BlockDetailScreen)
        det: BlockDetailScreen = app.screen

        seen["tab2_text"] = _export(det.last_renderable, 175)
        await pilot.press("1")
        await pilot.pause()
        seen["tab1_text"] = _export(det.last_renderable, 175)
        await pilot.press("3")
        await pilot.pause()
        seen["tab3_text"] = _export(det.last_renderable, 175)
        await pilot.press("4")
        await pilot.pause()
        seen["tab4_text"] = _export(det.last_renderable, 175)

        # Back to Tab 2 Trajectories, navigate down a lane & step to an older turn event
        await pilot.press("2")
        await pilot.press("down")
        await pilot.press("left")
        await pilot.pause()
        seen["after_nav_tab2"] = _export(det.last_renderable, 175)
        seen["turn_focused"] = det._turn_focused

        # Navigate into linked block from Relations tree / action and escape back
        det.action_open_relation(det.model.relations[0].other_id)
        await pilot.pause()
        seen["nested_block"] = app.screen.model.canonical_name if isinstance(app.screen, BlockDetailScreen) else None
        await pilot.press("escape")
        await pilot.pause()
        seen["returned_block"] = app.screen.model.canonical_name if isinstance(app.screen, BlockDetailScreen) else None

        # Inject summary directly via [s]
        await pilot.press("s")
        await pilot.pause()
        seen["after_summary_screen"] = type(app.screen).__name__

        # Also check [n] cycles NEXT suggestions & [l] opens List All
        await pilot.press("n")
        seen["suggest_offset"] = scr.suggest_offset
        await pilot.press("l")
        await pilot.pause()
        seen["list_all_screen"] = type(app.screen).__name__
        await pilot.press("escape")
        await pilot.pause()

    _run(demo, scenario)
    assert seen["has_nav"]
    assert seen["win_has_next"]
    assert "TRAJECTORIES" in seen["tab2_text"] and "RELATIONS · 1-hop" in seen["tab2_text"]
    assert "CONSENSUS" in seen["tab2_text"]
    assert "CONTEXT & TOKEN FOOTPRINT" in seen["tab1_text"]
    assert "BITEMPORAL REVISIONS" in seen["tab3_text"]
    assert "GRAPH RELATIONS" in seen["tab4_text"]
    assert seen["turn_focused"] is True
    assert seen["nested_block"] == "ed25519_key_rotation"
    assert seen["returned_block"] == "auth_strategy"
    assert seen["after_summary_screen"] == "BlocksScreen"
    assert seen["suggest_offset"] == 1
    assert seen["list_all_screen"] == InventoryScreen.__name__
