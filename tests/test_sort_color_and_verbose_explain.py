"""Tests for color-based sorting across Blocks/Graph/Palace and verbose node explanations + modal contrast."""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

from rich.console import Console
from textual.widgets import Input, Static

from context_palace.blocks import KINDS, build_blocks
from context_palace.lake import ContextLake
from context_palace.models import ConflictResolutionEvent
from context_palace.summarizer import execute_natural_language_agent_turn, explain_concept_node, summarize_concept
from context_palace.tui import MemoryPalaceTUI
from context_palace.tui_app import BlocksScreen, ConceptCrudScreen, ContextPalaceApp
from context_palace.tui_view import build_graph_pane, collect_graph_rows


def _render_rich_text(renderable: object, width: int = 150) -> str:
    buf = io.StringIO()
    con = Console(file=buf, width=width, _environ={}, force_terminal=True, color_system=None)
    con.print(renderable)
    return buf.getvalue()


def _make_tui(tmp_path: Path) -> MemoryPalaceTUI:
    lake = ContextLake(str(tmp_path / "lake.db"))
    return MemoryPalaceTUI(lake=lake)


def test_build_blocks_sort_by_color_groups_by_kind_order(tmp_path: Path) -> None:
    tui = _make_tui(tmp_path)
    lake = tui.lake
    now = time.time()

    conflict_target = lake.create_concept(
        "conflict_node", category="architecture", value="conflicting state", source_agent_id="a1", timestamp=now - 50
    )
    lake.create_concept("fact_node", category="config", value="server port 8080", source_agent_id="a1", timestamp=now - 40)
    lake.create_concept(
        "decision_node", category="decision", value="adopt WAL mode", source_agent_id="a1", timestamp=now - 30
    )
    lake.create_concept(
        "idea_node", category="task", value="build dark mode palette", source_agent_id="a1", timestamp=now - 20
    )
    lake.create_concept(
        "belief_node", category="architecture", value="sqlite single truth", source_agent_id="a1", timestamp=now - 10
    )

    lake.record_conflict_event(
        ConflictResolutionEvent(
            event_id="ev1",
            node_id=conflict_target.node_id,
            winning_revision_id="r1",
            losing_revision_id="r2",
            winning_agent_id="a1",
            losing_agent_id="a2",
            winning_score=0.9,
            losing_score=0.4,
            reason="manual",
            resolved_at=now,
        )
    )
    nodes = lake.list_concepts(include_tombstoned=False)
    contested = {conflict_target.node_id}

    blocks_color = build_blocks(nodes, contested, now=now, sort_by="color")
    assert [b.kind for b in blocks_color] == list(KINDS)
    assert [b.name for b in blocks_color] == [
        "belief_node",
        "idea_node",
        "decision_node",
        "fact_node",
        "conflict_node",
    ]


def test_graph_and_nl_sort_by_color(tmp_path: Path) -> None:
    tui = _make_tui(tmp_path)
    tui.lake.create_concept("ui_idea", category="task", value="sketch block layout", source_agent_id="a1")
    tui.lake.create_concept("port_fact", category="config", value="bind port 9000", source_agent_id="a1")
    tui.lake.create_concept("core_belief", category="architecture", value="unified sqlite lake", source_agent_id="a1")

    res = execute_natural_language_agent_turn(tui, "sort by color")
    assert res["action"] == "sort"
    assert tui.graph_sort_order == "color"

    data = tui.collect_dashboard_data()
    rows = collect_graph_rows(data)
    assert [r.canonical_name for r in rows] == ["core_belief", "ui_idea", "port_fact"]

    graph_txt = _render_rich_text(build_graph_pane(data))
    assert "5. ◆ By Color" in graph_txt

    act = tui.execute_key_action("o", {"order": "color"})
    assert act["graph_sort_order"] == "color"


def test_verbose_explanation_strips_pastedcontent_wrapper_without_truncation(tmp_path: Path) -> None:
    tui = _make_tui(tmp_path)
    long_note = (
        '<pastedcontent id="3538"> So these are the notes of the UI for Tin Can: '
        "every card must surface clear hierarchy, keyboard shortcuts should mirror macOS conventions, "
        "and long multi-paragraph technical requirements must be readable in full inside the inspector "
        "without cutting off after eighty characters in plain English view."
    )
    node = tui.lake.create_concept(
        "pasted_content_id_3538",
        category="task",
        value=long_note,
        source_agent_id="antigravity-1",
    )

    info = summarize_concept(node.canonical_name, node.active_value, node.summary, node.category)
    assert "3538" not in info["short_topic"]
    assert "Pastedcontent" not in info["short_topic"]
    assert "<pastedcontent" not in info["full_clean"].lower()
    assert "without cutting off after eighty characters" in info["full_clean"]

    exp = explain_concept_node(node, provenance="user_explicit", revision_count=2)
    assert "<pastedcontent" not in exp["what_it_is"].lower()
    assert "every card must surface clear hierarchy" in exp["what_it_is"]
    assert "without cutting off after eighty characters in plain English view." in exp["what_it_is"]
    assert "plain English view." in exp["full_value"]


def test_tui_blocks_sort_hotkey_and_modal_verbose_contrast(tmp_path: Path) -> None:
    tui = _make_tui(tmp_path)
    long_note = (
        '<pastedcontent id="3538"> Basically Tin Can UI needs full verbose node explanations, '
        "sort-by-color grouping across blocks, and high-contrast clickable pill buttons in dark mode "
        "so nothing renders solid white on light mint backgrounds."
    )
    tui.lake.create_concept("pasted_content_id_3538", category="task", value=long_note, source_agent_id="a1")
    tui.lake.create_concept("db_fact", category="config", value="WAL enabled", source_agent_id="a1")
    tui.lake.create_concept("arch_belief", category="architecture", value="shared lake", source_agent_id="a1", pinned=True)

    async def _run() -> None:
        app = ContextPalaceApp(tui=tui)
        async with app.run_test(size=(150, 48)) as pilot:
            # Test main screen Static auto_links disabled for dark-mode pill contrast
            assert app.query_one("#header", Static).auto_links is False
            assert app.query_one("#audit", Static).auto_links is False

            # Open BlocksScreen and cycle sort with 'o' to color
            blocks_screen = BlocksScreen(tui=tui)
            await app.push_screen(blocks_screen)
            await pilot.pause()
            await pilot.press("o")
            await pilot.pause()
            assert blocks_screen.sort_by == "color"
            assert [b.kind for b in blocks_screen.blocks] == ["belief", "idea", "fact"]
            assert "sorted by color" in (blocks_screen.query_one("#blocks-lake-pane").border_subtitle or "")
            assert "[o sort: color]" in _render_rich_text(blocks_screen.query_one("#blocks-header", Static).content, width=150)

            # Pop BlocksScreen and open ConceptCrudScreen in dark mode
            await pilot.press("escape")
            await pilot.pause()
            modal = ConceptCrudScreen(tui=tui, node_id_or_name="pasted_content_id_3538", is_create=False, theme_mode="dark")
            await app.push_screen(modal)
            await pilot.pause()

            # Check pill contrast fix (auto_links=False) and full untruncated verbose explanation
            assert modal.query_one("#crud-header-bar", Static).auto_links is False
            assert modal.query_one("#crud-nl-actions", Static).auto_links is False
            assert modal.query_one("#crud-buttons-bar", Static).auto_links is False
            rendered = _render_rich_text(modal.query_one("#crud-explanation-box", Static).content, width=120)
            rendered_flat = " ".join(rendered.replace("│", " ").split())
            assert "<pastedcontent" not in rendered_flat.lower()
            assert "nothing renders solid white on light mint backgrounds." in rendered_flat
            assert modal.query_one("#crud-value", Input).value == long_note

    asyncio.run(_run())
