"""Tests for surrounding chat log persistence, transcript parsing fallback, BlockDetail, SessionChatScreen, and AUDIT views."""

from __future__ import annotations

from tests.fixtures.fake_secrets import fake_openai_key
import asyncio
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from context_palace.block_detail import build_detail_model, render_block_detail
from context_palace.blocks import build_wells
from context_palace.cli import _load_components
from context_palace.extractor import IncrementalDeltaExtractor
from context_palace.lake import ContextLake
from context_palace.models import AgentSession
from context_palace.transcript_context import (
    parse_transcript_turns,
    resolve_session_log,
    resolve_surrounding_chat,
)
from context_palace.tui_view import build_audit_pane

pytest.importorskip("textual")
from context_palace.tui_app import BlockDetailScreen, BlocksScreen, ConceptCrudScreen, ContextPalaceApp, SessionChatScreen  # noqa: E402


LIGHT = dict(mode="light", bg="#e8efe6", ink="#1c1c1c", ink45="#8c908b", ink16="#c7cdc6")


def _export(renderable: Any, width: int = 180) -> str:
    con = Console(width=width, record=True, file=io.StringIO(), color_system=None)
    con.print(renderable)
    return con.export_text()


def test_chat_turns_sqlite_persistence_and_secret_scrubbing(tmp_path: Path) -> None:
    lake = ContextLake(str(tmp_path / "chat.db"))
    try:
        now = time.time()
        sess = AgentSession(
            agent_id="claude-dev-1",
            harness_type="claude_code",
            model_id="claude-sonnet-4-5",
            max_context_tokens=200_000,
            used_tokens=12_000,
            last_processed_turn=10,
            updated_at=now,
        )
        lake.upsert_agent_session(sess)
        secret_tok = fake_openai_key()
        turns = [
            {"turn_id": 12, "role": "user", "content": "Should each worker use its own sqlite db?"},
            {"turn_id": 13, "role": "assistant", "content": "Separate dbs would fragment bitemporal history."},
            {
                "turn_id": 14,
                "role": "user",
                "content": f"We decided the storage_engine uses SQLite WAL mode with {secret_tok}.",
            },
            {"turn_id": 15, "role": "assistant", "content": "Locked in: single shared SQLite WAL bitemporal lake."},
        ]
        res = IncrementalDeltaExtractor().ingest_turns(lake=lake, session=sess, turns=turns, timestamp=now)
        assert res["processed_turns"] == 4

        ctx = lake.get_turn_context("claude-dev-1", 14, window=2)
        assert [c["turn_id"] for c in ctx] == [12, 13, 14, 15]
        joined = "\n".join(c["content"] for c in ctx)
        assert secret_tok not in joined
        assert "sha256:" in joined
        assert "fragment bitemporal history" in joined
        assert "Locked in: single shared SQLite WAL" in joined

        # Resolve via transcript_context helper cleanly and verify target turn marker
        chat_ctx, source = resolve_surrounding_chat(lake, "claude-dev-1", 14, window=1)
        assert source == "lake_chat_turns"
        assert [c.turn_id for c in chat_ctx] == [13, 14, 15]
        assert [c.is_target for c in chat_ctx] == [False, True, False]
    finally:
        lake.close()


def test_parse_transcript_turns_antigravity_claude_codex_and_dedup(tmp_path: Path) -> None:
    secret_tok = fake_openai_key()

    agy = tmp_path / "agy.jsonl"
    agy.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step_index": 12,
                        "type": "USER_INPUT",
                        "content": "<SYSTEM_MESSAGE>noise</SYSTEM_MESSAGE><USER_REQUEST>How should we sync blocks?</USER_REQUEST>",
                        "created_at": "2026-11-13T18:10:00Z",
                    }
                ),
                json.dumps({"step_index": 13, "type": "PLANNER_RESPONSE", "content": ""}),
                json.dumps(
                    {
                        "step_index": 14,
                        "type": "PLANNER_RESPONSE",
                        "content": f"Let's keep one lake backed by SQLite WAL and never save {secret_tok}.",
                        "created_at": "2026-11-13T18:11:00Z",
                    }
                ),
                json.dumps(
                    {
                        "step_index": 15,
                        "type": "USER_INPUT",
                        "content": "Sounds great, add chat context around it too.",
                        "created_at": "2026-11-13T18:12:00Z",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    agy_turns = parse_transcript_turns(str(agy))
    assert [(t["turn_id"], t["role"]) for t in agy_turns] == [(12, "user"), (14, "assistant"), (15, "user")]
    assert "How should we sync blocks?" == agy_turns[0]["content"]
    assert secret_tok not in agy_turns[1]["content"]
    assert "sha256:" in agy_turns[1]["content"]

    claude = tmp_path / "claude.jsonl"
    claude.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "isMeta": True, "message": {"role": "user", "content": "ignore meta"}}),
                json.dumps({"type": "user", "message": {"role": "user", "content": "Show surrounding turns in UI"}}),
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "hidden internal chain"},
                                {"type": "tool_use", "name": "read_file", "input": {}},
                                {"type": "text", "text": "Added TURN card excerpt plus full scrollable chat modal."},
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    claude_turns = parse_transcript_turns(str(claude))
    assert len(claude_turns) == 2
    assert claude_turns[0]["content"] == "Show surrounding turns in UI"
    assert "hidden internal chain" not in claude_turns[1]["content"]
    assert "full scrollable chat modal" in claude_turns[1]["content"]

    codex = tmp_path / "codex.jsonl"
    codex.write_text(
        "\n".join(
            [
                json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Check railway deploy"}}),
                json.dumps(
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Check railway deploy"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Deployment verified on Railway."}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    codex_turns = parse_transcript_turns(str(codex))
    assert [t["role"] for t in codex_turns] == ["user", "assistant"]
    assert codex_turns[0]["content"] == "Check railway deploy"
    assert codex_turns[1]["content"] == "Deployment verified on Railway."


def _make_transcript_backed_lake(db_path: Path, transcript_path: Path) -> ContextLake:
    now = time.time()
    transcript_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step_index": 12,
                        "type": "USER_INPUT",
                        "content": "<USER_REQUEST>Should each coding agent keep its own siloed memory database?</USER_REQUEST>",
                        "created_at": now - 120,
                    }
                ),
                json.dumps(
                    {
                        "step_index": 13,
                        "type": "PLANNER_RESPONSE",
                        "content": "No — siloed DBs split decisions across harnesses and hide provenance.",
                        "created_at": now - 90,
                    }
                ),
                json.dumps(
                    {
                        "step_index": 14,
                        "type": "USER_INPUT",
                        "content": "Let's keep one SQLite WAL bitemporal lake with per-agent context windows.",
                        "created_at": now - 60,
                    }
                ),
                json.dumps(
                    {
                        "step_index": 15,
                        "type": "PLANNER_RESPONSE",
                        "content": "Agreed, updating federated_memory_topology with turn 14 decision.",
                        "created_at": now - 30,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    lake = ContextLake(str(db_path))
    sess = AgentSession(
        agent_id="antigravity-3ad3",
        harness_type="antigravity",
        model_id="gemini-4-argon",
        max_context_tokens=1_000_000,
        used_tokens=220_000,
        transcript_path=str(transcript_path),
        last_processed_turn=15,
        updated_at=now,
    )
    lake.upsert_agent_session(sess)
    lake.create_concept(
        canonical_name="federated_memory_topology",
        category="architecture",
        value="One shared SQLite WAL bitemporal lake with per-agent working windows.",
        confidence=0.99,
        pinned=True,
        provenance_type="user_explicit",
        source_agent_id="antigravity-3ad3",
        turn_id=14,
        timestamp=now - 60,
    )
    return lake


def test_resolve_surrounding_chat_transcript_fallback_and_block_detail_views(tmp_path: Path) -> None:
    lake = _make_transcript_backed_lake(tmp_path / "palace.db", tmp_path / "traj.jsonl")
    try:
        wells = build_wells(lake.list_agent_sessions())
        m = build_detail_model(
            lake,
            "federated_memory_topology",
            wells=wells,
            target_well=wells[0],
            capsule_preview="FEDERATED LAKE CAPSULE: federated_memory_topology",
        )
        assert m is not None
        assert m.active_chat_source == "transcript_file"
        assert [c.turn_id for c in m.active_chat_context] == [12, 13, 14, 15]
        assert any(c.is_target and c.turn_id == 14 for c in m.active_chat_context)

        # Tab 2 Trajectories should display neighboring turns 13, 14, 15 right in the TURN box
        tab2 = render_block_detail(m, 164, 46, active_tab=1, sel_lane=0, sel_event=-1, **LIGHT).plain
        assert "4 chat turns" in tab2
        assert "hide provenance" in tab2
        assert "▸ YOU t14:" in tab2
        assert "open chat log" in tab2

        # Tab 1 Context should display SURROUNDING CHAT LOG and preserve CAPSULE INJECTION PREVIEW
        tab1 = render_block_detail(m, 164, 46, active_tab=0, **LIGHT).plain
        assert "SURROUNDING CHAT LOG (transcript_file)" in tab1
        assert "▸ YOU t14:" in tab1
        assert "CAPSULE INJECTION PREVIEW" in tab1

        # Tab 3 Revisions preview box shows surrounding turns + [⏎] Chat log link
        tab3 = render_block_detail(m, 164, 46, active_tab=2, focus_rev=0, **LIGHT).plain
        assert "[⏎] Chat log" in tab3
        assert "▸ YOU t14:" in tab3

        log_turns, log_src = resolve_session_log(lake, "antigravity-3ad3", focus_turn_id=14)
        assert log_src == "transcript_file"
        target_t = next(t for t in log_turns if t.is_target)
        assert target_t.turn_id == 14
        assert "federated_memory_topology" in target_t.extracted_concepts
    finally:
        lake.close()


def test_tui_opens_session_chat_screen_and_audit_pane_shows_chat_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "palace.db"
    _make_transcript_backed_lake(db, tmp_path / "session_transcript.jsonl").close()
    comps = _load_components(str(db))
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        # 1. Verify main Palace AUDIT pane includes surrounding chat snippet + Chat Log action
        dash = comps["tui"].collect_dashboard_data(frontend="textual", size=(200, 52))
        assert dash.selected_chat_source == "transcript_file"
        audit_panel = build_audit_pane(dash)
        seen["audit_txt"] = comps["tui"].render_dashboard(width=200)
        assert audit_panel is not None

        # Open SessionChatScreen directly from ContextPalaceApp action (e.g. clicking [ 🗒 Chat Log ])
        app.action_open_chat_log("federated_memory_topology")
        await pilot.pause()
        seen["palace_chat_screen"] = type(app.screen).__name__
        if isinstance(app.screen, SessionChatScreen):
            seen["palace_chat_turns"] = [t.turn_id for t in app.screen.turns]
        await pilot.press("escape")
        await pilot.pause()

        # 2. ConceptCrudScreen shows surrounding chat & its [Full Chat Log] action opens SessionChatScreen
        app.action_open_concept_crud("federated_memory_topology")
        await pilot.pause()
        seen["crud_screen"] = type(app.screen).__name__
        if isinstance(app.screen, ConceptCrudScreen):
            crud_scr: ConceptCrudScreen = app.screen
            seen["crud_expl"] = _export(crud_scr.query_one("#crud-explanation-box").content)
            seen["crud_btns"] = _export(crud_scr.query_one("#crud-buttons-bar").content)
            crud_scr.action_open_chat_log()
            await pilot.pause()
            seen["crud_to_chat"] = type(app.screen).__name__
            await pilot.press("escape")
            await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        # 3. From BlocksScreen -> BlockDetailScreen -> press [⏎] -> opens SessionChatScreen anchored at turn 14
        await pilot.press("b")
        await pilot.pause()
        assert isinstance(app.screen, BlocksScreen)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, BlockDetailScreen)
        await pilot.press("enter")
        await pilot.pause()
        seen["detail_enter_screen"] = type(app.screen).__name__
        if isinstance(app.screen, SessionChatScreen):
            chat_scr: SessionChatScreen = app.screen
            seen["focused_turn"] = next((t.turn_id for t in chat_scr.turns if t.is_target), None)
            seen["header_txt"] = _export(chat_scr.query_one("#chat-log-header").content)
            seen["target_rendered"] = _export(chat_scr.query(".chat-turn-target").last().content)
            await pilot.press("space")
            await pilot.pause()
            seen["after_grab_footer"] = _export(chat_scr.query_one("#chat-log-footer").content)
        await pilot.press("escape")
        await pilot.pause()
        seen["returned_to_detail"] = type(app.screen).__name__

    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode="light")

    async def _go() -> None:
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())
    assert "Chat log around turn" in seen["audit_txt"]
    assert "[ 🗒 Chat Log ]" in seen["audit_txt"]
    assert seen["palace_chat_screen"] == "SessionChatScreen"
    assert seen["palace_chat_turns"] == [12, 13, 14, 15]
    assert seen["crud_screen"] == "ConceptCrudScreen"
    assert "Surrounding chat" in seen["crud_expl"]
    assert "Full Chat Log" in seen["crud_btns"]
    assert seen["crud_to_chat"] == "SessionChatScreen"
    assert seen["detail_enter_screen"] == "SessionChatScreen"
    assert seen["focused_turn"] == 14
    assert "CHAT LOG & TRAJECTORY" in seen["header_txt"]
    assert "▸ FOCUSED TURN · TURN 14" in seen["target_rendered"]
    assert "extracted → federated_memory_topology" in seen["target_rendered"]
    assert "Grabbed turn 14" in seen["after_grab_footer"]
    assert seen["returned_to_detail"] == "BlockDetailScreen"
    assert comps["tui"].lake.get_concept("federated_memory_topology_t14") is not None
