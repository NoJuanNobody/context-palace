"""Integration tests wiring `terminal_dispatch` across TUI actions, CLI `compact`, and Textual screens."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import pytest

from context_palace.cli import _load_components, main
from context_palace.lake import ContextLake
from context_palace.models import AgentSession
from tests.test_tui_v2 import _populate_test_lake

AGENT = "claude-code-dev"


def _setup_isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_CAPSULE_DIR", str(tmp_path / ".context_palace" / "capsules"))
    return str(tmp_path / ".context_palace" / "context_lake.db")


def _seed_session_and_concepts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    agent_id: str = "claude-wire-1",
    harness_type: str = "claude_code",
    transcript_path: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    db_path = _setup_isolated_env(tmp_path, monkeypatch)
    comps = _load_components(db_path)
    lake: ContextLake = comps["lake"]
    lake.upsert_agent_session(
        AgentSession(
            agent_id=agent_id,
            harness_type=harness_type,
            model_id="claude-sonnet-4-5" if harness_type == "claude_code" else "gemini-4-argon",
            max_context_tokens=200_000 if harness_type == "claude_code" else 1_000_000,
            used_tokens=45_000,
            transcript_path=transcript_path,
            metadata=dict(metadata or {}),
        )
    )
    return db_path, comps


def test_tui_compact_dispatch_fallback_and_fusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, comps = _seed_session_and_concepts(
        tmp_path,
        monkeypatch,
        agent_id="claude-wire-1",
        metadata={"term_app": "tmux", "term_slot": "palace:0.1"},
    )
    tui = comps["tui"]
    lake: ContextLake = comps["lake"]

    tui.execute_key_action(
        "c",
        {
            "canonical_name": "alpha_dispatch_rule",
            "category": "architecture",
            "value": "Alpha rule for terminal dispatch wiring",
            "pinned": False,
        },
    )
    tui.execute_key_action(
        "c",
        {
            "canonical_name": "beta_dispatch_rule",
            "category": "decision",
            "value": "Beta decision for terminal dispatch wiring",
            "pinned": False,
        },
    )

    recorded: List[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Default (dispatch omitted/False) leaves dispatch untouched and calls no subprocess
    plain_res = tui.execute_key_action(
        "compact", {"agent_id": "claude-wire-1", "query": "alpha_dispatch_rule"}
    )
    assert plain_res["fused_count"] == 0
    assert plain_res["queued"] is True
    assert "dispatch" not in plain_res
    assert recorded == []

    # <2 injected blocks -> compact_and_inject fallback with dispatch=True
    fb_res = tui.execute_key_action(
        "compact",
        {"agent_id": "claude-wire-1", "query": "alpha_dispatch_rule", "dispatch": True},
    )
    assert fb_res["status"] == "ok"
    assert fb_res["action"] == "compact_and_inject"
    assert fb_res["fused_count"] == 0
    assert fb_res["queued"] is True
    assert Path(fb_res["sidecar_path"]).exists()
    assert fb_res["dispatch"]["status"] == "ok"
    assert fb_res["dispatch"]["dispatched"] is True
    assert fb_res["dispatch"]["backend"] == "tmux"
    assert fb_res["dispatch"]["target"] == "palace:0.1"
    assert fb_res["dispatch"]["reason"] == "dispatched"
    assert "Dispatched /compact -> tmux (palace:0.1)" in tui.status_message
    assert recorded == [
        ["tmux", "send-keys", "-t", "palace:0.1", "-l", "/compact"],
        ["tmux", "send-keys", "-t", "palace:0.1", "Enter"],
    ]

    recorded.clear()

    # >=2 injected blocks -> compact_window fusion path with dispatch=True
    tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": "alpha_dispatch_rule", "agent_id": "claude-wire-1"})
    tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": "beta_dispatch_rule", "agent_id": "claude-wire-1"})

    fused_res = tui.execute_key_action(
        "compact", {"agent_id": "claude-wire-1", "dispatch": True}
    )
    assert fused_res["status"] == "ok"
    assert fused_res["action"] == "compact_and_inject"
    assert fused_res["fused_count"] == 2
    assert fused_res["capsule"].startswith("capsule_claude_wire_1_")
    assert fused_res["queued"] is True
    assert fused_res["dispatch"]["status"] == "ok"
    assert fused_res["dispatch"]["dispatched"] is True
    assert fused_res["dispatch"]["backend"] == "tmux"
    assert fused_res["dispatch"]["target"] == "palace:0.1"
    assert fused_res["dispatch"]["reason"] == "dispatched"
    assert "Dispatched /compact -> tmux (palace:0.1)" in tui.status_message
    assert recorded == [
        ["tmux", "send-keys", "-t", "palace:0.1", "-l", "/compact"],
        ["tmux", "send-keys", "-t", "palace:0.1", "Enter"],
    ]
    sess = lake.get_agent_session("claude-wire-1")
    assert sess is not None
    assert sess.metadata.get("pending_capsule_inject", {}).get("reason") == "compact_window"


def test_tui_compact_dispatch_dry_run_busy_force_and_missing_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tp = tmp_path / "active_session.jsonl"
    tp.write_text('{"role": "assistant"}\n', encoding="utf-8")

    _, comps = _seed_session_and_concepts(
        tmp_path,
        monkeypatch,
        agent_id="claude-busy-1",
        transcript_path=str(tp),
        metadata={"term_app": "tmux", "term_slot": "%9"},
    )
    tui = comps["tui"]
    tui.execute_key_action(
        "c",
        {"canonical_name": "guard_fact", "category": "constraint", "value": "Respect active turn guard", "pinned": True},
    )

    calls: List[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Fresh transcript -> skipped (busy_transcript), no subprocess invoked
    busy_res = tui.execute_key_action("compact", {"agent_id": "claude-busy-1", "dispatch": True})
    assert busy_res["dispatch"]["status"] == "skipped"
    assert busy_res["dispatch"]["dispatched"] is False
    assert busy_res["dispatch"]["reason"] == "busy_transcript"
    assert "/compact skipped (busy_transcript)" in tui.status_message
    assert calls == []

    # force_dispatch + dry_run -> overrides busy guard without invoking subprocess
    dry_res = tui.execute_key_action(
        "compact",
        {"agent_id": "claude-busy-1", "dispatch": True, "force_dispatch": True, "dry_run": True},
    )
    assert dry_res["dispatch"]["status"] == "ok"
    assert dry_res["dispatch"]["dispatched"] is False
    assert dry_res["dispatch"]["reason"] == "dry_run"
    assert dry_res["dispatch"]["backend"] == "tmux"
    assert dry_res["dispatch"]["target"] == "%9"
    assert "/compact dry_run -> tmux (%9)" in tui.status_message
    assert calls == []

    # Missing session in lake -> skipped (session_not_found)
    missing_res = tui.execute_key_action("compact", {"agent_id": "missing-agent", "dispatch": True})
    assert missing_res["dispatch"]["status"] == "skipped"
    assert missing_res["dispatch"]["dispatched"] is False
    assert missing_res["dispatch"]["reason"] == "session_not_found"
    assert "/compact skipped (session_not_found)" in tui.status_message


def test_cli_compact_dispatch_dry_run_and_unsupported_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = _setup_isolated_env(tmp_path, monkeypatch)
    comps = _load_components(db_path)
    lake: ContextLake = comps["lake"]
    lake.create_concept(
        canonical_name="cli_dispatch_fact",
        category="architecture",
        value="CLI compact --dispatch --dry-run returns dispatch metadata",
        pinned=True,
    )

    lake.upsert_agent_session(
        AgentSession(
            agent_id="claude-cli-tmux",
            harness_type="claude_code",
            model_id="claude-sonnet-4-5",
            max_context_tokens=200_000,
            used_tokens=60_000,
            metadata={"term_app": "tmux", "term_slot": "main:0.1"},
        )
    )
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-cli-noterm",
            harness_type="antigravity",
            model_id="gemini-4-argon",
            max_context_tokens=1_000_000,
            used_tokens=50_000,
            metadata={},
        )
    )

    calls: List[list[str]] = []

    def fail_if_called(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        raise AssertionError(f"subprocess.run must not be called in dry-run/unsupported tests: {argv}")

    monkeypatch.setattr(subprocess, "run", fail_if_called)

    # 1. Supported local tmux target with --dispatch --dry-run -> reason="dry_run"
    rc = main(["--db", db_path, "compact", "--agent-id", "claude-cli-tmux", "--dispatch", "--dry-run"])
    assert rc == 0
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["status"] == "ok"
    assert out_dry["queued"] is True
    assert out_dry["dispatch"]["status"] == "ok"
    assert out_dry["dispatch"]["dispatched"] is False
    assert out_dry["dispatch"]["backend"] == "tmux"
    assert out_dry["dispatch"]["target"] == "main:0.1"
    assert out_dry["dispatch"]["reason"] == "dry_run"

    # 2. Session without terminal target with --dispatch --dry-run -> reason="unsupported_terminal"
    rc = main(["--db", db_path, "compact", "--agent-id", "agy-cli-noterm", "--dispatch", "--dry-run"])
    assert rc == 0
    out_unsup = json.loads(capsys.readouterr().out)
    assert out_unsup["status"] == "ok"
    assert out_unsup["queued"] is True
    assert out_unsup["dispatch"]["status"] == "skipped"
    assert out_unsup["dispatch"]["dispatched"] is False
    assert out_unsup["dispatch"]["backend"] == "none"
    assert out_unsup["dispatch"]["reason"] == "unsupported_terminal"
    assert calls == []


def test_blocks_screen_z_dispatches_and_announces_toast_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")
    from context_palace.tui_app import BlocksScreen, ContextPalaceApp, get_theme

    _setup_isolated_env(tmp_path, monkeypatch)
    db_path = str(tmp_path / "context_lake.db")
    _populate_test_lake(db_path).close()
    comps = _load_components(db_path)
    tui = comps["tui"]

    # Inject >=2 unpinned blocks into claude-code-dev so pressing `z` fuses AND dispatches
    unpinned = [n.canonical_name for n in tui.lake.list_concepts() if not n.pinned][:2]
    for name in unpinned:
        tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": name, "agent_id": AGENT})

    dispatch_calls: List[dict[str, Any]] = []

    def fake_dispatch(session: Any, **kwargs: Any) -> dict[str, Any]:
        dispatch_calls.append({"agent_id": session.agent_id, **kwargs})
        return {
            "status": "ok",
            "dispatched": True,
            "backend": "iTerm2",
            "target": "ttys005",
            "command": "/compact",
            "reason": "dispatched",
            "detail": "Dispatched '/compact' via iTerm2 (ttys005).",
        }

    notes: List[tuple[str, dict[str, Any]]] = []
    seen: dict[str, Any] = {}

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        monkeypatch.setattr(app, "notify", lambda msg, **kw: notes.append((msg, kw)))
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, BlocksScreen)
            screen.target_key = next(w for w in screen.wells if w.agent_id == AGENT).key
            await pilot.press("z")
            await pilot.pause()
            seen["status_message"] = tui.status_message
            seen["footer"] = screen._footer(get_theme(screen.theme_name)).plain

    with patch("context_palace.terminal_dispatch.dispatch_terminal_compact", side_effect=fake_dispatch):
        asyncio.run(go())

    assert len(dispatch_calls) == 1
    assert dispatch_calls[0]["agent_id"] == AGENT
    assert dispatch_calls[0]["dry_run"] is False
    assert any("Dispatched /compact -> iTerm2 (ttys005)" in m and "Fused" in m for m, _ in notes)
    assert "Dispatched /compact -> iTerm2 (ttys005)" in seen["status_message"]
    assert "Dispatched /compact -> iTerm2 (ttys005)" in seen["footer"]


def test_blocks_screen_z_busy_transcript_announces_skip_for_fusion_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")
    from context_palace.tui_app import BlocksScreen, ContextPalaceApp, get_theme

    _setup_isolated_env(tmp_path, monkeypatch)
    db_path = str(tmp_path / "context_lake.db")
    _populate_test_lake(db_path).close()
    comps = _load_components(db_path)
    tui = comps["tui"]

    def fake_busy_dispatch(session: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "skipped",
            "dispatched": False,
            "backend": "iTerm2",
            "target": "ttys005",
            "command": "/compact",
            "reason": "busy_transcript",
            "detail": "Transcript was modified within 2.0s; skipping dispatch during an active turn.",
        }

    # Case A: >=2 fusible blocks -> fuses capsule, skips dispatch with busy_transcript
    unpinned = [n.canonical_name for n in tui.lake.list_concepts() if not n.pinned][:2]
    for name in unpinned:
        tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": name, "agent_id": AGENT})

    notes_fused: List[tuple[str, dict[str, Any]]] = []
    seen_fused: dict[str, Any] = {}

    async def go_fused() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        monkeypatch.setattr(app, "notify", lambda msg, **kw: notes_fused.append((msg, kw)))
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, BlocksScreen)
            screen.target_key = next(w for w in screen.wells if w.agent_id == AGENT).key
            await pilot.press("z")
            await pilot.pause()
            seen_fused["status_message"] = tui.status_message
            seen_fused["footer"] = screen._footer(get_theme(screen.theme_name)).plain

    with patch("context_palace.terminal_dispatch.dispatch_terminal_compact", side_effect=fake_busy_dispatch):
        asyncio.run(go_fused())

    assert any("capsule queued, /compact skipped (busy_transcript)" in m for m, _ in notes_fused)
    assert "Queued compact capsule" in seen_fused["status_message"]
    assert "/compact skipped (busy_transcript)" in seen_fused["status_message"]
    assert "/compact skipped (busy_transcript)" in seen_fused["footer"]

    # Case B: <2 fusible blocks on antigravity-3ad38af4 -> fallback queues capsule and announces skip
    agy_agent = "antigravity-3ad38af4"
    pinned_name = next(n.canonical_name for n in tui.lake.list_concepts() if n.pinned)
    tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": pinned_name, "agent_id": agy_agent})

    notes_fb: List[tuple[str, dict[str, Any]]] = []
    seen_fb: dict[str, Any] = {}

    async def go_fallback() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        monkeypatch.setattr(app, "notify", lambda msg, **kw: notes_fb.append((msg, kw)))
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, BlocksScreen)
            screen.target_key = next(w for w in screen.wells if w.agent_id == agy_agent).key
            await pilot.press("z")
            await pilot.pause()
            seen_fb["status_message"] = tui.status_message

    with patch("context_palace.terminal_dispatch.dispatch_terminal_compact", side_effect=fake_busy_dispatch):
        asyncio.run(go_fallback())

    assert any("Queued compact capsule" in m and "/compact skipped (busy_transcript)" in m for m, _ in notes_fb)
    assert "Queued compact capsule" in seen_fb["status_message"]
    assert "/compact skipped (busy_transcript)" in seen_fb["status_message"]


def test_crud_hub_and_audit_lines_surface_dispatch_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")
    from context_palace.tui_app import (
        ContextPalaceApp,
        CrudHubScreen,
        _apply_agent_crud_result,
        _format_compact_audit_lines,
    )

    _, comps = _seed_session_and_concepts(
        tmp_path,
        monkeypatch,
        agent_id="agy-crud-wire",
        harness_type="antigravity",
        metadata={"term_app": "iTerm2", "tty": "ttys005"},
    )
    tui = comps["tui"]
    tui.execute_key_action(
        "c",
        {"canonical_name": "crud_wire_fact", "category": "config", "value": "CrudHub compact dispatches", "pinned": True},
    )

    notes: List[tuple[str, dict[str, Any]]] = []

    def fake_dispatch(session: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "dispatched": True,
            "backend": "iTerm2",
            "target": "ttys005",
            "command": "/compact",
            "reason": "dispatched",
            "detail": "Dispatched '/compact' via iTerm2 (ttys005).",
        }

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        monkeypatch.setattr(app, "notify", lambda msg, **kw: notes.append((msg, kw)))
        async with app.run_test(size=(180, 48)) as pilot:
            await pilot.pause()
            app.action_open_crud_hub()
            await pilot.pause()
            assert isinstance(app.screen, CrudHubScreen)
            app.screen.action_compact_agent("agy-crud-wire")
            await pilot.pause()
            app.screen.action_close()
            await pilot.pause()
            app.action_compact_agent("agy-crud-wire")
            await pilot.pause()

    with patch("context_palace.terminal_dispatch.dispatch_terminal_compact", side_effect=fake_dispatch):
        asyncio.run(go())

    assert any("Dispatched /compact -> iTerm2 (ttys005)" in m for m, _ in notes)
    assert any("Dispatched /compact -> iTerm2 (ttys005)" in line for line in tui.last_output)

    sidecar_demo = str(tmp_path / "sidecar.md")
    audit_ok = _format_compact_audit_lines(
        "agy-crud-wire",
        {
            "fused_count": 0,
            "capsule": {"capsule_tokens": 120},
            "sidecar_path": sidecar_demo,
            "dispatch": {"status": "ok", "dispatched": True, "backend": "iTerm2", "target": "ttys005", "reason": "dispatched"},
        },
    )
    assert any("Dispatched /compact -> iTerm2 (ttys005)" in line for line in audit_ok)

    audit_skip = _format_compact_audit_lines(
        "agy-crud-wire",
        {
            "fused_count": 0,
            "capsule": {"capsule_tokens": 120},
            "sidecar_path": sidecar_demo,
            "dispatch": {"status": "skipped", "dispatched": False, "backend": "iTerm2", "target": "ttys005", "reason": "busy_transcript"},
        },
    )
    assert any("capsule queued; /compact skipped (busy_transcript)" in line for line in audit_skip)

    with patch("context_palace.terminal_dispatch.dispatch_terminal_compact", side_effect=fake_dispatch):
        note, out = _apply_agent_crud_result(
            tui,
            {
                "op": "compact",
                "payload": {
                    "agent_id": "agy-crud-wire",
                    "harness_type": "antigravity",
                    "model_id": "gemini-4-argon",
                    "max_context_tokens": 1_000_000,
                    "used_tokens": 45_000,
                },
            },
        )
    assert "Dispatched /compact -> iTerm2 (ttys005)" in note
    assert out["dispatch"]["dispatched"] is True


def test_caller_self_tty_and_self_pid_guard_via_tui_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from context_palace.tui import _detect_caller_tty

    db_path = _setup_isolated_env(tmp_path, monkeypatch)
    comps = _load_components(db_path)
    lake: ContextLake = comps["lake"]
    tui = comps["tui"]

    lake.create_concept(
        canonical_name="self_guard_fact",
        category="constraint",
        value="Never dispatch /compact into caller TTY or PID",
        pinned=True,
    )
    lake.upsert_agent_session(
        AgentSession(
            agent_id="claude-same-tty",
            harness_type="claude_code",
            model_id="claude-sonnet-4-5",
            max_context_tokens=200_000,
            used_tokens=50_000,
            metadata={"term_app": "tmux", "term_slot": "%3", "tty": "ttys007"},
        )
    )
    lake.upsert_agent_session(
        AgentSession(
            agent_id="agy-same-pid",
            harness_type="antigravity",
            model_id="gemini-4-argon",
            max_context_tokens=1_000_000,
            used_tokens=40_000,
            metadata={"term_app": "tmux", "term_slot": "%4", "pid": os.getpid()},
        )
    )

    calls: List[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # 1. Caller stdin on /dev/ttys007 -> CLI compact --dispatch skips with self_terminal
    class _FakeTtyStdin:
        def isatty(self) -> bool:
            return True

        def fileno(self) -> int:
            return 99

    monkeypatch.setattr(sys, "stdin", _FakeTtyStdin())
    monkeypatch.setattr(os, "ttyname", lambda fd: "/dev/ttys007")
    assert _detect_caller_tty() == "/dev/ttys007"

    rc = main(["--db", db_path, "compact", "--agent-id", "claude-same-tty", "--dispatch"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["dispatch"]["status"] == "skipped"
    assert cli_out["dispatch"]["dispatched"] is False
    assert cli_out["dispatch"]["reason"] == "self_terminal"
    assert calls == []

    # --force-dispatch --dry-run overrides self_terminal cleanly
    rc_force = main(
        ["--db", db_path, "compact", "--agent-id", "claude-same-tty", "--dispatch", "--force-dispatch", "--dry-run"]
    )
    assert rc_force == 0
    cli_force = json.loads(capsys.readouterr().out)
    assert cli_force["dispatch"]["status"] == "ok"
    assert cli_force["dispatch"]["reason"] == "dry_run"

    # 2. Broken/non-TTY stdin degrades safely to None and self_pid=os.getpid() still guards same PID
    class _BrokenStdin:
        def isatty(self) -> bool:
            raise OSError("bad fd")

    monkeypatch.setattr(sys, "stdin", _BrokenStdin())
    assert _detect_caller_tty() is None

    pid_res = tui.execute_key_action("compact", {"agent_id": "agy-same-pid", "dispatch": True})
    assert pid_res["dispatch"]["status"] == "skipped"
    assert pid_res["dispatch"]["dispatched"] is False
    assert pid_res["dispatch"]["reason"] == "self_terminal"
    assert "/compact skipped (self_terminal)" in tui.status_message
    assert calls == []

    # Different TTY & PID -> dispatches normally when _detect_caller_tty() returns None
    diff_res = tui.execute_key_action("compact", {"agent_id": "claude-same-tty", "dispatch": True})
    assert diff_res["dispatch"]["status"] == "ok"
    assert diff_res["dispatch"]["dispatched"] is True
    assert calls == [
        ["tmux", "send-keys", "-t", "%3", "-l", "/compact"],
        ["tmux", "send-keys", "-t", "%3", "Enter"],
    ]
