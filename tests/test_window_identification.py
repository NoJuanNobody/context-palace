"""
Comprehensive tests for live context window identification, model parsing cleanup,
per-PID TTY/terminal/workspace attribution, multi-machine preservation, and UI/MCP/CLI rendering.
"""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from rich.console import Console

from context_palace.blocks import build_wells, drop_preview, render_wells
from context_palace.cli import main as cli_main
from context_palace.lake import ContextLake
from context_palace.mcp_server import ContextPalaceMCPServer
from context_palace.model_registry import ModelContextRegistry, sync_live_agent_sessions
from context_palace.models import AgentSession
from context_palace.tui_view import DashboardData, build_windows_pane
from context_palace.window_identity import (
    clean_model_selection_text,
    derive_project_name,
    describe_window,
    encode_claude_project_dir,
)


def _create_agy_summary_db(db_path: Path, rows: list[tuple[Any, ...]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT,
            workspace_uris TEXT,
            step_count INTEGER,
            agent_name TEXT,
            parent_conversation_id TEXT,
            not_fully_idle INTEGER,
            killed INTEGER,
            last_modified_time TEXT,
            group_id TEXT
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO conversation_summaries (
            conversation_id, title, workspace_uris, step_count, agent_name,
            parent_conversation_id, not_fully_idle, killed, last_modified_time, group_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


def test_clean_model_selection_strips_instructions_and_quotes(tmp_path: Path) -> None:
    assert (
        clean_model_selection_text(
            "Model Selection changed from Gemini 4 Argon (Medium) to Gemini 4 Hydrogen (XHigh). "
            "No need to comment on this change if the user doesn't ask about it. "
            "If reporting what model you are, please use a human readable name instead of the exact string."
        )
        == "Gemini 4 Hydrogen (XHigh)"
    )
    assert clean_model_selection_text('Model Selection changed to Gemini 4 Argon (Medium)",') == "Gemini 4 Argon (Medium)"

    brain_dir = tmp_path / "brain" / "12345678-aaaa-bbbb-cccc-1234567890ab" / ".system_generated" / "logs"
    brain_dir.mkdir(parents=True)
    tp = brain_dir / "transcript.jsonl"
    tp.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step_index": 0,
                        "type": "USER_SETTINGS_CHANGE",
                        "content": (
                            "Model Selection changed from Gemini 4 Argon (Medium) to "
                            "Gemini 4 Hydrogen (XHigh). No need to comment on this change."
                        ),
                    }
                ),
                json.dumps({"step_index": 1, "type": "USER_INPUT", "content": "Inspect live agent windows."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    reg = ModelContextRegistry()
    sess = reg.detect_agent_session_from_file(str(tp))
    assert sess.model_id == "gemini-4-hydrogen"
    assert sess.max_context_tokens == 1_000_000
    assert sess.metadata["canonical_model_name"] == "Gemini 4 Hydrogen"
    assert "no-need" not in sess.model_id
    assert describe_window(sess)["model_label"] == "Gemini 4 Hydrogen"


def test_claude_and_codex_workspace_and_project_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_HOST", "alejandros-MacBook-Pro")

    assert derive_project_name(str(tmp_path)) == ""
    assert derive_project_name(str(tmp_path / "dev" / "payments-api")) == "payments-api"

    claude_file = tmp_path / ".claude" / "projects" / "payments" / "sess-abc12345.jsonl"
    claude_file.parent.mkdir(parents=True)
    claude_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sessionId": "sess-abc12345",
                        "cwd": str(tmp_path / "dev" / "payments-api"),
                        "gitBranch": "feat/webhooks",
                        "slug": "quiet-river",
                        "type": "user",
                        "message": {"role": "user", "content": "Fix webhook signature verification."},
                    }
                ),
                json.dumps(
                    {
                        "sessionId": "sess-abc12345",
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "model": "claude-sonnet-4-6",
                            "usage": {"input_tokens": 12000, "output_tokens": 800},
                            "content": "Checking HMAC check.",
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    codex_file = tmp_path / ".codex" / "sessions" / "2026" / "11" / "rollout-99887766.jsonl"
    codex_file.parent.mkdir(parents=True)
    codex_file.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {
                    "id": "99887766-1111-2222-3333-444455556666",
                    "cwd": str(tmp_path / "dev" / "infra-cli"),
                    "model": "gpt-5-codex",
                    "git": {"branch": "main"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    reg = ModelContextRegistry()
    cs = reg.detect_agent_session_from_file(str(claude_file))
    assert cs.harness_type == "claude_code"
    assert cs.model_id == "claude-sonnet-4-6"
    cd = describe_window(cs)
    assert cd["project"] == "payments-api"
    assert cd["git_branch"] == "feat/webhooks"
    assert cd["host"] == "alejandros-MacBook-Pro"
    assert cd["model_label"] == "Claude Sonnet 4.6"

    xs = reg.detect_agent_session_from_file(str(codex_file))
    assert xs.harness_type == "codex"
    assert xs.model_id == "gpt-5-codex"
    assert xs.max_context_tokens == 256_000
    assert describe_window(xs)["project"] == "infra-cli"


def test_per_pid_attribution_and_swarm_worker_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_HOST", "alejandros-MacBook-Pro")
    monkeypatch.setenv("CONTEXT_PALACE_DISABLE_NETWORK", "1")

    root_a = "aaa11111-0000-0000-0000-000000000001"
    old_root = "old00000-0000-0000-0000-000000000000"
    root_b = "bbb22222-0000-0000-0000-000000000002"
    worker_1 = "ccc33333-0000-0000-0000-000000000003"
    killed_w = "ddd44444-0000-0000-0000-000000000004"

    agy_cli = tmp_path / ".gemini" / "antigravity-cli"
    _create_agy_summary_db(
        agy_cli / "conversation_summaries.db",
        [
            (root_a, "billing-service", '["file:///dev/billing"]', 40, "", "", 1, 0, "2026-11-13 17:10:00", ""),
            (old_root, "old-session", '["file:///dev/old"]', 20, "", "", 0, 0, "2026-11-12 09:00:00", ""),
            (root_b, "Swarm Coordinator", '["file:///dev/mesh"]', 95, "", "", 1, 0, "2026-11-13 17:15:00", "g1"),
            (worker_1, "", '["file:///dev/mesh"]', 18, "w-1", root_b, 1, 0, "2026-11-13 17:20:00", "g1"),
            (killed_w, "", '["file:///dev/mesh"]', 12, "w-dead", root_b, 1, 1, "2026-11-13 17:19:00", "g1"),
        ],
    )

    for cid, lines in (
        (
            root_a,
            [
                {"step_index": 0, "type": "USER_SETTINGS_CHANGE", "content": "Model Selection changed to Gemini 4 Argon (Medium)"},
                {"step_index": 1, "type": "USER_INPUT", "content": "Build invoice retry queue."},
            ],
        ),
        (
            old_root,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "Ancient finished conversation."},
            ],
        ),
        (
            root_b,
            [
                {"step_index": 0, "type": "USER_SETTINGS_CHANGE", "content": "Model Selection changed to Gemini 4 Hydrogen (XHigh). No need to comment."},
                {"step_index": 1, "type": "USER_INPUT", "content": "Orchestrate parallel workers."},
            ],
        ),
        (
            worker_1,
            [
                {"step_index": 0, "type": "SYSTEM_MESSAGE", "content": "Swarm worker w-1 task assignment."},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Running tests cleanly."},
            ],
        ),
        (
            killed_w,
            [
                {"step_index": 0, "type": "SYSTEM_MESSAGE", "content": "Terminated worker."},
            ],
        ),
    ):
        p = agy_cli / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    # Make old_root transcript intentionally newer on disk to ensure per-PID + metadata disambiguation rejects it
    old_tp = agy_cli / "brain" / old_root / ".system_generated" / "logs" / "transcript.jsonl"
    future = time.time() + 100
    import os
    os.utime(old_tp, (future, future))

    # Claude Code process running in tmux pane under checkout-web
    repo_dir = tmp_path / "repos" / "checkout-web"
    repo_dir.mkdir(parents=True)
    claude_dir = tmp_path / ".claude" / "projects" / encode_claude_project_dir(str(repo_dir))
    claude_dir.mkdir(parents=True)
    claude_jsonl = claude_dir / "session-c1.jsonl"
    claude_jsonl.write_text(
        json.dumps(
            {
                "sessionId": "session-c1",
                "cwd": str(repo_dir),
                "type": "user",
                "message": {"role": "user", "content": "Refactor cart total rounding."},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def fake_check_output(cmd: list[str], **kwargs: Any) -> str:
        if cmd[:2] == ["ps", "-eo"]:
            return (
                "1001 900 s000 /Users/a/.local/bin/agy\n"
                "1002 901 s001 /Users/a/.local/bin/agy\n"
                "1003 902 s002 /opt/homebrew/bin/claude\n"
            )
        if cmd[:2] == ["ps", "eww"]:
            return (
                "1001 TERM_PROGRAM=iTerm.app ITERM_SESSION_ID=w0t0p0:AAA PWD=/Users/a\n"
                "1002 TERM_PROGRAM=iTerm.app ITERM_SESSION_ID=w0t1p0:BBB PWD=/Users/a\n"
                f"1003 TERM_PROGRAM=tmux TMUX_PANE=%7 PWD={repo_dir}\n"
            )
        if cmd[:2] == ["tmux", "list-panes"]:
            return f"%7\tops:2.1\tcheckout\t{repo_dir}\n"
        if cmd[:2] == ["lsof", "-F"]:
            return "\n".join(
                [
                    "p1001",
                    "fcwd",
                    "n/Users/a",
                    "f3",
                    f"n{agy_cli / 'brain' / root_a}",
                    "p1002",
                    "fcwd",
                    "n/Users/a",
                    "f4",
                    f"n{agy_cli / 'conversations' / f'{old_root}.db'}",
                    "f5",
                    f"n{agy_cli / 'brain' / root_b}",
                    "f6",
                    f"n{agy_cli / 'brain' / worker_1}",
                    "f7",
                    f"n{agy_cli / 'brain' / killed_w}",
                    "p1003",
                    "fcwd",
                    f"n{repo_dir}",
                ]
            )
        raise subprocess.CalledProcessError(1, cmd)

    with patch("context_palace.window_identity.subprocess.check_output", side_effect=fake_check_output):
        reg = ModelContextRegistry()
        discovered = reg.discover_local_agents(limit=10, active_only=True)

    by_id = {s.agent_id: s for s in discovered}
    assert set(by_id) == {"agy-aaa11111", "agy-bbb22222", "agy-ccc33333", "claude_code-session-c1"}
    assert "agy-old00000" not in by_id
    assert "agy-ddd44444" not in by_id

    s_a = by_id["agy-aaa11111"]
    assert s_a.metadata["tty"] == "ttys000"
    assert s_a.metadata["term_slot"] == "w0t0p0"
    assert s_a.metadata["title"] == "billing-service"

    s_b = by_id["agy-bbb22222"]
    assert s_b.metadata["tty"] == "ttys001"
    assert s_b.metadata["term_slot"] == "w0t1p0"
    assert s_b.model_id == "gemini-4-hydrogen"

    s_w = by_id["agy-ccc33333"]
    assert s_w.metadata["window_kind"] == "worker"
    assert s_w.metadata["agent_name"] == "w-1"
    assert s_w.metadata["parent_agent_id"] == "agy-bbb22222"
    assert s_w.metadata["tty"] == "ttys001"

    # Claude matched via cwd -> encoded project dir cleanly
    s_c = by_id["claude_code-session-c1"]
    assert s_c.metadata["tty"] == "ttys002"
    assert s_c.metadata["term_app"] == "tmux"
    assert s_c.metadata["term_slot"] == "ops:2.1"
    assert s_c.metadata["project"] == "checkout-web"


def test_sync_live_agent_sessions_preserves_remote_machine_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_HOST", "alejandros-MacBook-Pro")

    lake = ContextLake(str(tmp_path / "lake.db"))
    try:
        local_stale = AgentSession(
            agent_id="agy-closed99",
            harness_type="antigravity",
            model_id="gemini-4-argon",
            max_context_tokens=1_000_000,
            used_tokens=15_000,
            transcript_path=str(tmp_path / ".gemini/antigravity-cli/brain/closed99/.system_generated/logs/transcript.jsonl"),
            metadata={"host": "alejandros-MacBook-Pro", "tty": "ttys000"},
        )
        remote_studio = AgentSession(
            agent_id="agy-studio77",
            harness_type="antigravity",
            model_id="gemini-4-hydrogen",
            max_context_tokens=1_000_000,
            used_tokens=92_000,
            transcript_path="/Users/studio/.gemini/antigravity-cli/brain/studio77/.system_generated/logs/transcript.jsonl",
            metadata={"host": "Mac-Studio", "tty": "ttys004", "title": "render-farm"},
        )
        lake.upsert_agent_session(local_stale)
        lake.upsert_agent_session(remote_studio)

        reg = ModelContextRegistry()
        with patch.object(reg, "discover_local_agents", return_value=[]):
            synced = sync_live_agent_sessions(lake, reg)

        assert lake.get_agent_session("agy-closed99") is None
        kept = lake.get_agent_session("agy-studio77")
        assert kept is not None
        assert any(s.agent_id == "agy-studio77" for s in synced)
    finally:
        lake.close()


def test_blocks_tui_mcp_and_cli_surface_rich_window_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_HOST", "alejandros-MacBook-Pro")
    db_path = str(tmp_path / "palace.db")
    lake = ContextLake(db_path)
    try:
        s1 = AgentSession(
            agent_id="agy-dee1625d",
            harness_type="antigravity",
            model_id="gemini-4-argon",
            max_context_tokens=1_000_000,
            used_tokens=230_000,
            metadata={
                "host": "alejandros-MacBook-Pro",
                "host_short": "alejandros-MBP",
                "tty": "ttys000",
                "pid": 91663,
                "term_app": "iTerm2",
                "term_slot": "w0t0p0",
                "title": "context-palace",
            },
        )
        s2 = AgentSession(
            agent_id="claude-studio2",
            harness_type="claude_code",
            model_id="claude-opus-4-6-1m",
            max_context_tokens=1_000_000,
            used_tokens=840_000,
            metadata={
                "host": "Mac-Studio",
                "host_short": "Studio",
                "tty": "ttys003",
                "pid": 4201,
                "term_app": "tmux",
                "term_slot": "gpu:0.1",
                "project": "trainer-v3",
            },
        )
        lake.upsert_agent_session(s1)
        lake.upsert_agent_session(s2)

        # 1. Blocks wells + drop_preview stay within width while surfacing window identity
        wells = build_wells([s1, s2])
        rendered = render_wells(wells, {}, 60, 24, "dark", "#0b0d0c", "#e8efe6", "#7d857f", "#2a2f2c", target_key="1")
        for line in rendered.plain.splitlines():
            assert len(line) <= 60
        assert "trainer-v3" in rendered.plain
        assert "context-palace" in rendered.plain

        # 2. Dashboard WINDOWS pane shows both machines and TTY/slot attribution
        dash = build_windows_pane(
            DashboardData(
                now=time.time(),
                as_of=None,
                db_path=db_path,
                sessions=[s1, s2],
                nodes=[],
                edges=[],
                conflicts=[],
                node_provenance={},
                revision_provenance={},
                revision_values={},
                revision_timestamps={},
                provenance_weights={},
                last_output={},
                chat_history=[],
            )
        )
        c = Console(width=160, record=True, file=io.StringIO(), color_system=None)
        c.print(dash)
        dash_txt = c.export_text()
        assert "context-palace" in dash_txt and "ttys000" in dash_txt and "w0t0p0" in dash_txt
        assert "trainer-v3" in dash_txt and "Studio:ttys003" in dash_txt and "gpu:0.1" in dash_txt

        # 3. MCP context_window_status returns structured window identity + host filter
        mcp = ContextPalaceMCPServer(lake=lake, registry=ModelContextRegistry())
        res = mcp.call_tool("context_window_status", {"host": "Studio"})
        assert res["session_count"] == 1
        assert res["sessions"][0]["agent_id"] == "claude-studio2"
        assert res["sessions"][0]["host"] == "Mac-Studio"
        assert res["sessions"][0]["tty"] == "ttys003"
        assert "trainer-v3" in res["sessions"][0]["display_label"]
        assert res["compaction_alerts"][0]["host"] == "Mac-Studio"
    finally:
        lake.close()

    # 4. CLI windows subcommand (`--no-sync --json` and `--host`)
    capsys.readouterr()
    rc = cli_main(["--db", db_path, "windows", "--no-sync", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["window_count"] == 2
    assert sorted(payload["machines"]) == ["Mac-Studio", "alejandros-MacBook-Pro"]

    rc2 = cli_main(["--db", db_path, "windows", "--no-sync", "--host", "Studio"])
    assert rc2 == 0
    txt_out = capsys.readouterr().out
    assert "trainer-v3" in txt_out
    assert "context-palace" not in txt_out


def test_ollama_ps_window_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    from context_palace.window_identity import discover_ollama_ps_sessions

    monkeypatch.setenv("CONTEXT_PALACE_HOST", "Mac-Studio")
    monkeypatch.delenv("CONTEXT_PALACE_DISABLE_NETWORK", raising=False)

    class FakeResp:
        status = 200

        def __enter__(self) -> "FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "models": [
                        {
                            "name": "qwen2.5-coder:32b",
                            "model": "qwen2.5-coder:32b",
                            "context_length": 32768,
                            "size_vram": 19_000_000_000,
                        }
                    ]
                }
            ).encode("utf-8")

    with patch("context_palace.window_identity.urllib.request.urlopen", return_value=FakeResp()):
        sessions = discover_ollama_ps_sessions(ModelContextRegistry(), ollama_pid=5555)

    assert len(sessions) == 1
    desc = describe_window(sessions[0])
    assert sessions[0].harness_type == "ollama"
    assert sessions[0].max_context_tokens == 32768
    assert desc["host"] == "Mac-Studio"
    assert desc["tty"] == "VRAM"
    assert desc["pid"] == 5555
    assert "Studio:VRAM" in desc["compact_location"]
