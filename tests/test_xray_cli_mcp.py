"""Tests for CLI (`read-session`) and MCP (`context_session_pills`, `context_track_xray_pill`) X-Ray Knowledge Pills parity."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

# If running in the isolated xray-cli-mcp worktree before xray_pills.py is merged,
# bind sibling xray-pill-parser's xray_pills.py in-memory without writing into this worktree.
try:
    import context_palace.xray_pills  # type: ignore  # noqa: F401
except ImportError:
    _sibling = (
        Path(__file__).resolve().parent.parent.parent
        / "xray-pill-parser"
        / "context_palace"
        / "xray_pills.py"
    )
    if _sibling.exists():
        _spec = importlib.util.spec_from_file_location("context_palace.xray_pills", str(_sibling))
        if _spec is not None and _spec.loader is not None:
            _mod = importlib.util.module_from_spec(_spec)
            sys.modules["context_palace.xray_pills"] = _mod
            _spec.loader.exec_module(_mod)

from context_palace.cli import _load_components, main
from context_palace.mcp_server import ContextPalaceMCPServer
from context_palace.models import AgentSession
from tests.fixtures.fake_secrets import fake_anthropic_key


TEN_WORD_BLOCK_NAME = "Continuing work on task after losing full conversation history summary"
assert len(TEN_WORD_BLOCK_NAME.split()) == 10


def _build_session_fixture(tmp_path: Path, agent_id: str = "agy-xray-cli-mcp") -> Dict[str, Any]:
    """Create a real SQLite ContextLake, workspace rule file, sidecar capsule, and JSONL transcript."""
    db_path = str(tmp_path / "palace.db")
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    secret_val = fake_anthropic_key()
    rules_file = ws_dir / "AGENTS.md"
    rules_file.write_text(
        "# Workspace Rules\n"
        "- Always run pytest after edits.\n"
        f"- Redacted secret check: token={secret_val}\n",
        encoding="utf-8",
    )

    sidecar_file = tmp_path / "capsule.md"
    sidecar_file.write_text(
        "<!-- CONTEXT_PALACE_CAPSULE_START -->\n"
        "## Context Palace Capsule\n"
        "- [architecture] storage_wal: SQLite WAL mode enabled\n"
        "<!-- CONTEXT_PALACE_CAPSULE_END -->\n",
        encoding="utf-8",
    )

    transcript_file = tmp_path / "transcript.jsonl"
    checkpoint_md = (
        "You are continuing work on the task described above, but you have lost access to the full conversation history. "
        "Carefully review the checkpoint below before resuming.\n\n"
        "# User Requests\n"
        "- Wire CLI read-session and MCP tools to X-Ray Knowledge Pills.\n\n"
        "## 1. Task Overview\n"
        "- Decompose all 5 strata into disconnected clickable pills.\n\n"
        "## 5. Key Findings\n"
        "- Custom block names must preserve about 10 words up to 120 characters.\n\n"
        "## 7. Commitments & Constraints\n"
        "- Never expose raw secrets in pills or lake blocks.\n\n"
        "## 8. Next Steps\n"
        "- Verify CLI and MCP parity tests pass cleanly.\n"
    )
    records = [
        {
            "type": "CHECKPOINT",
            "step_index": 491,
            "timestamp": "2026-11-15T15:00:00Z",
            "content": checkpoint_md,
        },
        {
            "type": "USER_INPUT",
            "step_index": 492,
            "timestamp": "2026-11-15T15:01:00Z",
            "content": "Wire up read-session --pills and --track-pill with 10-word block names.",
        },
        {
            "type": "assistant",
            "step_index": 493,
            "timestamp": "2026-11-15T15:02:00Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Inspecting cli.py and mcp_server.py now."},
                    {
                        "type": "tool_use",
                        "name": "read_file",
                        "input": {"Path": str(ws_dir / "AGENTS.md")},
                    },
                ],
                "usage": {"input_tokens": 12500, "output_tokens": 420},
            },
        },
    ]
    transcript_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    comps = _load_components(db_path)
    lake = comps["lake"]
    lake.create_concept(
        canonical_name="storage_wal",
        category="architecture",
        value="SQLite WAL mode enabled",
        summary="WAL storage constraint",
        pinned=True,
        source_agent_id=agent_id,
    )
    sess = AgentSession(
        agent_id=agent_id,
        harness_type="antigravity",
        model_id="gemini-2.5-pro",
        max_context_tokens=1_000_000,
        used_tokens=125_000,
        transcript_path=str(transcript_file),
        metadata={
            "cwd": str(ws_dir),
            "injected_concepts": ["storage_wal"],
            "injected_fidelity": {"storage_wal": "full"},
            "capsule_sidecar_path": str(sidecar_file),
        },
    )
    lake.upsert_agent_session(sess)
    return {
        "db_path": db_path,
        "agent_id": agent_id,
        "lake": lake,
        "secret_val": secret_val,
        "comps": comps,
    }


def test_cli_read_session_pills_json_and_text_across_strata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _build_session_fixture(tmp_path)
    db_path = fx["db_path"]
    agent_id = fx["agent_id"]

    # 1. JSON output across all strata
    rc = main(["--db", db_path, "read-session", "--agent-id", agent_id, "--pills", "--json"])
    assert rc == 0
    raw_json = capsys.readouterr().out
    assert fx["secret_val"] not in raw_json
    data = json.loads(raw_json)
    assert data["status"] == "ok"
    assert data["agent_id"] == agent_id
    assert data["counts"]["total_pills"] > 0
    assert "by_stratum" in data["counts"]
    for stratum_key in ("capsule", "checkpoint", "rules", "files", "turns"):
        assert stratum_key in data["counts"]["by_stratum"]

    strata_seen = {p["stratum"] for p in data["pills"]}
    assert {"capsule", "checkpoint", "rules", "files", "turns"}.issubset(strata_seen)

    framing_pills = [
        p for p in data["pills"] if p["stratum"] == "checkpoint" and "Resumption Frame" in p["title"]
    ]
    assert framing_pills, "Expected Compaction Resumption Frame pill in checkpoint stratum"
    assert framing_pills[0]["kind"] == "idea"

    # 2. Stratum + filter flags
    rc_cp = main(
        [
            "--db",
            db_path,
            "read-session",
            "--agent-id",
            agent_id,
            "--pills",
            "--stratum",
            "checkpoint",
            "--filter",
            "ephemeral",
            "--json",
        ]
    )
    assert rc_cp == 0
    cp_data = json.loads(capsys.readouterr().out)
    assert cp_data["pills"]
    assert all(p["stratum"] == "checkpoint" and not p["tracked"] for p in cp_data["pills"])

    # 3. Human-readable output (without --json)
    rc_txt = main(["--db", db_path, "read-session", "--agent-id", agent_id, "--pills"])
    assert rc_txt == 0
    text_out = capsys.readouterr().out
    assert fx["secret_val"] not in text_out
    assert "Session X-Ray Pills:" in text_out
    assert ("●" in text_out) or ("○" in text_out)
    assert any(g in text_out for g in ("◆", "✦", "▲", "■", "✕"))
    assert "Compaction Resumption Frame" in text_out


def test_cli_read_session_track_pill_with_ten_word_block_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _build_session_fixture(tmp_path)
    db_path = fx["db_path"]
    agent_id = fx["agent_id"]

    # Discover an ephemeral checkpoint pill
    assert main(["--db", db_path, "read-session", "--agent-id", agent_id, "--pills", "--stratum", "checkpoint", "--json"]) == 0
    cp_data = json.loads(capsys.readouterr().out)
    framing = next(p for p in cp_data["pills"] if "Resumption Frame" in p["title"])
    pill_id = framing["pill_id"]
    assert framing["tracked"] is False

    # Track with a 10-word block name, kind override, and --pin
    rc = main(
        [
            "--db",
            db_path,
            "read-session",
            "--agent-id",
            agent_id,
            "--track-pill",
            pill_id,
            "--block-name",
            TEN_WORD_BLOCK_NAME,
            "--kind",
            "decision",
            "--pin",
            "--json",
        ]
    )
    assert rc == 0
    track_data = json.loads(capsys.readouterr().out)
    tb = track_data["tracked_block"]
    assert tb["canonical_name"] == TEN_WORD_BLOCK_NAME
    assert len(tb["canonical_name"].split()) == 10
    assert tb["category"] == "decision"
    assert tb["pinned"] is True

    # Verify persistence in ContextLake directly
    lake = _load_components(db_path)["lake"]
    persisted = lake.get_concept(TEN_WORD_BLOCK_NAME)
    assert persisted is not None
    assert persisted.canonical_name == TEN_WORD_BLOCK_NAME
    assert persisted.pinned is True

    # Subsequent --pills call must show tracked=True for that pill
    assert main(["--db", db_path, "read-session", "--agent-id", agent_id, "--pills", "--stratum", "checkpoint", "--filter", "tracked", "--json"]) == 0
    after = json.loads(capsys.readouterr().out)
    matched = [p for p in after["pills"] if p["pill_id"] == pill_id]
    assert matched, f"Expected tracked pill {pill_id} in subsequent --pills --filter tracked call"
    assert matched[0]["tracked"] is True
    assert matched[0]["tracked_name"] == TEN_WORD_BLOCK_NAME
    assert matched[0]["pinned"] is True


def test_cli_read_session_missing_pill_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _build_session_fixture(tmp_path)
    rc = main(
        [
            "--db",
            fx["db_path"],
            "read-session",
            "--agent-id",
            fx["agent_id"],
            "--track-pill",
            "pill_does_not_exist",
            "--json",
        ]
    )
    assert rc == 1
    err = json.loads(capsys.readouterr().out)
    assert err["status"] == "error"


def test_mcp_session_pills_and_track_xray_pill(tmp_path: Path) -> None:
    fx = _build_session_fixture(tmp_path)
    comps = fx["comps"]
    mcp = ContextPalaceMCPServer(
        lake=comps["lake"],
        retriever=comps["retriever"],
        registry=comps["registry"],
    )

    # Legacy 6-tool contract for include_v2=False must remain intact
    legacy_names = [t["name"] for t in mcp.list_tools(include_v2=False)]
    assert legacy_names == [
        "context_query",
        "context_inject_capsule",
        "context_upsert",
        "context_forget",
        "context_time_travel",
        "context_window_status",
    ]

    v2_names = [t["name"] for t in mcp.get_tool_definitions()]
    assert "context_session_pills" in v2_names
    assert "context_track_xray_pill" in v2_names

    # 1. Call context_session_pills via JSON-RPC
    rpc_pills = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {
                "name": "context_session_pills",
                "arguments": {
                    "agent_id": fx["agent_id"],
                    "stratum": "checkpoint",
                    "filter_mode": "ephemeral",
                    "turn_limit": 20,
                },
            },
        }
    )
    assert rpc_pills["result"]["isError"] is False
    pills_res = rpc_pills["result"]["structuredContent"]
    assert pills_res["status"] == "ok"
    assert pills_res["counts"]["total_pills"] > 0
    assert pills_res["pills"]
    assert fx["secret_val"] not in json.dumps(pills_res)

    target_pill = next(p for p in pills_res["pills"] if "Resumption Frame" in p["title"])
    target_id = target_pill["pill_id"]

    # 2. Track the pill via context_track_xray_pill with ~10-word block_name
    rpc_track = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "context_track_xray_pill",
                "arguments": {
                    "agent_id": fx["agent_id"],
                    "pill_id": target_id,
                    "block_name": TEN_WORD_BLOCK_NAME,
                    "kind": "belief",
                    "pin": True,
                },
            },
        }
    )
    assert rpc_track["result"]["isError"] is False
    tracked = rpc_track["result"]["structuredContent"]
    assert tracked["node_id"]
    assert tracked["canonical_name"] == TEN_WORD_BLOCK_NAME
    assert tracked["category"] == "constraint"
    assert tracked["active_value"]
    assert tracked["summary"]
    assert tracked["pinned"] is True

    # 3. Subsequent context_session_pills call reflects tracked=True
    after_res = mcp.call_tool(
        "context_session_pills",
        {
            "agent_id": fx["agent_id"],
            "stratum": "checkpoint",
            "filter_mode": "tracked",
        },
    )
    matched = [p for p in after_res["pills"] if p["pill_id"] == target_id]
    assert matched
    assert matched[0]["tracked"] is True
    assert matched[0]["tracked_name"] == TEN_WORD_BLOCK_NAME

    # 4. Unknown pill_id returns JSON-RPC error
    bad_rpc = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 103,
            "method": "tools/call",
            "params": {
                "name": "context_track_xray_pill",
                "arguments": {"agent_id": fx["agent_id"], "pill_id": "missing_pill"},
            },
        }
    )
    assert bad_rpc["error"]["code"] == -32602

    # 5. Invalid stratum / filter_mode rejected cleanly
    with pytest.raises(ValueError):
        mcp.call_tool("context_session_pills", {"agent_id": fx["agent_id"], "stratum": "bogus"})
    with pytest.raises(ValueError):
        mcp.call_tool("context_session_pills", {"agent_id": fx["agent_id"], "filter_mode": "bogus"})


def test_cli_read_session_default_markdown_and_text_track(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _build_session_fixture(tmp_path)
    db_path = fx["db_path"]
    agent_id = fx["agent_id"]

    # Default read-session (without --pills) outputs markdown summary
    assert main(["--db", db_path, "read-session", "--agent-id", agent_id]) == 0
    md_out = capsys.readouterr().out
    assert "Session Context Inspector" in md_out
    assert fx["secret_val"] not in md_out

    # Track pill in text mode (without --json)
    assert main(["--db", db_path, "read-session", "--agent-id", agent_id, "--pills", "--stratum", "checkpoint", "--json"]) == 0
    cp_data = json.loads(capsys.readouterr().out)
    pill_id = cp_data["pills"][0]["pill_id"]

    assert (
        main(
            [
                "--db",
                db_path,
                "read-session",
                "--agent-id",
                agent_id,
                "--track-pill",
                pill_id,
                "--block-name",
                TEN_WORD_BLOCK_NAME,
            ]
        )
        == 0
    )
    txt = capsys.readouterr().out
    assert "Tracked block:" in txt
    assert TEN_WORD_BLOCK_NAME in txt
    assert "●" in txt
