"""End-to-end tests for secrets-in-transit integration across Context Palace."""

from __future__ import annotations

from tests.fixtures.fake_secrets import fake_anthropic_key, fake_aws_key, fake_github_pat, fake_openai_key, fake_openrouter_key, fake_slack_token, fake_stripe_key
import io
import json
import os
import sqlite3
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from context_palace.agy_hook import handle_agy_hook_payload
from context_palace.blocks import GLYPH, KIND_OF_CATEGORY, build_blocks
from context_palace.cli import _FallbackRetriever, _FallbackSQLiteContextLake, main as cli_main
from context_palace.conversation import ConversationalMemoryPalace
from context_palace.extractor import IncrementalDeltaExtractor
from context_palace.lake import ContextLake
from context_palace.mcp_server import ContextPalaceMCPServer
from context_palace.model_registry import ModelContextRegistry
from context_palace.models import AgentSession, ConflictResolutionEvent
from context_palace.retrieval import DualDirectionRetriever
from context_palace.secrets import (
    check_secret_block,
    compute_fingerprint,
    exec_with_secret_blocks,
    parse_secret_block_value,
    register_secret_block,
)
from context_palace.summarizer import (
    CATEGORY_SHAPE_MAP,
    explain_concept_node,
    is_substantive_prompt,
    summarize_concept,
    sync_session_topics_to_lake,
)
from context_palace.tui import MemoryPalaceTUI


class FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _dump_db_text(db_path: Path) -> str:
    conn = sqlite3.connect(str(db_path))
    parts = []
    for (tbl,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for row in conn.execute(f"SELECT * FROM {tbl}").fetchall():
            parts.append(" ".join(str(x) for x in row))
    conn.close()
    return "\n".join(parts)


def test_lake_scrubs_all_writes_and_enforces_secret_blocks(tmp_path: Path) -> None:
    db = tmp_path / "lake.db"
    lake = ContextLake(str(db))

    raw_ant = fake_anthropic_key()
    raw_url_pw = "superSecretDbPass99"
    raw_secret_val = "raw-unencrypted-token-material-9876"

    # Normal category holding leaked secrets gets scrubbed everywhere
    n1 = lake.create_concept(
        canonical_name="llm_setup",
        category="config",
        value=f"key={raw_ant} db=postgres://admin:{raw_url_pw}@db.internal:5432/prod",
        summary=f"configured with {raw_ant}",
    )
    assert raw_ant not in n1.active_value
    assert raw_ant not in n1.summary
    assert raw_url_pw not in n1.active_value
    assert "<REDACTED_ANTHROPIC_KEY:" in n1.active_value
    assert "<REDACTED_URL_CREDENTIALS:" in n1.active_value

    # Updating also scrubs
    n1_up = lake.update_concept(n1.node_id, new_value=f"updated POSTGRES_PASSWORD={raw_url_pw}")
    assert raw_url_pw not in n1_up.active_value

    # Category == 'secret' enforces metadata-only JSON (never raw secret)
    s_raw = lake.create_concept(
        canonical_name="stripe_live",
        category="secret",
        value=raw_secret_val,
        summary=f"contains {raw_secret_val}",
    )
    meta = parse_secret_block_value(s_raw.active_value)
    assert meta is not None
    assert meta["kind"] == "secret_ref"
    assert meta["fingerprint"] == compute_fingerprint(raw_secret_val)
    assert raw_secret_val not in s_raw.active_value
    assert raw_secret_val not in s_raw.summary

    # Category == 'secret' accepting valid URI handle wraps cleanly
    s_ref = lake.create_concept(
        canonical_name="railway_token",
        category="secret",
        value="keychain:railway-token",
    )
    ref_meta = parse_secret_block_value(s_ref.active_value)
    assert ref_meta is not None
    assert ref_meta["provider"] == "keychain"
    assert ref_meta["ref"] == "keychain:railway-token"

    # Session metadata & conflict event reasons are scrubbed
    sess = AgentSession(
        agent_id="claude-1",
        harness_type="claude_code",
        model_id="claude-sonnet-4",
        max_context_tokens=200_000,
        used_tokens=10_000,
        metadata={"leaked": fake_github_pat()},
    )
    lake.upsert_agent_session(sess)
    assert fake_github_pat()[:14] not in json.dumps(sess.metadata)

    lake.record_conflict_event(
        ConflictResolutionEvent(
            event_id="evt-1",
            node_id=n1.node_id,
            winning_revision_id="r1",
            losing_revision_id="r2",
            winning_agent_id="a1",
            losing_agent_id="a2",
            winning_score=0.9,
            losing_score=0.5,
            reason=f"overrode {raw_ant}",
            resolved_at=1.0,
        )
    )

    dump = _dump_db_text(db)
    assert raw_ant not in dump
    assert raw_url_pw not in dump
    assert raw_secret_val not in dump
    assert fake_github_pat() not in dump


def test_extractor_and_agy_hook_scrub_transcripts(tmp_path: Path) -> None:
    db = tmp_path / "hook.db"
    lake = ContextLake(str(db))
    extractor = IncrementalDeltaExtractor()

    secret = fake_openrouter_key()
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        json.dumps({"role": "user", "content": f"Remember that OPENROUTER_API_KEY is {secret} for deploy"}) + "\n",
        encoding="utf-8",
    )

    sess = AgentSession(
        agent_id="agy-worker",
        harness_type="antigravity",
        model_id="gemini-2.5-pro",
        max_context_tokens=1_000_000,
        used_tokens=5000,
        transcript_path=str(transcript),
    )
    lake.upsert_agent_session(sess)

    res = extractor.ingest_turns(
        lake=lake,
        session=sess,
        turns=[{"turn_id": 1, "agent_id": "agy-worker", "content": f"OPENROUTER_API_KEY = {secret}"}],
    )
    assert res["processed_turns"] == 1
    assert secret not in _dump_db_text(db)

    # Also check handle_agy_hook_payload PostInvocation does not store leaked secret
    secret2 = fake_slack_token()
    transcript.write_text(
        transcript.read_text(encoding="utf-8")
        + json.dumps({"turn_id": 2, "role": "user", "content": f"SLACK_BOT_TOKEN = {secret2}"})
        + "\n",
        encoding="utf-8",
    )
    handle_agy_hook_payload(
        {
            "hookEventName": "PostInvocation",
            "conversationId": "agy-worker",
            "transcriptPath": str(transcript),
            "modelName": "gemini-2.5-pro",
            "ingestConcepts": True,
        },
        db_path=str(db),
    )
    dump = _dump_db_text(db)
    assert secret not in dump
    assert secret2 not in dump


def test_conversation_mcp_and_tui_scrub_and_preserve_tool_contract(tmp_path: Path) -> None:
    db = tmp_path / "conv.db"
    lake = ContextLake(str(db))
    retriever = DualDirectionRetriever(lake)
    registry = ModelContextRegistry()
    conv = ConversationalMemoryPalace(lake=lake, retriever=retriever, registry=registry)

    leaked = fake_stripe_key()
    resp = conv.ask(f"Remember that stripe_api_key is {leaked}")
    assert leaked not in resp["answer"]
    assert all(leaked not in t.message for t in conv.history)
    assert leaked not in _dump_db_text(db)

    # MCP legacy 6-tool list contract must remain intact
    mcp = ContextPalaceMCPServer(lake=lake, retriever=retriever, registry=registry)
    assert [t["name"] for t in mcp.list_tools(include_v2=False)] == [
        "context_query",
        "context_inject_capsule",
        "context_upsert",
        "context_forget",
        "context_time_travel",
        "context_window_status",
    ]
    v2_names = [t["name"] for t in mcp.list_tools(include_v2=True)]
    assert "context_secret_register" in v2_names
    assert "context_secret_check" in v2_names

    # MCP context_upsert scrubs value and persists on real ContextLake
    mcp_key = fake_github_pat("1")
    up_res = mcp.call_tool(
        "context_upsert",
        {"canonical_name": "ci_bot_pat", "category": "config", "value": f"token={mcp_key}"},
    )
    assert mcp_key not in json.dumps(up_res)
    assert mcp_key not in _dump_db_text(db)

    # MCP context_secret_register + check with env: ref
    with patch.dict(os.environ, {"PALACE_TEST_SECRET": "mcp_secret_val_4321"}, clear=False):
        reg_res = mcp.call_tool(
            "context_secret_register",
            {
                "canonical_name": "palace_secret",
                "env_var": "PALACE_TEST_SECRET",
                "service": "palace",
                "ref": "env:PALACE_TEST_SECRET",
                "verify": True,
            },
        )
        assert reg_res["status"] == "ok"
        assert "mcp_secret_val_4321" not in json.dumps(reg_res)
        chk_res = mcp.call_tool("context_secret_check", {"name_or_id": "palace_secret"})
        assert chk_res["ok"] is True
        assert chk_res["fingerprint"] == compute_fingerprint("mcp_secret_val_4321")
        assert "mcp_secret_val_4321" not in json.dumps(chk_res)

    # TUI action 'c' scrubs raw secrets
    tui = MemoryPalaceTUI(lake=lake, retriever=retriever, registry=registry)
    aws_key = fake_aws_key()
    tui_res = tui.execute_key_action(
        "c",
        {"canonical_name": "aws_cred", "category": "config", "value": f"AWS_ACCESS_KEY_ID={aws_key}"},
    )
    assert aws_key not in json.dumps(tui_res)
    assert aws_key not in _dump_db_text(db)


def test_capsule_sidecar_blocks_and_summarizer_render_secret_handles(tmp_path: Path) -> None:
    assert KIND_OF_CATEGORY["secret"] == "fact"
    assert set(GLYPH) == {"belief", "idea", "decision", "fact", "conflict"}
    assert "secret" in CATEGORY_SHAPE_MAP

    # Standalone pasted secrets are not substantive prompts
    assert is_substantive_prompt(fake_anthropic_key()) is False
    assert is_substantive_prompt("Configure Stripe webhook verification") is True

    lake = ContextLake(str(tmp_path / "cap.db"))
    with patch.dict(os.environ, {"RAILWAY_API_TOKEN": "rw_secret_cap_9999"}, clear=False):
        register_secret_block(
            lake,
            canonical_name="railway_api_token",
            env_var="RAILWAY_API_TOKEN",
            service="railway",
            account="personal",
            ref="env:RAILWAY_API_TOKEN",
            pinned=True,
        )

    node = lake.get_concept("railway_api_token")
    assert node is not None
    sum_info = summarize_concept(node.canonical_name, node.active_value, node.summary, node.category)
    assert "RAILWAY_API_TOKEN" in sum_info["plain_english"]
    assert "env:RAILWAY_API_TOKEN" in sum_info["plain_english"]
    assert "rw_secret_cap_9999" not in sum_info["plain_english"]

    exp = explain_concept_node(node)
    assert exp["category_label"] == "SECRET HANDLE (IN-TRANSIT)"

    # Blocks build cleanly
    blocks = build_blocks([node])
    assert len(blocks) == 1 and blocks[0].kind == "fact"

    # Capsule & sidecar never leak raw secrets
    retriever = DualDirectionRetriever(lake)
    sess = AgentSession(
        agent_id="codex-1",
        harness_type="codex",
        model_id="gpt-5-codex",
        max_context_tokens=200_000,
        used_tokens=10_000,
    )
    capsule = retriever.build_context_capsule(sess, task_query="deploy railway")
    assert "env:RAILWAY_API_TOKEN" in capsule.markdown_payload
    assert "rw_secret_cap_9999" not in capsule.markdown_payload

    # Even if capsule payload is forcibly dirtied before sidecar write, inject_into_sidecar scrubs it
    capsule.markdown_payload += f"\nACCIDENTAL={fake_anthropic_key()}"
    sidecar = tmp_path / ".context_capsule.md"
    written = retriever.inject_into_sidecar(capsule, str(sidecar))
    assert "leakedInCapsule1234567890" not in written
    assert "leakedInCapsule1234567890" not in sidecar.read_text(encoding="utf-8")

    # Transcript sync scrubs topics/metadata before persisting
    bad_sess = AgentSession(
        agent_id="s-leak",
        harness_type="claude_code",
        model_id="claude-sonnet-4",
        max_context_tokens=200_000,
        used_tokens=5000,
        transcript_path=str(
            (tmp_path / "sync.jsonl")
            if False
            else str(tmp_path / "sync.jsonl")
        ),
    )
    (tmp_path / "sync.jsonl").write_text(
        json.dumps({"role": "user", "content": f"Deploy API using {fake_openai_key()} today"}) + "\n",
        encoding="utf-8",
    )
    lake.upsert_agent_session(bad_sess)
    sync_session_topics_to_lake(lake, [bad_sess])
    assert "1234567890abcdefghijklmnop" not in _dump_db_text(tmp_path / "cap.db")


def test_register_check_exec_and_cli_secret_commands_and_fallback(tmp_path: Path) -> None:
    db = tmp_path / "cli_sec.db"
    lake = ContextLake(str(db))

    kc_secret = "kc_super_secret_token_2026"
    calls = []

    def fake_runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        base = os.path.basename(cmd[0])
        if base == "security" and cmd[1] == "-i":
            return FakeProc(0)
        if base == "security" and "find-generic-password" in cmd:
            return FakeProc(0, stdout=kc_secret + "\n")
        env = kwargs.get("env", {})
        return FakeProc(0, stdout=f"stdout_leak:{env.get('RAILWAY_TOKEN')}", stderr=f"stderr_leak:{env.get('RAILWAY_TOKEN')}")

    reg = register_secret_block(
        lake,
        canonical_name="railway_token",
        env_var="RAILWAY_TOKEN",
        service="railway",
        account="personal",
        store_in_keychain=True,
        prompt_fn=lambda _p: kc_secret,
        runner=fake_runner,
    )
    assert reg["metadata"]["ref"] == "keychain:railway-token/personal"
    assert reg["metadata"]["fingerprint"] == compute_fingerprint(kc_secret)
    assert kc_secret not in _dump_db_text(db)

    chk = check_secret_block(lake, "railway_token", runner=fake_runner)
    assert chk["ok"] is True
    assert chk["matches_recorded"] is True
    assert kc_secret not in json.dumps(chk)

    ex = exec_with_secret_blocks(
        lake,
        ["railway", "up"],
        secret_specs=["railway_token"],
        runner=fake_runner,
    )
    assert ex["returncode"] == 0
    assert kc_secret not in ex["stdout"]
    assert kc_secret not in ex["stderr"]
    assert compute_fingerprint(kc_secret) in ex["stdout"]

    # CLI secret subcommands (add/list/check/exec) using env: ref
    cli_secret = "cli_palace_secret_value_888"
    with patch.dict(os.environ, {"PALACE_CLI_SECRET": cli_secret}, clear=False):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_add = cli_main([
                "--db", str(db),
                "secret", "add",
                "--name", "cli_secret_block",
                "--env-var", "PALACE_CLI_SECRET",
                "--service", "demo",
                "--ref", "env:PALACE_CLI_SECRET",
                "--json",
            ])
        assert rc_add == 0
        assert cli_secret not in buf.getvalue()

        buf_list = io.StringIO()
        with redirect_stdout(buf_list):
            rc_list = cli_main(["--db", str(db), "secret", "list", "--json"])
        assert rc_list == 0
        listed = json.loads(buf_list.getvalue())["secrets"]
        assert any(r["canonical_name"] == "cli_secret_block" for r in listed)

        buf_chk = io.StringIO()
        with redirect_stdout(buf_chk):
            rc_chk = cli_main(["--db", str(db), "secret", "check", "cli_secret_block", "--json"])
        assert rc_chk == 0
        assert cli_secret not in buf_chk.getvalue()
        assert json.loads(buf_chk.getvalue())["ok"] is True

        def cli_subproc(cmd, **kwargs):
            return FakeProc(0, stdout=f"child={kwargs['env']['PALACE_CLI_SECRET']}", stderr="")

        buf_exec = io.StringIO()
        with patch("subprocess.run", side_effect=cli_subproc), redirect_stdout(buf_exec):
            rc_exec = cli_main([
                "--db", str(db),
                "secret", "exec",
                "-s", "cli_secret_block",
                "--json",
                "--",
                "deploy-cmd",
            ])
        assert rc_exec == 0
        assert cli_secret not in buf_exec.getvalue()
        assert "<REDACTED_VALUE:" in json.loads(buf_exec.getvalue())["stdout"]

    # Fallback lake & retriever also scrub
    fb_db = tmp_path / "fallback.db"
    fb_lake = _FallbackSQLiteContextLake(str(fb_db))
    fb_key = fake_anthropic_key()
    fb_lake.create_concept("fb_cfg", "config", f"key={fb_key}")
    fb_lake.create_concept("fb_sec", "secret", "raw-fallback-pw-9999")
    fb_dump = _dump_db_text(fb_db)
    assert fb_key not in fb_dump
    assert "raw-fallback-pw-9999" not in fb_dump

    fb_ret = _FallbackRetriever(fb_lake)
    cap = fb_ret.build_context_capsule("agent-x")
    assert "sha256:" in cap.markdown_payload
    assert "raw-fallback-pw-9999" not in cap.markdown_payload
    fb_sidecar = fb_ret.inject_into_sidecar(cap, tmp_path / "fb_sidecar.md")
    assert "raw-fallback-pw-9999" not in fb_sidecar.read_text(encoding="utf-8")


def test_blocks_screen_and_detail_render_secret_block_safely(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from io import StringIO
    from rich.console import Console
    from textual.widgets import Static
    from context_palace.tui_app import ContextPalaceApp

    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "tui_blocks.db"
    lake = ContextLake(str(db))
    raw_secret = "tui_secret_value_never_displayed_777"
    with patch.dict(os.environ, {"STRIPE_SECRET_KEY": raw_secret}, clear=False):
        register_secret_block(
            lake,
            canonical_name="stripe_secret",
            env_var="STRIPE_SECRET_KEY",
            service="stripe",
            account="prod",
            ref="env:STRIPE_SECRET_KEY",
        )
    lake.upsert_agent_session(
        AgentSession(
            agent_id="worker-1",
            harness_type="claude_code",
            model_id="claude-sonnet-4",
            max_context_tokens=200_000,
            used_tokens=15_000,
        )
    )
    retriever = DualDirectionRetriever(lake)
    registry = ModelContextRegistry()
    tui = MemoryPalaceTUI(lake=lake, retriever=retriever, registry=registry)
    app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="light")

    seen: dict = {}

    async def _run() -> None:
        async with app.run_test(size=(160, 44)) as pilot:
            await pilot.press("b")
            await pilot.pause()
            scr = app.screen
            seen["screen"] = type(scr).__name__
            w = scr.query_one("#blocks-inspector", Static)
            widget_render = w.content if hasattr(w, "content") else w.render()
            con_w = Console(file=StringIO(), width=140)
            con_w.print(getattr(widget_render, "_renderable", widget_render))
            seen["inspector"] = con_w.file.getvalue()
            await pilot.press("enter")
            await pilot.pause()
            det = app.screen
            seen["detail_screen"] = type(det).__name__
            con2 = Console(file=StringIO(), width=140)
            con2.print(det.last_renderable)
            seen["detail"] = con2.file.getvalue()

    asyncio.run(_run())
    assert seen["screen"] == "BlocksScreen"
    assert "STRIPE_SECRET_KEY" in seen["inspector"]
    assert "env:STRIPE_SECRET_KEY" in seen["inspector"]
    assert raw_secret not in seen["inspector"]
    assert seen["detail_screen"] == "BlockDetailScreen"
    assert "STRIPE_SECRET_KEY" in seen["detail"]
    assert "env:STRIPE_SECRET_KEY" in seen["detail"]
    assert compute_fingerprint(raw_secret) in seen["detail"]
    assert raw_secret not in seen["detail"]

