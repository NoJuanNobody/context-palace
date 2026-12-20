"""End-to-end tests verifying compact & inject wiring across TUI, CLI, MCP, Antigravity hooks, and Claude Code hooks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from context_palace.agy_hook import handle_agy_hook_payload, handle_claude_hook_payload
from context_palace.cli import _load_components, main
from context_palace.lake import ContextLake
from context_palace.mcp_server import ContextPalaceMCPServer
from context_palace.models import AgentSession
from context_palace.retrieval import CAPSULE_START_MARKER


def _setup_lake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_id: str = "agy-12345678") -> tuple[str, dict]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_CAPSULE_DIR", str(tmp_path / ".context_palace" / "capsules"))
    db_path = str(tmp_path / ".context_palace" / "context_lake.db")
    comps = _load_components(db_path)
    lake: ContextLake = comps["lake"]
    lake.upsert_agent_session(
        AgentSession(
            agent_id=agent_id,
            harness_type="antigravity" if agent_id.startswith("agy-") else "claude_code",
            model_id="gemini-4-argon" if agent_id.startswith("agy-") else "claude-sonnet-4-5",
            max_context_tokens=1_000_000 if agent_id.startswith("agy-") else 200_000,
            used_tokens=20_000,
        )
    )
    return db_path, comps


def test_action_p_writes_default_sidecar_and_queues_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, comps = _setup_lake(tmp_path, monkeypatch, agent_id="agy-aabbccdd")
    tui = comps["tui"]
    lake: ContextLake = comps["lake"]

    tui.execute_key_action(
        "c",
        {
            "canonical_name": "sidecar_target_fact",
            "category": "architecture",
            "value": "Pin must write sidecar and queue live delivery",
            "pinned": False,
        },
    )

    res = tui.execute_key_action(
        "p",
        {"node_id_or_name": "sidecar_target_fact", "agent_id": "agy-aabbccdd", "query": "sidecar"},
    )
    sidecar = tmp_path / ".context_palace" / "capsules" / "agy-aabbccdd.md"
    assert res["sidecar_path"] == str(sidecar)
    assert sidecar.exists()
    assert "sidecar_target_fact" in sidecar.read_text(encoding="utf-8")
    assert tui.last_capsule["sidecar_path"] == str(sidecar)

    sess = lake.get_agent_session("agy-aabbccdd")
    assert sess is not None
    assert sess.metadata.get("pending_capsule_inject", {}).get("reason") == "pin_inject"


def test_compact_action_and_unpin_prioritize_fused_capsule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, comps = _setup_lake(tmp_path, monkeypatch, agent_id="agy-11223344")
    tui = comps["tui"]
    lake: ContextLake = comps["lake"]

    # Create two unpinned blocks and an unrelated global block
    tui.execute_key_action(
        "c", {"canonical_name": "alpha_rule", "category": "architecture", "value": "Alpha architectural rule", "pinned": False}
    )
    tui.execute_key_action(
        "c", {"canonical_name": "beta_rule", "category": "decision", "value": "Beta design choice", "pinned": False}
    )

    # First run compact with <2 injected blocks: writes sidecar & queues compact_inject
    prep = tui.execute_key_action("compact", {"agent_id": "agy-11223344", "query": "alpha beta"})
    sidecar = tmp_path / ".context_palace" / "capsules" / "agy-11223344.md"
    assert prep["fused_count"] == 0
    assert prep["queued"] is True
    assert sidecar.exists()

    # Now drop two non-pinned blocks onto window; lake_to_window auto-pins them
    tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": "alpha_rule", "agent_id": "agy-11223344"})
    tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": "beta_rule", "agent_id": "agy-11223344"})
    assert lake.get_concept("alpha_rule").pinned is True

    # Also test that 's' upsert preserves metadata before compacting
    tui.execute_key_action("s", {"op": "upsert", "agent_id": "agy-11223344", "used_tokens": 25_000})
    assert lake.get_agent_session("agy-11223344").metadata.get("injected_concepts") == ["beta_rule", "alpha_rule"]

    comp = tui.execute_key_action("compact", {"agent_id": "agy-11223344"})
    cap_name = comp["capsule"]
    assert comp["fused_count"] == 2
    assert cap_name.startswith("capsule_agy_11223344_")
    # Auto-pinned sources were unpinned on compact, leaving the fused capsule cleanly prioritized
    assert lake.get_concept("alpha_rule").pinned is False
    assert lake.get_concept("beta_rule").pinned is False
    sidecar_text = sidecar.read_text(encoding="utf-8")
    assert cap_name in sidecar_text
    assert lake.get_agent_session("agy-11223344").metadata.get("pending_capsule_inject", {}).get("reason") == "compact_window"

    # Undo restores pins and removes tombstone capsule
    tui.execute_key_action("dnd", {"op": "undo_compaction", "agent_id": "agy-11223344"})
    assert lake.get_concept("alpha_rule").pinned is True
    assert lake.get_concept("beta_rule").pinned is True


def test_agy_hook_preserves_metadata_and_delivers_queued_capsule_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, comps = _setup_lake(tmp_path, monkeypatch, agent_id="agy-50cdbc87")
    tui = comps["tui"]
    lake: ContextLake = comps["lake"]

    transcript = tmp_path / "brain" / "50cdbc87-38dd-4d1e-921d-3cef7cb399b9" / ".system_generated" / "logs" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Wire up compact inject"}) + "\n",
        encoding="utf-8",
    )

    tui.execute_key_action(
        "c", {"canonical_name": "wired_constraint", "category": "constraint", "value": "Deliver TUI pushes on next turn", "pinned": False}
    )
    tui.execute_key_action(
        "dnd", {"op": "lake_to_window", "node_id_or_name": "wired_constraint", "agent_id": "agy-50cdbc87"}
    )

    # First PreInvocation below 80% delivers the pending capsule immediately!
    resp1 = handle_agy_hook_payload(
        {
            "conversationId": "50cdbc87-38dd-4d1e-921d-3cef7cb399b9",
            "transcriptPath": str(transcript),
            "modelName": "gemini-4-argon",
            "lastUserInput": "Hello",
            "hookEventName": "PreInvocation",
        },
        db_path=db_path,
    )
    assert len(resp1["injectSteps"]) == 1
    sys_msg = resp1["injectSteps"][0]["systemMessage"]
    assert "metadata" not in sys_msg
    assert "wired_constraint" in sys_msg["systemMessage"]
    assert "Context Palace Capsule Injected" in sys_msg["systemMessage"]

    # Metadata must still hold injected_concepts + last_injected_digest, with pending cleared
    sess_after = lake.get_agent_session("agy-50cdbc87")
    assert sess_after.metadata.get("injected_concepts") == ["wired_constraint"]
    assert "pending_capsule_inject" not in sess_after.metadata
    assert sess_after.metadata.get("last_injected_digest")

    # Second PreInvocation with no changes must NOT spam duplicates
    resp2 = handle_agy_hook_payload(
        {
            "conversationId": "50cdbc87-38dd-4d1e-921d-3cef7cb399b9",
            "transcriptPath": str(transcript),
            "modelName": "gemini-4-argon",
            "lastUserInput": "Another prompt",
            "hookEventName": "PreInvocation",
        },
        db_path=db_path,
    )
    assert resp2 == {"injectSteps": [], "terminationBehavior": ""}

    # PostInvocation must also preserve injected_concepts and last_injected_digest
    handle_agy_hook_payload(
        {
            "conversationId": "50cdbc87-38dd-4d1e-921d-3cef7cb399b9",
            "transcriptPath": str(transcript),
            "modelName": "gemini-4-argon",
            "hookEventName": "PostInvocation",
        },
        db_path=db_path,
    )
    sess_post = lake.get_agent_session("agy-50cdbc87")
    assert sess_post.metadata.get("injected_concepts") == ["wired_constraint"]
    assert sess_post.metadata.get("last_injected_digest")


def test_claude_hook_lifecycle_and_install_claude_mod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_PALACE_CAPSULE_DIR", str(tmp_path / ".context_palace" / "capsules"))
    db_path = str(tmp_path / ".context_palace" / "context_lake.db")

    # Seed settings.json with existing hook to confirm non-destructive idempotent merge
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        json.dumps(
            {
                "model": "opus",
                "hooks": {
                    "SessionStart": [{"hooks": [{"type": "command", "command": "/existing/cc-status"}]}],
                    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "/existing/cc-status"}]}],
                },
            }
        ),
        encoding="utf-8",
    )

    rc = main(["install-claude-mod", "--settings-path", str(settings)])
    assert rc == 0
    install_out = json.loads(capsys.readouterr().out)
    assert install_out["status"] == "ok"
    # Running twice remains idempotent
    assert main(["install-claude-mod", "--settings-path", str(settings)]) == 0
    capsys.readouterr()

    cfg = json.loads(settings.read_text(encoding="utf-8"))
    assert cfg["hooks"]["SessionStart"][0]["hooks"][0]["command"] == "/existing/cc-status"
    assert len(cfg["hooks"]["SessionStart"]) == 2
    assert "claude-hook" in cfg["hooks"]["UserPromptSubmit"][1]["hooks"][0]["command"]
    assert "PreCompact" in cfg["hooks"] and "Stop" in cfg["hooks"]

    # Create Claude transcript and test SessionStart / UserPromptSubmit / PreCompact / Stop
    claude_tp = tmp_path / ".claude" / "projects" / "demo" / "91cb42bf-2e5f-4111-8888-1234567890ab.jsonl"
    claude_tp.parent.mkdir(parents=True, exist_ok=True)
    claude_tp.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "Check Claude hook sync"}}) + "\n",
        encoding="utf-8",
    )

    lake = ContextLake(db_path)
    lake.create_concept(
        canonical_name="claude_capsule_rule",
        category="architecture",
        value="Claude Code receives additionalContext from Context Palace",
        pinned=True,
    )

    start_resp = handle_claude_hook_payload(
        {
            "hook_event_name": "SessionStart",
            "session_id": "91cb42bf-2e5f-4111-8888-1234567890ab",
            "transcript_path": str(claude_tp),
        },
        db_path=db_path,
    )
    assert start_resp["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "claude_capsule_rule" in start_resp["hookSpecificOutput"]["additionalContext"]

    # Queue new block via TUI compact action on claude_code-91cb42bf-2e5
    comps = _load_components(db_path)
    comps["tui"].execute_key_action(
        "compact", {"agent_id": "claude_code-91cb42bf-2e5", "query": "claude_capsule_rule"}
    )
    prompt_resp = handle_claude_hook_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "91cb42bf-2e5f-4111-8888-1234567890ab",
            "transcript_path": str(claude_tp),
            "prompt": "Proceed",
        },
        db_path=db_path,
    )
    assert prompt_resp["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "claude_capsule_rule" in prompt_resp["hookSpecificOutput"]["additionalContext"]

    # Subsequent idle turn returns {}
    idle_resp = handle_claude_hook_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "91cb42bf-2e5f-4111-8888-1234567890ab",
            "transcript_path": str(claude_tp),
            "prompt": "Next",
        },
        db_path=db_path,
    )
    assert idle_resp == {}

    # PreCompact refreshes sidecar and queues post-compaction injection
    pre_resp = handle_claude_hook_payload(
        {
            "hook_event_name": "PreCompact",
            "session_id": "91cb42bf-2e5f-4111-8888-1234567890ab",
            "transcript_path": str(claude_tp),
        },
        db_path=db_path,
    )
    assert pre_resp == {}
    sidecar = tmp_path / ".context_palace" / "capsules" / "claude_code-91cb42bf-2e5.md"
    assert CAPSULE_START_MARKER in sidecar.read_text(encoding="utf-8")
    assert lake.get_agent_session("claude_code-91cb42bf-2e5").metadata.get("pending_capsule_inject", {}).get("reason") == "pre_compact"


def test_mcp_inject_and_tui_compact_buttons_wire_to_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    textual = pytest.importorskip("textual")
    assert textual is not None
    from context_palace.tui_app import ContextPalaceApp, CrudHubScreen

    db_path, comps = _setup_lake(tmp_path, monkeypatch, agent_id="agy-99998888")
    tui = comps["tui"]
    lake: ContextLake = comps["lake"]
    lake.create_concept(
        canonical_name="ui_compact_check",
        category="config",
        value="UI Compact button must write sidecar and queue hook",
        pinned=True,
    )

    # MCP sidecar injection also queues delivery
    mcp = ContextPalaceMCPServer(lake)
    mcp_sidecar = tmp_path / ".context_palace" / "capsules" / "agy-99998888.md"
    mcp_res = mcp.call_tool(
        "context_inject_capsule",
        {"agent_id": "agy-99998888", "task_query": "ui_compact_check", "sidecar_path": str(mcp_sidecar)},
    )
    assert mcp_res["sidecar_injected"] is True
    assert mcp_res.get("queued") is True
    assert mcp_sidecar.exists()

    # Clear queue then press CrudHub [Compact] action via Pilot
    sess = lake.get_agent_session("agy-99998888")
    sess.metadata.pop("pending_capsule_inject", None)
    lake.upsert_agent_session(sess)

    async def scenario() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        async with app.run_test(size=(180, 48)) as pilot:
            await pilot.pause()
            app.action_open_crud_hub()
            await pilot.pause()
            assert isinstance(app.screen, CrudHubScreen)
            app.screen.action_compact_agent("agy-99998888")
            await pilot.pause()
            app.screen.action_close()
            await pilot.pause()
            app.action_compact_agent("agy-99998888")
            await pilot.pause()

    asyncio.run(scenario())
    assert lake.get_agent_session("agy-99998888").metadata.get("pending_capsule_inject", {}).get("reason") == "compact_inject"
    assert mcp_sidecar.exists()


def test_agy_hook_delivers_queued_sidecar_capsule_verbatim_on_short_user_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, comps = _setup_lake(tmp_path, monkeypatch, agent_id="agy-77665544")
    tui = comps["tui"]
    tui.execute_key_action(
        "c",
        {
            "canonical_name": "queued_canary_rule",
            "category": "architecture",
            "value": "CANARY-QUEUED-CAPSULE-OK",
            "pinned": True,
        },
    )
    res = tui.execute_key_action(
        "p",
        {
            "node_id_or_name": "queued_canary_rule",
            "agent_id": "agy-77665544",
            "query": "queued_canary_rule",
            "reason": "cli_inject",
        },
    )
    assert res["queued"] is True

    hook_resp = handle_agy_hook_payload(
        {
            "conversationId": "77665544-0000-0000-0000-000000000000",
            "modelName": "gemini-4-hydrogen",
            "lastUserInput": "yes",
            "hookEventName": "PreInvocation",
        },
        db_path=db_path,
    )
    assert len(hook_resp["injectSteps"]) == 1
    sys_msg = hook_resp["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "queued_canary_rule" in sys_msg
    assert "CANARY-QUEUED-CAPSULE-OK" in sys_msg
