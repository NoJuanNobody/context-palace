#!/usr/bin/env python3
"""
Antigravity Lifecycle Hook Handler for Context Palace (`context-palace`).
Implements the official Antigravity `hooks.json` stdin/stdout JSON contract for:
- `SessionStart`: Auto-detects the active model context window, registers the session in the
  Federated Context Lake, and injects a compact Context Capsule (`injectSteps`).
- `PreInvocation`: Checks live context window utilization and injects pinned/relevant subgraphs
  or compaction warnings when needed.
- `PostInvocation`: Incrementally extracts newly appended turns from `transcriptPath` into the
  SQLite WAL Context Lake (`~/.context_palace/context_lake.db`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from context_palace.consensus import ConsensusEngine
from context_palace.extractor import IncrementalDeltaExtractor
from context_palace.lake import ContextLake
from context_palace.model_registry import ModelContextRegistry
from context_palace.models import AgentSession, preserve_session_metadata
from context_palace.retrieval import (
    DualDirectionRetriever,
    compute_capsule_digest,
    default_capsule_sidecar_path,
    extract_sidecar_capsule_block,
    queue_session_capsule_inject,
)
from context_palace.secrets import scrub_text


def get_default_db_path() -> str:
    return os.environ.get(
        "CONTEXT_PALACE_DB",
        str(Path("~/.context_palace/context_lake.db").expanduser()),
    )


def _resolve_hook_session(
    *,
    lake: ContextLake,
    registry: ModelContextRegistry,
    agent_id: str,
    harness_type: str,
    transcript_path: Optional[str],
    model_name: str,
    force_upsert_on_start: bool = False,
) -> tuple[AgentSession, bool]:
    """Resolve or detect `agent_id` while preserving Blocks/capsule injection metadata."""
    existing_session = lake.get_agent_session(agent_id)
    is_headless_subagent = False
    tp_str = str(transcript_path).strip() if transcript_path else ""
    if tp_str and os.path.exists(tp_str):
        tp_obj = Path(tp_str)
        if "brain" in tp_obj.parts:
            try:
                raw_tp = tp_obj.read_text(encoding="utf-8", errors="ignore")
                if raw_tp.strip() and '"USER_INPUT"' not in raw_tp:
                    is_headless_subagent = True
            except OSError:
                pass
        detected = registry.detect_agent_session_from_file(tp_str, agent_id=agent_id)
        if detected.harness_type == "custom" and harness_type:
            detected.harness_type = harness_type
        if model_name and model_name.lower() not in ("auto", "none", ""):
            spec = registry.resolve_model_window(model_name)
            detected.model_id = spec.model_id
            detected.max_context_tokens = spec.max_context_tokens
        detected.last_processed_turn = (
            existing_session.last_processed_turn if existing_session is not None else 0
        )
        preserve_session_metadata(detected, existing_session)
        session = detected if is_headless_subagent else lake.upsert_agent_session(detected)
        return session, is_headless_subagent

    default_model = "claude-sonnet-4-5" if harness_type == "claude_code" else "gemini-4-argon"
    effective_model = (
        model_name
        if model_name and model_name.lower() not in ("auto", "none", "")
        else (existing_session.model_id if existing_session else default_model)
    )
    spec = registry.resolve_model_window(effective_model)
    session = AgentSession(
        agent_id=agent_id,
        harness_type=existing_session.harness_type if existing_session else harness_type,
        model_id=spec.model_id,
        max_context_tokens=spec.max_context_tokens,
        used_tokens=existing_session.used_tokens if existing_session else 0,
        transcript_path=tp_str or None,
        last_processed_turn=existing_session.last_processed_turn if existing_session else 0,
        last_byte_offset=existing_session.last_byte_offset if existing_session else 0,
        updated_at=time.time(),
    )
    preserve_session_metadata(session, existing_session)
    if not is_headless_subagent and (existing_session is not None or tp_str or force_upsert_on_start):
        lake.upsert_agent_session(session)
    return session, is_headless_subagent


def _prepare_capsule_delivery(
    *,
    lake: ContextLake,
    retriever: DualDirectionRetriever,
    session: AgentSession,
    task_query: str,
    is_start_event: bool,
    is_headless_subagent: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Decide whether a capsule should be injected into this invocation and return
    its payload + metadata, updating `last_injected_*` and clearing `pending_capsule_inject`.
    """
    if not isinstance(session.metadata, dict):
        session.metadata = {}
    meta = session.metadata
    pending = meta.get("pending_capsule_inject") if isinstance(meta.get("pending_capsule_inject"), dict) else None
    sidecar_path = str(meta.get("capsule_sidecar_path") or default_capsule_sidecar_path(session.agent_id))
    sidecar_file = Path(sidecar_path).expanduser()
    sidecar_block = extract_sidecar_capsule_block(sidecar_file) if sidecar_file.is_file() else None
    sidecar_mtime = sidecar_file.stat().st_mtime if sidecar_file.is_file() else 0.0
    last_injected_at = float(meta.get("last_injected_at") or 0.0)
    last_digest = str(meta.get("last_injected_digest") or "")
    sidecar_digest = compute_capsule_digest(sidecar_block) if sidecar_block else ""
    sidecar_is_fresh = bool(sidecar_block and sidecar_mtime > last_injected_at and sidecar_digest != last_digest)
    has_injected_list = bool(meta.get("injected_concepts"))

    if not (is_start_event or pending is not None or session.needs_compaction or sidecar_is_fresh or has_injected_list):
        return None

    effective_query = (
        task_query
        or str((pending or {}).get("query") or "")
        or ("architecture constraint pinned" if is_start_event else "")
    )
    use_external_sidecar = bool(
        not is_start_event
        and sidecar_is_fresh
        and pending is None
        and not has_injected_list
        and not session.needs_compaction
    )

    if use_external_sidecar and sidecar_block:
        payload_md = scrub_text(sidecar_block)
        fact_count = max(1, payload_md.count("\n  - "))
        tok_count = max(1, len(payload_md) // 4)
        cand_digest = sidecar_digest
    else:
        capsule = retriever.build_context_capsule(session=session, task_query=effective_query)
        if not capsule.nodes:
            if sidecar_block and (is_start_event or pending is not None or sidecar_is_fresh):
                payload_md = scrub_text(sidecar_block)
                fact_count = max(1, payload_md.count("\n  - "))
                tok_count = max(1, len(payload_md) // 4)
                cand_digest = sidecar_digest
            else:
                return None
        else:
            payload_md = capsule.markdown_payload
            fact_count = len(capsule.nodes)
            tok_count = capsule.capsule_tokens
            cand_digest = compute_capsule_digest(payload_md)

    if not (is_start_event or pending is not None or session.needs_compaction or sidecar_is_fresh):
        if cand_digest == last_digest:
            return None

    reason = str((pending or {}).get("reason") or ("compaction_alert" if session.needs_compaction else "capsule_sync"))
    meta.pop("pending_capsule_inject", None)
    meta["last_injected_digest"] = cand_digest
    meta["last_injected_at"] = time.time()
    if not is_headless_subagent:
        lake.upsert_agent_session(session)

    return {
        "markdown": payload_md,
        "fact_count": fact_count,
        "capsule_tokens": tok_count,
        "digest": cand_digest,
        "reason": reason,
        "sidecar_path": str(sidecar_file) if sidecar_file.is_file() else sidecar_path,
    }


def _ingest_transcript_if_present(
    *,
    lake: ContextLake,
    extractor: IncrementalDeltaExtractor,
    session: AgentSession,
    transcript_path: Optional[str],
    live_subagent: bool,
    force_ingest: bool,
    skip_dirs: tuple[str, ...],
) -> None:
    """Ingest or record transcript turns on invocation end without dropping session metadata."""
    tp_str = str(transcript_path).strip() if transcript_path else ""
    if not tp_str or not os.path.exists(tp_str):
        return
    from context_palace.transcript_context import parse_transcript_turns

    tp_parts = Path(tp_str).parts
    should_ingest_concepts = force_ingest or not any(d in tp_parts for d in skip_dirs)
    parsed_turns = parse_transcript_turns(tp_str)
    if should_ingest_concepts and parsed_turns:
        turns_list = [
            {**t, "content": str(t.get("content") or "")[:6000]}
            for t in parsed_turns
            if t.get("content")
        ]
        if turns_list:
            extractor.ingest_turns(lake=lake, session=session, turns=turns_list)
    elif parsed_turns and not live_subagent and hasattr(lake, "record_chat_turns"):
        lake.record_chat_turns(session.agent_id, parsed_turns[-300:])

    if not live_subagent:
        if any(d in tp_parts for d in skip_dirs):
            try:
                from context_palace.summarizer import sync_session_topics_to_lake

                sync_session_topics_to_lake(lake, [session])
            except Exception:
                pass
        lake.upsert_agent_session(session)
    elif hasattr(lake, "delete_agent_session"):
        lake.delete_agent_session(session.agent_id)


def handle_agy_hook_payload(
    payload: Dict[str, Any],
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process an Antigravity hook payload (camelCase JSON on stdin) and return the
    contract-compliant JSON response for stdout.
    """
    resolved_db = db_path or get_default_db_path()
    event_name = str(payload.get("hookEventName") or "")
    conv_id = str(payload.get("conversationId") or "unknown")
    transcript_path = payload.get("transcriptPath")
    model_name = str(payload.get("modelName") or "auto")
    last_user_input = str(payload.get("lastUserInput") or "")

    lake = ContextLake(resolved_db)
    registry = ModelContextRegistry()
    retriever = DualDirectionRetriever(lake=lake)
    extractor = IncrementalDeltaExtractor(consensus_engine=ConsensusEngine())

    agent_id = f"agy-{conv_id[:8]}" if conv_id != "unknown" else "agy-session"
    session, is_headless_subagent = _resolve_hook_session(
        lake=lake,
        registry=registry,
        agent_id=agent_id,
        harness_type="antigravity",
        transcript_path=str(transcript_path) if transcript_path else None,
        model_name=model_name,
        force_upsert_on_start=(event_name == "SessionStart"),
    )

    if event_name == "SessionStart":
        delivery = _prepare_capsule_delivery(
            lake=lake,
            retriever=retriever,
            session=session,
            task_query=last_user_input or "architecture constraint pinned",
            is_start_event=True,
            is_headless_subagent=is_headless_subagent,
        )
        if delivery is None:
            return {}
        user_md = (
            f"**Context Palace Attached** (`{session.model_id}` | "
            f"`{session.used_tokens:,} / {session.max_context_tokens:,}` tokens | "
            f"`{delivery['fact_count']}` active facts injected)"
        )
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": delivery["markdown"],
                        "metadata": {
                            "user_markdown": user_md,
                        },
                    }
                }
            ]
        }

    if event_name == "PreInvocation":
        delivery = _prepare_capsule_delivery(
            lake=lake,
            retriever=retriever,
            session=session,
            task_query=last_user_input,
            is_start_event=False,
            is_headless_subagent=is_headless_subagent,
        )
        if delivery is not None:
            if session.needs_compaction:
                msg = (
                    f"[Context Palace Alert] Session `{session.agent_id}` on `{session.model_id}` "
                    f"is at {session.utilization_pct:.1f}% context capacity "
                    f"({session.used_tokens:,}/{session.max_context_tokens:,} tokens).\n"
                    f"{delivery['markdown']}"
                )
                user_md = (
                    f"⚠️ **Context Palace Compaction Alert**: `{session.utilization_pct:.1f}%` "
                    f"of `{session.model_id}` window used (`{session.remaining_headroom:,}` headroom left)."
                )
            else:
                msg = f"[Context Palace Capsule Push] ({delivery['reason']})\n{delivery['markdown']}"
                user_md = (
                    f"💉 **Context Palace Capsule Injected** (`{delivery['fact_count']}` facts · "
                    f"`{delivery['capsule_tokens']:,}` tok · `{delivery['reason']}`)"
                )
            return {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": msg,
                            "metadata": {
                                "user_markdown": user_md,
                            },
                        }
                    }
                ],
                "terminationBehavior": "",
            }
        return {"injectSteps": [], "terminationBehavior": ""}

    if event_name == "PostInvocation":
        _ingest_transcript_if_present(
            lake=lake,
            extractor=extractor,
            session=session,
            transcript_path=str(transcript_path) if transcript_path else None,
            live_subagent=is_headless_subagent,
            force_ingest=bool(payload.get("ingestConcepts")),
            skip_dirs=("brain",),
        )
        return {"injectSteps": [], "terminationBehavior": ""}

    return {}


def handle_claude_hook_payload(
    payload: Dict[str, Any],
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process a Claude Code hook payload (`SessionStart`, `UserPromptSubmit`, `PreCompact`, `Stop`, `SessionEnd`)
    and return the Claude Code hook JSON response (`hookSpecificOutput.additionalContext` or `{}`).
    """
    resolved_db = db_path or get_default_db_path()
    event_name = str(payload.get("hook_event_name") or payload.get("hookEventName") or "")
    session_id = str(payload.get("session_id") or payload.get("conversationId") or "").strip()
    transcript_path = payload.get("transcript_path") or payload.get("transcriptPath")
    model_name = str(payload.get("model") or payload.get("modelName") or "auto")
    prompt_text = str(payload.get("prompt") or payload.get("lastUserInput") or "")

    lake = ContextLake(resolved_db)
    registry = ModelContextRegistry()
    retriever = DualDirectionRetriever(lake=lake)
    extractor = IncrementalDeltaExtractor(consensus_engine=ConsensusEngine())

    if transcript_path:
        agent_id = registry._derive_agent_id(Path(str(transcript_path)).expanduser(), "claude_code")
    elif session_id:
        agent_id = f"claude_code-{session_id[:12]}"
    else:
        agent_id = "claude_code-session"

    session, _ = _resolve_hook_session(
        lake=lake,
        registry=registry,
        agent_id=agent_id,
        harness_type="claude_code",
        transcript_path=str(transcript_path) if transcript_path else None,
        model_name=model_name,
        force_upsert_on_start=(event_name in ("SessionStart", "PreCompact")),
    )

    if event_name == "SessionStart":
        delivery = _prepare_capsule_delivery(
            lake=lake,
            retriever=retriever,
            session=session,
            task_query=prompt_text or "architecture constraint pinned",
            is_start_event=True,
        )
        if delivery is None:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": delivery["markdown"],
            }
        }

    if event_name == "UserPromptSubmit":
        delivery = _prepare_capsule_delivery(
            lake=lake,
            retriever=retriever,
            session=session,
            task_query=prompt_text,
            is_start_event=False,
        )
        if delivery is None:
            return {}
        prefix = (
            f"[Context Palace Alert] Session `{session.agent_id}` on `{session.model_id}` "
            f"is at {session.utilization_pct:.1f}% context capacity.\n"
            if session.needs_compaction
            else f"[Context Palace Capsule Push] ({delivery['reason']})\n"
        )
        return {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": f"{prefix}{delivery['markdown']}",
            }
        }

    if event_name == "PreCompact":
        # Persist a fresh sidecar and queue immediate re-injection when SessionStart(compact) runs
        capsule = retriever.build_context_capsule(
            session=session,
            task_query=prompt_text or "architecture constraint pinned",
        )
        sidecar_path = str(
            (session.metadata or {}).get("capsule_sidecar_path") or default_capsule_sidecar_path(session.agent_id)
        )
        if capsule.nodes:
            retriever.inject_into_sidecar(capsule, sidecar_path)
            queue_session_capsule_inject(
                lake,
                session.agent_id,
                markdown_payload=capsule.markdown_payload,
                capsule_tokens=capsule.capsule_tokens,
                sidecar_path=sidecar_path,
                reason="pre_compact",
                query=prompt_text,
            )
        return {}

    if event_name in ("Stop", "SessionEnd"):
        _ingest_transcript_if_present(
            lake=lake,
            extractor=extractor,
            session=session,
            transcript_path=str(transcript_path) if transcript_path else None,
            live_subagent=False,
            force_ingest=bool(payload.get("ingestConcepts")),
            skip_dirs=("projects", "brain"),
        )
        return {}

    return {}


def main() -> int:
    raw_stdin = sys.stdin.read().strip()
    if not raw_stdin:
        sys.stdout.write("{}\n")
        return 0
    try:
        payload = json.loads(raw_stdin)
        if not isinstance(payload, dict):
            sys.stdout.write("{}\n")
            return 0
        resp = handle_agy_hook_payload(payload)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
        return 0
    except Exception:
        # Never block or crash the Antigravity agent loop if a hook encounters an error
        sys.stdout.write("{}\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
