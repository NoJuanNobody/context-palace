"""Tests for context_palace.xray_pills: 5-stratum Knowledge Pill decomposition, 10-word naming, scrubbing, and Lake tracking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from context_palace.lake import ContextLake
from context_palace.xray_pills import (
    KIND_TO_DEFAULT_CATEGORY,
    MAX_BLOCK_NAME_WORDS,
    PILL_FILTER_MODES,
    KnowledgePill,
    PillGroup,
    build_all_xray_pills,
    build_stratum_pills,
    group_pills,
    normalize_block_name,
    pill_tracking_counts,
    suggest_block_name,
    track_pill_as_block,
)
from tests.fixtures.fake_secrets import fake_anthropic_key, fake_github_pat, fake_slack_token


def _sample_report(rules_path: Path, secret_value: str) -> Dict[str, Any]:
    checkpoint_md = (
        "You are continuing work on the task described above, but you have lost access to the full conversation history. "
        "Use the structured summary below to resume without re-reading every file.\n\n"
        "# User Requests\n"
        "- Decompose Session Context X-Ray strata into clickable Knowledge Pills.\n"
        "- Support naming blocks up to ten descriptive words.\n\n"
        "## 1. Task Overview\n"
        "Building pure decomposition and Lake tracking for X-Ray pills.\n\n"
        "## 2. Done\n"
        "- Decided to keep pill rendering strictly on CellGrid without Textual imports.\n\n"
        "## 3. Files Already Read\n"
        "- context_palace/session_xray.py\n\n"
        "## 4. Code Map\n"
        "- context_palace/xray_pills.py: deterministic stratum parser.\n\n"
        "## 5. Key Findings\n"
        "- Conflict: oversized CLAUDE.md exceeds 10k tokens and crowds headroom.\n\n"
        "## 6. Active Context\n"
        "- Working inside isolated git worktree swarm/xray-pill-parser.\n\n"
        "## 7. Commitments & Constraints\n"
        "- Never expose raw API tokens inside persisted ConceptNode blocks.\n\n"
        "## 8. Next Steps\n"
        "- Run pytest suite and report completion on the swarm board.\n"
    )

    return {
        "status": "ok",
        "session": {
            "agent_id": "claude-code-dev",
            "used_tokens": 120_000,
            "max_context_tokens": 200_000,
            "utilization_pct": 60.0,
            "model_id": "claude-sonnet-4-5",
        },
        "palace_context": {
            "injected_concepts": [
                {
                    "name": "auth_passkey_decision",
                    "fidelity": "full",
                    "category": "decision",
                    "summary": "Use WebAuthn passkeys for operator login",
                }
            ],
            "pinned_nodes": [
                {
                    "canonical_name": "zero_exposure_secret_policy",
                    "category": "constraint",
                    "active_value": "All writes must pass through scrub_text",
                }
            ],
            "task_relevant_nodes": [
                {
                    "canonical_name": "xray_pill_layout_spec",
                    "category": "task",
                    "active_value": "Pack pills left-to-right across 2-3 columns",
                }
            ],
            "sidecar_path": "~/.context_palace/sidecar_dev.md",
            "sidecar_markdown": (
                "- [belief] Keep tests pure without Textual app startup when unit testing parsers\n"
                "- [idea] Add ten word block naming input to inspector\n"
            ),
            "sidecar_notes": ["Session delta: verified token estimation uses blocks.estimate_tokens"],
        },
        "instruction_files": [
            {
                "scope": "workspace",
                "name": rules_path.name,
                "path": str(rules_path),
                "tokens": 12_400,
                "est_tokens": 12_400,
            }
        ],
        "transcript_context": {
            "compaction_summaries": [
                {
                    "kind": "antigravity_checkpoint",
                    "step_index": 491,
                    "summary": checkpoint_md,
                }
            ],
            "attachments": [
                {
                    "kind": "hook_additional_context",
                    "label": "PreCompact Hook Context",
                    "preview": f"Injected capsule reminder token={secret_value}",
                }
            ],
            "files_touched": [
                {"path": "/Users/test/dev/context-palace/context_palace/session_xray.py", "references": 4},
                {"path": "/Users/test/dev/context-palace/context_palace/blocks.py", "references": 2},
            ],
            "tools_used": {
                "Edit": 5,
                "Read": 12,
                "Bash": 3,
            },
        },
        "turns": [
            {"turn_id": 10, "role": "user", "content": f"Please decompose X-Ray strata and scrub {secret_value}"},
            {"turn_id": 11, "role": "assistant", "content": "Decided to parse markdown headings and bullets into pills."},
        ],
    }


def test_exported_constants() -> None:
    assert MAX_BLOCK_NAME_WORDS == 10
    assert PILL_FILTER_MODES == ("all", "tracked", "ephemeral")
    assert KIND_TO_DEFAULT_CATEGORY == {
        "belief": "constraint",
        "idea": "task",
        "decision": "decision",
        "fact": "architecture",
        "conflict": "constraint",
    }


def test_normalize_and_suggest_block_name_support_10_words_and_scrub_secrets() -> None:
    ten_word_name = "Continuing work on task after losing full conversation history summary"
    assert len(ten_word_name.split()) == 10
    assert normalize_block_name(ten_word_name) == ten_word_name

    # Default max_words=12 clips 14 words cleanly without clipping 10-word names
    fourteen_words = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    norm12 = normalize_block_name(fourteen_words)
    assert len(norm12.split()) == 12

    slug = normalize_block_name(ten_word_name, allow_spaces=False)
    assert slug == "continuing_work_on_task_after_losing_full_conversation_history_summary"

    # Secret scrubbing in normalize_block_name and suggest_block_name
    secret = fake_anthropic_key()
    scrubbed_norm = normalize_block_name(f"API token constraint {secret} for worker")
    assert secret not in scrubbed_norm
    assert "<REDACTED_" in scrubbed_norm

    long_prompt = (
        "Continuing background orchestration for federated context lake compaction summary, "
        "pill decomposition, spatial rendering, inspector wrapping, and deterministic secret scrubbing "
        f"without leaking {fake_github_pat()}"
    )
    suggested = suggest_block_name(long_prompt, max_words=10)
    assert 6 <= len(suggested.split()) <= 10
    assert "REDACTED" not in suggested
    assert fake_github_pat() not in suggested

    suggested_slug = suggest_block_name(long_prompt, max_words=10, as_slug=True)
    assert "_" in suggested_slug
    assert len(suggested_slug.split("_")) <= 10


def test_checkpoint_stratum_extracts_resumption_frame_and_all_sections(tmp_path: Path) -> None:
    rules = tmp_path / "CLAUDE.md"
    rules.write_text("# Core Rules\n- Always verify tests.\n", encoding="utf-8")
    rep = _sample_report(rules, fake_slack_token())

    pills = build_stratum_pills(rep, "checkpoint")
    assert len(pills) >= 9
    assert all(p.stratum == "checkpoint" for p in pills)
    assert all(p.tokens >= 1 for p in pills)

    # Resumption frame pill is extracted as dedicated idea pill
    frame_pills = [p for p in pills if p.title == "Compaction Resumption Frame"]
    assert len(frame_pills) == 1
    frame = frame_pills[0]
    assert frame.kind == "idea"
    assert frame.group == "RESUMPTION FRAME & USER REQUESTS"
    assert "lost access to the full conversation history" in frame.content
    assert frame.origin == "antigravity_checkpoint · step 491"

    groups = {p.group for p in pills}
    assert "RESUMPTION FRAME & USER REQUESTS" in groups
    assert "TASK OVERVIEW & COMPLETED FIXES" in groups
    assert "KEY FINDINGS, CONFLICTS & CONSTRAINTS" in groups
    assert "NEXT STEPS & CODE MAP SNAPSHOTS" in groups

    # Alternate "RESUMING MY OWN TASK IN PROGRESS..." framing also extracts cleanly
    alt_rep = {
        "transcript_context": {
            "compaction_summaries": [
                {
                    "kind": "claude_compact",
                    "step_index": 77,
                    "summary": (
                        "RESUMING MY OWN TASK IN PROGRESS: continue implementing X-Ray pill tests.\n\n"
                        "## Next Steps\n"
                        "- Verify deterministic IDs.\n"
                    ),
                }
            ]
        }
    }
    alt_pills = build_stratum_pills(alt_rep, "checkpoint")
    assert alt_pills[0].title == "Compaction Resumption Frame"
    assert alt_pills[0].kind == "idea"
    assert alt_pills[1].group == "NEXT STEPS & CODE MAP SNAPSHOTS"

    # Deterministic IDs
    pills_again = build_stratum_pills(rep, "checkpoint")
    assert [p.pill_id for p in pills] == [p.pill_id for p in pills_again]


def test_rules_stratum_splits_headings_flags_bloat_and_scrubs_secrets(tmp_path: Path) -> None:
    secret = fake_anthropic_key()
    rules = tmp_path / "CLAUDE.md"
    rules.write_text(
        f"# Workspace Constraints\n- Never commit {secret}\n- Always run pytest\n\n"
        "## Formatting\n- Keep functions concise and typed.\n",
        encoding="utf-8",
    )
    rep = _sample_report(rules, fake_slack_token())

    pills = build_stratum_pills(rep, "rules")
    bloat = [p for p in pills if p.kind == "conflict" and "bloat" in p.summary]
    assert len(bloat) == 1
    assert bloat[0].tokens == 12_400

    directives = [p for p in pills if p.group.startswith("[workspace]")]
    assert len(directives) >= 4  # bloat + 3 bullets

    hook_pills = [p for p in pills if p.group == "LIVE HOOK ATTACHMENTS"]
    assert len(hook_pills) == 1
    assert fake_slack_token() not in hook_pills[0].content
    assert "<REDACTED_" in hook_pills[0].content

    for p in pills:
        assert secret not in p.title
        assert secret not in p.content
        assert secret not in p.suggested_slug


def test_files_turns_and_capsule_strata_with_well_and_scrubbing(tmp_path: Path) -> None:
    rules = tmp_path / "AGENTS.md"
    rules.write_text("# Rules\n- Be thorough.\n", encoding="utf-8")
    secret = fake_github_pat()
    rep = _sample_report(rules, secret)

    # Files stratum
    files_pills = build_stratum_pills(rep, "files")
    hot_files = [p for p in files_pills if p.group == "HOT FILES TOUCHED IN WINDOW"]
    tools = [p for p in files_pills if p.group == "TOOLS INVOKED IN TRAJECTORY"]
    assert len(hot_files) == 2
    assert all(p.kind == "fact" for p in hot_files)
    assert len(tools) == 3
    tool_kinds = {p.source_meta["tool"]: p.kind for p in tools}
    assert tool_kinds["Edit"] == "decision"
    assert tool_kinds["Bash"] == "decision"
    assert tool_kinds["Read"] == "idea"

    # Turns stratum
    turns_pills = build_stratum_pills(rep, "turns")
    assert [p.turn_id for p in turns_pills] == [10, 11]
    assert turns_pills[0].title.startswith("T10 YOU:")
    assert turns_pills[1].title.startswith("T11 ASST:")
    assert secret not in turns_pills[0].content
    assert secret not in turns_pills[0].title
    assert "<REDACTED_" in turns_pills[0].content

    # Capsule stratum with Well fidelity override
    well = SimpleNamespace(
        injected=["auth_passkey_decision", "well_extra_block"],
        fidelity={"auth_passkey_decision": "summary", "well_extra_block": "full"},
    )
    capsule_pills = build_stratum_pills(rep, "capsule", well=well)
    window_blocks = [p for p in capsule_pills if p.group == "WINDOW CAPSULE BLOCKS"]
    sidecar_blocks = [p for p in capsule_pills if p.group == "SIDECAR & SESSION DELTAS"]
    assert len(window_blocks) == 4  # auth_passkey_decision, zero_exposure_secret_policy, xray_pill_layout_spec, well_extra_block
    by_title = {p.title: p for p in window_blocks}
    assert by_title["auth_passkey_decision"].fidelity == "summary"
    assert by_title["zero_exposure_secret_policy"].pinned is True
    assert len(sidecar_blocks) == 3


def test_lake_tracking_roundtrip_ten_word_name_grouping_and_counts(tmp_path: Path) -> None:
    lake = ContextLake(str(tmp_path / "lake.db"))
    try:
        # Pre-populate one matching concept to verify initial Lake matching
        lake.create_concept(
            canonical_name="auth_passkey_decision",
            category="decision",
            value="Use WebAuthn passkeys",
            pinned=True,
        )
        rules = tmp_path / "CLAUDE.md"
        rules.write_text("# Rules\n- Keep tests deterministic.\n", encoding="utf-8")
        rep = _sample_report(rules, fake_anthropic_key())

        all_pills = build_all_xray_pills(rep, lake=lake)
        assert set(all_pills) == {"capsule", "checkpoint", "rules", "files", "turns"}

        counts_before = pill_tracking_counts(all_pills)
        assert counts_before["capsule"][0] >= 1
        assert counts_before["checkpoint"][0] == 0

        # Promote the checkpoint resumption frame with a 10-word custom block name
        frame_pill = next(p for p in all_pills["checkpoint"] if p.title == "Compaction Resumption Frame")
        assert frame_pill.tracked is False

        custom_10w = "Continuing work on task after losing full conversation history summary"
        node = track_pill_as_block(
            lake,
            frame_pill,
            kind_override="belief",
            custom_name=custom_10w,
            pin=True,
            agent_id="claude-code-dev",
        )
        assert node.canonical_name == custom_10w
        assert node.category == "constraint"
        assert node.pinned is True
        assert frame_pill.tracked is True
        assert frame_pill.tracked_node_id == node.node_id
        assert frame_pill.tracked_name == custom_10w
        assert frame_pill.pinned is True

        # Update existing tracked pill without duplicating ConceptNode
        updated = track_pill_as_block(
            lake,
            frame_pill,
            kind_override="idea",
            custom_name=custom_10w,
            pin=False,
        )
        assert updated.node_id == node.node_id
        assert updated.category == "task"
        assert updated.pinned is True  # existing pin preserved when pin=False

        # Re-building from report + lake preserves ○ -> ● tracked state even with custom 10-word name
        reloaded = build_all_xray_pills(rep, lake=lake)
        reloaded_frame = next(p for p in reloaded["checkpoint"] if p.pill_id == frame_pill.pill_id)
        assert reloaded_frame.tracked is True
        assert reloaded_frame.tracked_node_id == node.node_id
        assert reloaded_frame.tracked_name == custom_10w

        counts_after = pill_tracking_counts(reloaded)
        assert counts_after["checkpoint"][0] == 1

        # Filtering & grouping
        tracked_groups = group_pills(reloaded["checkpoint"], filter_mode="tracked")
        ephemeral_groups = group_pills(reloaded["checkpoint"], filter_mode="ephemeral")
        assert all(isinstance(g, PillGroup) for g in tracked_groups)
        assert sum(len(g.pills) for g in tracked_groups) == 1
        assert sum(len(g.pills) for g in ephemeral_groups) == len(reloaded["checkpoint"]) - 1
    finally:
        lake.close()


def test_none_and_unknown_stratum_behave_safely() -> None:
    assert build_stratum_pills(None, "checkpoint") == []
    assert build_stratum_pills({}, "nonexistent") == []
    empty = build_all_xray_pills(None)
    assert empty == {"capsule": [], "checkpoint": [], "rules": [], "files": [], "turns": []}
