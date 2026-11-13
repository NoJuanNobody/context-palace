"""Tests for summary-fidelity drops in `[b] Blocks` (`s` while carrying) and the dnd `fidelity` flag."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from context_palace.blocks import Block, Well, build_blocks, build_wells, drop_preview, render_wells
from context_palace.cli import _load_components
from context_palace.tui_app import BlocksScreen
from tests.test_blocks_view import LIGHT, _node, _run
from tests.test_tui_v2 import _populate_test_lake


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _dnd(comps: dict, name: str, agent: str, **kw: Any) -> dict:
    return comps["tui"].execute_key_action(
        "dnd", {"op": "lake_to_window", "node_id_or_name": name, "agent_id": agent, **kw}
    )


def test_summary_tokens_smaller_than_full_for_long_value() -> None:
    (b,) = build_blocks([_node("long_one", value="word " * 400)], now=1.0)
    assert 0 < b.summary_tokens < b.tokens


def test_drop_preview_uses_summary_delta() -> None:
    b = Block(node_id="n", name="x", kind="belief", category="architecture", tokens=5000,
              confidence=0.9, pinned=False, updated_at=0.0, hot=True, summary_tokens=40)
    w = Well(key="1", agent_id="a", model_id="m", used=10_000, max_tokens=100_000)
    full, _ = drop_preview(b, w)
    summ, fits = drop_preview(b, w, "summary")
    assert "+5.0K tok" in full and "15.00%" in full
    assert "summary +40 tok" in summ and "10.04%" in summ and fits


def test_well_marks_summary_injected_blocks() -> None:
    (b,) = build_blocks([_node("sumblock")], now=1.0)
    w = Well(key="1", agent_id="a", model_id="m", used=50_000, max_tokens=100_000,
             injected=["sumblock"], fidelity={"sumblock": "summary"})
    assert "≈ sumblock" in render_wells([w], {"sumblock": b}, 40, 20, **LIGHT).plain


def test_build_wells_reads_fidelity_metadata() -> None:
    s = type("S", (), {"agent_id": "a", "model_id": "m", "used_tokens": 1, "max_context_tokens": 10,
                       "metadata": {"injected_concepts": ["c"], "injected_fidelity": {"c": "summary"}}})()
    assert build_wells([s])[0].fidelity == {"c": "summary"}


def test_backend_summary_flag_records_fidelity_and_shrinks_capsule(demo: dict) -> None:
    lake = demo["lake"]
    agent = "claude-code-dev"
    lake.create_concept(canonical_name="verbose_thing", category="architecture", value="lorem ipsum " * 300,
                        summary="s", confidence=0.9, pinned=False, source_agent_id="t", provenance_type="user_explicit")
    full = _dnd(demo, "verbose_thing", agent)
    assert full["fidelity"] == "full"
    assert "verbose_thing" not in lake.get_agent_session(agent).metadata["injected_fidelity"]
    sidecar = Path.home() / ".context_palace" / "capsules" / f"{agent}.md"
    full_text = sidecar.read_text()
    assert "lorem ipsum " * 40 in full_text

    res = _dnd(demo, "verbose_thing", agent, fidelity="summary")
    assert res["fidelity"] == "summary"
    meta = lake.get_agent_session(agent).metadata
    assert meta["injected_fidelity"]["verbose_thing"] == "summary"
    assert "verbose_thing" in meta["injected_concepts"]
    sum_text = sidecar.read_text()
    assert "(summary)" in sum_text
    assert "lorem ipsum " * 40 not in sum_text  # only a short preview survives
    assert len(sum_text) < len(full_text)

    # dropping full again upgrades it
    _dnd(demo, "verbose_thing", agent)
    assert "verbose_thing" not in lake.get_agent_session(agent).metadata["injected_fidelity"]
    assert "lorem ipsum " * 40 in sidecar.read_text()


def test_pilot_s_drops_summary_only_while_carrying(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: Any, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        seen["name"] = scr.selected_block().name
        await pilot.press("s")  # not carrying: nothing happens
        seen["noop_grab"] = scr.grabbed
        await pilot.press("space")
        target = scr.wells[-1]
        seen["agent"] = target.agent_id
        await pilot.press(target.key)
        await pilot.press("s")
        await pilot.pause()
        seen["after"] = scr.grabbed

    _run(demo, scenario)
    assert seen["noop_grab"] is None
    assert seen["after"] is None
    meta = demo["lake"].get_agent_session(seen["agent"]).metadata
    assert meta["injected_fidelity"][seen["name"]] == "summary"
    assert seen["name"] in meta["injected_concepts"]
