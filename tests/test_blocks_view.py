"""
Tests for the `[b] Blocks` view: the pure block model / layout / renderer (`context_palace.blocks`)
and the Textual `BlocksScreen` + `BlockDetailScreen`, driven with Pilot against a synthetic lake.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

import pytest

from context_palace.blocks import (
    COMPACT_AT,
    GLYPH,
    MAX_W,
    MIN_W,
    Block,
    brick_width,
    build_blocks,
    build_wells,
    drop_preview,
    fmt_age,
    fmt_tokens,
    kind_for,
    layout_wall,
    neighbor,
    render_lake,
    render_wells,
)

textual = pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from context_palace.tui_app import BlockDetailScreen, BlocksScreen, ContextPalaceApp  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402

LIGHT = dict(mode="light", bg="#e8efe6", ink="#1c1c1c", ink45="#8c908b", ink16="#c7cdc6")


def _node(name: str, category: str = "architecture", value: str = "v", updated: float = 0.0,
          pinned: bool = False, confidence: float = 0.9, node_id: str = "") -> Any:
    return SimpleNamespace(
        node_id=node_id or f"node-{name}", canonical_name=name, category=category, active_value=value,
        summary="", confidence=confidence, pinned=pinned, updated_at=updated, created_at=updated,
    )


def _block(name: str, tokens: int = 100, kind: str = "belief", updated: float = 0.0) -> Block:
    return Block(node_id=f"node-{name}", name=name, kind=kind, category="architecture", tokens=tokens,
                 confidence=0.9, pinned=False, updated_at=updated, hot=True)


# --------------------------------------------------------------------------- model
def test_categories_map_to_five_kinds_and_conflict_overrides() -> None:
    assert kind_for("architecture") == "belief"
    assert kind_for("decision") == "decision"
    assert kind_for("task") == "idea"
    assert kind_for("test") == "fact"
    assert kind_for("something-new") == "belief"
    assert kind_for("decision", conflicted=True) == "conflict"
    assert set(GLYPH) == {"belief", "idea", "decision", "fact", "conflict"}


def test_build_blocks_orders_newest_first_and_marks_hot_and_cold() -> None:
    now = 1_000_000.0
    nodes = [
        _node("old", updated=now - 10 * 86400),
        _node("fresh", updated=now - 60),
        _node("old_pinned", updated=now - 10 * 86400, pinned=True),
        _node("contested", updated=now - 10 * 86400, node_id="n-c"),
    ]
    blocks = build_blocks(nodes, conflicted_node_ids={"n-c"}, now=now)
    assert blocks[0].name == "fresh"
    by = {b.name: b for b in blocks}
    assert by["fresh"].hot and by["old_pinned"].hot and by["contested"].hot
    assert not by["old"].hot
    assert by["contested"].kind == "conflict"
    assert build_blocks(nodes, now=now, kind_filter="conflict") == []


def test_token_estimate_drives_width_within_clamps() -> None:
    assert brick_width(1) == MIN_W
    assert brick_width(10**9) == MAX_W
    widths = [brick_width(t) for t in (32, 128, 512, 2048)]
    assert widths == sorted(widths) and len(set(widths)) == 4
    long_name = _block("a_really_long_concept_name", tokens=10)
    assert long_name.width >= len("a_really_long_concept_name") + 4
    small = build_blocks([_node("x", value="y" * 4000)], now=0)[0]
    assert small.tokens >= 1000


def test_layout_wall_fills_each_course_without_overlap() -> None:
    blocks = [_block(f"b{i}", tokens=40 * (i + 1)) for i in range(20)]
    courses = layout_wall(blocks, 90)
    assert sum(len(c) for c in courses) == 20
    for c in courses:
        xs = [(p.x, p.x + p.w) for p in c]
        assert all(a[1] < b[0] for a, b in zip(xs, xs[1:])), "bricks overlap or touch"
        assert xs[-1][1] == 90, "last brick stretches to close the course"


def test_arrow_navigation_moves_to_nearest_brick() -> None:
    courses = layout_wall([_block(f"b{i}") for i in range(8)], 60)
    assert neighbor(courses, (0, 0), "left") == (0, 0)
    assert neighbor(courses, (0, 0), "right") == (0, 1)
    down = neighbor(courses, (0, 0), "down")
    assert down[0] == 1
    assert neighbor(courses, down, "up")[0] == 0
    last = (len(courses) - 1, 0)
    assert neighbor(courses, last, "down") == last


def test_wells_sorted_by_pressure_with_injected_blocks() -> None:
    sessions = [
        SimpleNamespace(agent_id="calm", model_id="m", used_tokens=10, max_context_tokens=100, metadata={}),
        SimpleNamespace(agent_id="hot", model_id="m", used_tokens=90, max_context_tokens=100,
                        metadata={"injected_concepts": ["auth"]}),
    ]
    wells = build_wells(sessions)
    assert [w.agent_id for w in wells] == ["hot", "calm"]
    assert [w.key for w in wells] == ["1", "2"]
    assert wells[0].hot and not wells[1].hot and wells[0].injected == ["auth"]


def test_drop_preview_flags_the_compaction_line() -> None:
    wells = build_wells([SimpleNamespace(agent_id="w", model_id="m", used_tokens=70, max_context_tokens=100, metadata={})])
    ok, fits = drop_preview(_block("small", tokens=5), wells[0])
    assert fits and "fits under 80%" in ok
    bad, fits = drop_preview(_block("big", tokens=20), wells[0])
    assert not fits and "over the 80% compaction line" in bad
    assert COMPACT_AT == 0.80


def test_formatters() -> None:
    assert fmt_tokens(950) == "950" and fmt_tokens(4100) == "4.1K"
    assert fmt_age(10) == "now" and fmt_age(3 * 3600) == "3h" and fmt_age(2 * 86400) == "2d"


def test_render_lake_and_wells_produce_terminal_text() -> None:
    now = time.time()
    blocks = build_blocks([_node("federated_memory_topology", updated=now), _node("auth", "decision", updated=now)], now=now)
    courses = layout_wall(blocks, 60)
    lake = render_lake(courses, 72, 10, LIGHT["mode"], LIGHT["bg"], LIGHT["ink"], LIGHT["ink45"], LIGHT["ink16"],
                       selected=(0, 0), now=now)
    plain = lake.plain
    assert "federated_memory_topology" in plain and "auth" in plain
    assert len(plain.splitlines()) == 10, "a short wall sits on the floor of the pane"
    lifted = render_lake(courses, 72, 10, LIGHT["mode"], LIGHT["bg"], LIGHT["ink"], LIGHT["ink45"], LIGHT["ink16"],
                         lifted_node_id=blocks[0].node_id, now=now)
    assert "lifted" in lifted.plain

    sessions = [SimpleNamespace(agent_id="claude-code-dev", model_id="claude-sonnet-4-5", used_tokens=168_400,
                                max_context_tokens=200_000, metadata={"injected_concepts": ["auth"]})]
    wells = build_wells(sessions)
    out = render_wells(wells, {b.name: b for b in blocks}, 60, 30, LIGHT["mode"], LIGHT["bg"], LIGHT["ink"],
                       LIGHT["ink45"], LIGHT["ink16"], target_key="1", ghost=blocks[0])
    text = out.plain
    assert "[1]" in text and "claude-code-dev" in text and "COMPACT NOW" in text
    assert "80%" in text and "auth" in text and "lands here" in text


# --------------------------------------------------------------------------- Textual
@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))  # dnd writes capsule sidecars under ~/.context_palace
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _run(comps: dict, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]]) -> ContextPalaceApp:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode="light")

    async def _go() -> None:
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())
    return app


def test_b_opens_blocks_and_b_returns_to_palace(demo: dict) -> None:
    seen = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__
        scr = app.screen
        seen["n_blocks"] = len(scr.blocks)
        seen["n_wells"] = len(scr.wells)
        await pilot.press("b")
        await pilot.pause()
        seen["back"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "BlocksScreen"
    assert seen["n_blocks"] == len(demo["lake"].list_concepts())
    assert seen["n_wells"] >= 1
    assert seen["back"] == "Screen"


def test_grab_target_and_drop_injects_into_the_window(demo: dict) -> None:
    seen = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        block = scr.selected_block()
        seen["block"] = block.name
        await pilot.press("space")
        seen["grabbed"] = scr.grabbed is not None
        target = scr.wells[-1]
        await pilot.press(target.key)
        seen["target"] = target.agent_id
        await pilot.press("enter")
        await pilot.pause()
        seen["after_grab"] = scr.grabbed

    _run(demo, scenario)
    assert seen["grabbed"]
    assert seen["after_grab"] is None
    sess = demo["lake"].get_agent_session(seen["target"])
    assert seen["block"] in sess.metadata.get("injected_concepts", [])


def test_escape_cancels_a_grab_without_injecting(demo: dict) -> None:
    seen = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        seen["before"] = {w.agent_id: list(w.injected) for w in scr.wells}
        await pilot.press("space", "escape")
        seen["grabbed"] = scr.grabbed
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["grabbed"] is None and seen["screen"] == "BlocksScreen"
    for agent, injected in seen["before"].items():
        assert demo["lake"].get_agent_session(agent).metadata.get("injected_concepts", []) == injected


def test_enter_opens_block_detail_with_trajectories(demo: dict) -> None:
    seen = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__
        from rich.console import Console

        console = Console(width=180, record=True, color_system=None)
        console.print(app.screen.last_renderable)
        seen["text"] = console.export_text()
        await pilot.press("escape")
        await pilot.pause()
        seen["back"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "BlockDetailScreen"
    assert "TRAJECTORIES" in seen["text"] and "RELATIONS" in seen["text"]
    assert seen["back"] == "BlocksScreen"


def test_pin_and_filter_keys(demo: dict) -> None:
    seen = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        await pilot.press("b")
        await pilot.pause()
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        b = scr.selected_block()
        seen["name"], seen["was_pinned"] = b.name, b.pinned
        await pilot.press("p")
        await pilot.press("f")
        seen["filter"] = scr.kind_filter
        seen["kinds"] = {x.kind for x in scr.blocks}

    _run(demo, scenario)
    assert demo["lake"].get_concept(seen["name"]).pinned is (not seen["was_pinned"])
    assert seen["filter"] == "belief" and seen["kinds"] <= {"belief"}


def test_status_bar_advertises_blocks_hotkey(demo: dict) -> None:
    out = demo["tui"].render_dashboard(width=200)
    assert "[b] Blocks" in out


def test_injected_blocks_load_from_the_bottom_of_the_window() -> None:
    now = time.time()
    blocks = build_blocks([_node("first_in", updated=now), _node("second_in", updated=now)], now=now)
    by = {b.name: b for b in blocks}
    # injected_concepts is newest-first: second_in was dropped after first_in
    sess = SimpleNamespace(agent_id="w", model_id="m", used_tokens=90_000, max_context_tokens=100_000,
                           metadata={"injected_concepts": ["second_in", "first_in"]})
    lines = render_wells(build_wells([sess]), by, 40, 30, LIGHT["mode"], LIGHT["bg"], LIGHT["ink"],
                         LIGHT["ink45"], LIGHT["ink16"], target_key="1", ghost=blocks[0]).plain.splitlines()
    row = {name: next(i for i, ln in enumerate(lines) if name in ln) for name in ("first_in", "second_in", "lands here")}
    floor = max(i for i, ln in enumerate(lines) if "╝" in ln or "┛" in ln or "╯" in ln) - 1
    assert row["first_in"] == floor, "first injected block sits on the floor"
    assert row["second_in"] == floor - 1, "later blocks stack on top of it"
    assert row["lands here"] == floor - 2, "the next drop lands right above the stack"
    assert "session context" in "\n".join(lines[:floor - 2]), "session context fills above the injected stack"
