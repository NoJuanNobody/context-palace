"""Tests for the `compact_window` / `undo_compaction` dnd ops and the BlocksScreen `z` / `Z` keys."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402

AGENT = "claude-code-dev"


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _inject(tui: Any, *names: str) -> None:
    for n in names:
        tui.execute_key_action("dnd", {"op": "lake_to_window", "node_id_or_name": n, "agent_id": AGENT})


def _injected(tui: Any) -> list:
    return list(tui.lake.get_agent_session(AGENT).metadata.get("injected_concepts") or [])


def _unpinned(tui: Any, k: int) -> list:
    return [n.canonical_name for n in tui.lake.list_concepts() if not n.pinned][:k]


def test_compact_fuses_unpinned_keeps_pinned_and_undo(demo: dict) -> None:
    tui = demo["tui"]
    a, b = _unpinned(tui, 2)
    pinned = next(n.canonical_name for n in tui.lake.list_concepts() if n.pinned)
    _inject(tui, a, b, pinned)
    before_used = tui.lake.get_agent_session(AGENT).used_tokens
    res = tui.execute_key_action("dnd", {"op": "compact_window", "agent_id": AGENT})
    cap = res["capsule"]
    assert cap.startswith(f"capsule_{AGENT.replace('-', '_')}_")
    assert set(res["fused"]) == {a, b} and res["fused_count"] == 2
    assert _injected(tui) == [pinned, cap]
    assert res["tokens_before"] > 0 and res["tokens_after"] > 0
    node = tui.lake.get_concept(cap)
    assert node is not None and a in node.active_value and cap in tui.lake.get_agent_session(AGENT).metadata['injection_auto_pinned']
    assert tui.lake.get_agent_session(AGENT).used_tokens == before_used  # live transcript untouched

    undo = tui.execute_key_action("dnd", {"op": "undo_compaction", "agent_id": AGENT})
    assert undo["capsule"] == cap
    assert _injected(tui) == [pinned, b, a]
    assert tui.lake.get_concept(cap) is None
    assert tui.lake.get_concept(cap, include_tombstoned=True) is not None
    assert "compaction_undo" not in tui.lake.get_agent_session(AGENT).metadata
    with pytest.raises(ValueError):
        tui.execute_key_action("dnd", {"op": "undo_compaction", "agent_id": AGENT})


def test_compact_errors_with_fewer_than_two_fusible(demo: dict) -> None:
    tui = demo["tui"]
    pinned = next(n.canonical_name for n in tui.lake.list_concepts() if n.pinned)
    (a,) = _unpinned(tui, 1)
    _inject(tui, pinned, a)
    before = _injected(tui)
    with pytest.raises(ValueError, match="at least 2"):
        tui.execute_key_action("dnd", {"op": "compact_window", "agent_id": AGENT})
    assert _injected(tui) == before


def test_pilot_z_compacts_target_window_and_capital_z_undoes(demo: dict) -> None:
    tui = demo["tui"]
    a, b, c = _unpinned(tui, 3)
    _inject(tui, a, b, c)
    seen: dict = {}

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="light")
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, BlocksScreen)
            well = next(w for w in screen.wells if w.agent_id == AGENT)
            screen.target_key = well.key
            await pilot.press("z")
            await pilot.pause()
            seen["after"] = _injected(tui)
            seen["undo"] = dict(tui.lake.get_agent_session(AGENT).metadata.get("compaction_undo") or {})
            await pilot.press("Z")
            await pilot.pause()
            seen["restored"] = _injected(tui)

    asyncio.run(go())
    assert len(seen["after"]) == 1 and seen["after"][0].startswith("capsule_")
    assert seen["undo"]["capsule"] == seen["after"][0]
    assert seen["restored"] == [c, b, a]


def test_banner_shows_after_z_and_u_undoes_and_hides(demo: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from context_palace.compaction_banner import CompactionBanner

    monkeypatch.setattr(CompactionBanner, "BANNER_SECONDS", 12)
    tui = demo["tui"]
    a, b, c = _unpinned(tui, 3)
    _inject(tui, a, b, c)
    seen: dict = {}

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            banner = screen.query_one("#blocks-banner", CompactionBanner)
            seen["before"] = banner.display
            screen.target_key = next(w for w in screen.wells if w.agent_id == AGENT).key
            await pilot.press("z")
            await pilot.pause()
            seen["shown"] = banner.display
            seen["text"] = str(banner.render())
            await pilot.press("u")
            await pilot.pause()
            seen["hidden"] = banner.display
            seen["restored"] = _injected(tui)

    asyncio.run(go())
    assert seen["before"] is False and seen["shown"] is True
    assert "Compacted 3 blocks" in seen["text"] and "[u] undo (12s)" in seen["text"]
    assert seen["hidden"] is False and seen["restored"] == [c, b, a]


def test_banner_auto_hides(demo: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from context_palace.compaction_banner import CompactionBanner

    monkeypatch.setattr(CompactionBanner, "BANNER_SECONDS", 0.3)
    tui = demo["tui"]
    _inject(tui, *_unpinned(tui, 3))
    seen: dict = {}

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            banner = screen.query_one("#blocks-banner", CompactionBanner)
            screen.target_key = next(w for w in screen.wells if w.agent_id == AGENT).key
            await pilot.press("z")
            await pilot.pause()
            seen["shown"] = banner.display
            await pilot.pause(0.8)
            seen["hidden"] = banner.display

    asyncio.run(go())
    assert seen["shown"] is True and seen["hidden"] is False


def test_u_without_banner_calls_update_action(demo: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    tui = demo["tui"]
    called: list = []
    monkeypatch.setattr(BlocksScreen, "action_update_selected", lambda self: called.append(1))

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            await pilot.press("u")
            await pilot.pause()

    asyncio.run(go())
    assert called == [1]


def test_pilot_z_falls_back_to_compact_capsule_when_fewer_than_two_fusible(
    demo: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    tui = demo["tui"]
    pinned = next(n.canonical_name for n in tui.lake.list_concepts() if n.pinned)
    _inject(tui, pinned)
    notes: list = []

    async def go() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, theme_mode="dark")
        monkeypatch.setattr(app, "notify", lambda msg, **kw: notes.append((msg, kw)))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, BlocksScreen)
            screen.target_key = next(w for w in screen.wells if w.agent_id == AGENT).key
            await pilot.press("z")
            await pilot.pause()
            # Status message remains visible in the 120-col footer rather than being silently hidden
            from context_palace.tui_app import get_theme

            footer_txt = screen._footer(get_theme(screen.theme_name))
            assert "Queued compact capsule" in tui.status_message
            assert "Queued compact capsule" in footer_txt.plain
            await pilot.press("Z")
            await pilot.pause()

    asyncio.run(go())
    sess = tui.lake.get_agent_session(AGENT)
    assert sess.metadata.get("pending_capsule_inject", {}).get("reason") == "compact_inject"
    assert any("Queued compact capsule" in m for m, _ in notes)
    assert any("Compaction:" in m and kw.get("severity") == "warning" for m, kw in notes)
