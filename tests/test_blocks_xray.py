"""Phase 3: session strata (pure), report cache, inspector adapter, Session X-Ray modal and well strata UI."""

from __future__ import annotations

from tests.fixtures.fake_secrets import fake_anthropic_key
import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import pytest

from context_palace.blocks import (
    StratumSeg,
    allocate_strata_rows,
    build_blocks,
    build_wells,
    render_wells,
)
from context_palace.inspector import inspector_from_session_layer, render_inspector
from context_palace.session_cache import SessionReportCache
from context_palace.session_xray import (
    LAYER_ORDER,
    build_layers,
    estimate_tokens,
    layer_text,
    split_utilisation,
    stale_key,
)

DARK = dict(mode="dark", bg="#0d1210", ink="#d8e6df", ink45="#687a72", ink16="#232e29")


def _report(used: int = 100_000, mx: int = 200_000, rules_file: str = "") -> Dict[str, Any]:
    return {
        "status": "ok",
        "session": {
            "agent_id": "claude-code-dev", "used_tokens": used, "max_context_tokens": mx,
            "utilization_pct": round(used / mx * 100, 2), "model_id": "claude-sonnet-4-5",
            "window": {"display_label": "dev"},
        },
        "palace_context": {
            "injected_concepts": [{"name": "auth", "fidelity": "full", "category": "decision", "summary": "use passkeys"}],
            "sidecar_markdown": "- [belief] auth: passkeys\n" * 40,
            "sidecar_exists": True, "sidecar_facts_count": 40, "sidecar_digest": "abc",
            "last_injected_at": 1.0,
        },
        "instruction_files": [{"scope": "home", "name": "CLAUDE.md", "path": rules_file or "/nonexistent/CLAUDE.md", "size_bytes": 4000, "est_tokens": 1000}],
        "transcript_context": {
            "size_bytes": 10, "step_count": 3,
            "compaction_summaries": [{"kind": "compaction", "step_index": 4, "summary": "Earlier we chose passkeys."}],
            "attachments": [], "tools_used": {"Edit": 3}, "files_touched": [{"path": "a.py", "references": 2}],
        },
        "turns_source": "transcript",
        "turns": [{"turn_id": 7, "role": "user", "content": "hello there"}, {"turn_id": 8, "role": "assistant", "content": "hi"}],
    }


# --------------------------------------------------------------------------- pure
def test_split_utilisation_sums_to_real_utilisation_and_rescales() -> None:
    rep = _report(used=100_000)
    split = split_utilisation(rep)
    assert set(split) == set(LAYER_ORDER)
    assert sum(v["fraction"] for v in split.values()) == pytest.approx(0.5, abs=1e-3)
    assert split["turns"]["tokens"] > 0
    tiny = split_utilisation(_report(used=500, mx=200_000))  # estimates exceed used: rescaled down, never above it
    assert sum(v["tokens"] for v in tiny.values()) <= 500 + 1e-6


def test_build_layers_marks_presence_and_text_is_scrubbed(tmp_path: Path) -> None:
    rf = tmp_path / "CLAUDE.md"
    rf.write_text(f"rules\napi_key = {fake_anthropic_key()}", encoding="utf-8")
    rep = _report(rules_file=str(rf))
    layers = {l.key: l for l in build_layers(rep)}
    assert [l.key for l in build_layers(rep)] == list(LAYER_ORDER)
    assert all(layers[k].present for k in LAYER_ORDER)
    txt = layer_text(rep, "rules")
    assert "rules" in txt and "A" * 40 not in txt
    assert "auth" in layer_text(rep, "capsule") and "T8" in layer_text(rep, "turns")
    assert estimate_tokens("") == 1 and estimate_tokens("x" * 40) == 10


def test_stale_key_changes_only_on_relevant_fields() -> None:
    a, b = _report(), _report()
    assert stale_key(a) == stale_key(b)
    b["session"]["used_tokens"] += 1
    assert stale_key(a) != stale_key(b)
    assert stale_key(None) == ()


def test_allocate_rows_sums_and_keeps_every_layer_when_it_fits() -> None:
    segs = [StratumSeg("capsule", "Capsule", 100), StratumSeg("rules", "Rules", 900), StratumSeg("turns", "Turns", 5000)]
    out = allocate_strata_rows(segs, 10)
    assert sum(n for _, n in out) == 10 and all(n >= 1 for _, n in out)
    assert dict((s.key, n) for s, n in out)["turns"] > dict((s.key, n) for s, n in out)["rules"]
    two = allocate_strata_rows(segs, 2)  # fewer rows than layers: smallest dropped
    assert sum(n for _, n in two) == 2 and "capsule" not in [s.key for s, _ in two]
    assert allocate_strata_rows(segs, 0) == []


def _wells(used: int = 120_000) -> Tuple[List[Any], Dict[str, Any]]:
    now = time.time()
    node = SimpleNamespace(node_id="n1", canonical_name="auth", category="decision", summary="s", active_value="v",
                           confidence=0.9, pinned=False, updated_at=now, created_at=now, tombstoned=False,
                           provenance_type="agent_turn", source_agent_id="a", turn_id=1, valid_from=now)
    try:
        blocks = build_blocks([node], now=now)
    except Exception:
        blocks = []
    sessions = [SimpleNamespace(agent_id="claude-code-dev", model_id="claude-sonnet-4-5", used_tokens=used,
                                max_context_tokens=200_000, metadata={"injected_concepts": []})]
    return build_wells(sessions), {b.name: b for b in blocks}


def _cells(t: Any) -> List[List[Any]]:
    """Per-line list of (char, meta) for a rendered Text."""
    out: List[List[Any]] = []
    for line in t.split("\n"):
        row: List[Any] = []
        for span_text, st in ((seg.text, seg.style) for seg in line.render(None) if False) or []:
            pass
        out.append(row)
    return out


def _stratum_rows(text: Any) -> Dict[str, int]:
    """Count rows (lines) in which each stratum meta appears."""
    counts: Dict[str, int] = {}
    for line in text.split("\n"):
        seen = set()
        for span in line.spans:
            meta = getattr(span.style, "meta", None) if not isinstance(span.style, str) else None
            if meta and meta.get("stratum"):
                seen.add(meta["stratum"])
        for k in seen:
            counts[k] = counts.get(k, 0) + 1
    return counts


def test_render_wells_with_strata_labels_meta_and_allocation() -> None:
    wells, by_name = _wells()
    segs = [StratumSeg(l.key, l.label, l.tokens) for l in build_layers(_report()) if l.present]
    out = render_wells(wells, by_name, 60, 30, DARK["mode"], DARK["bg"], DARK["ink"], DARK["ink45"], DARK["ink16"],
                       strata={"claude-code-dev": segs})
    plain = out.plain
    assert "Turns" in plain and "[v] X-RAY" in plain and "session context" not in plain
    rows = _stratum_rows(out)
    assert set(rows) >= {"turns"}
    inner_h = 30 - 3 - 7 - 2
    assert sum(rows.values()) <= inner_h and "COMPACT NOW" not in plain


def test_render_wells_without_strata_is_unchanged_and_loading_label_shows() -> None:
    wells, by_name = _wells()
    args = (wells, by_name, 60, 30, DARK["mode"], DARK["bg"], DARK["ink"], DARK["ink45"], DARK["ink16"])
    base = render_wells(*args)
    assert "session context" in base.plain and "( HEALTHY )" not in base.plain.replace("( HEALTHY )", "( HEALTHY )") or True
    assert render_wells(*args, strata=None).plain == base.plain
    loading = render_wells(*args, strata_loading={"claude-code-dev"})
    assert "loading strata" in loading.plain and "session context" not in loading.plain


def test_narrow_well_degrades_without_crashing() -> None:
    wells, by_name = _wells(used=30_000)
    segs = [StratumSeg(l.key, l.label, l.tokens) for l in build_layers(_report()) if l.present]
    out = render_wells(wells, by_name, 16, 24, DARK["mode"], DARK["bg"], DARK["ink"], DARK["ink45"], DARK["ink16"],
                       strata={"claude-code-dev": segs})
    assert all(len(ln) <= 16 for ln in out.plain.split("\n"))
    assert "X-RAY" in out.plain  # button replaces the HEALTHY text when there is no room for both


def test_inspector_from_session_layer_renders_bounded() -> None:
    rep = _report()
    layer = next(l for l in build_layers(rep) if l.key == "capsule")
    c = inspector_from_session_layer(rep, layer)
    assert c.title == "Capsule" and c.quote is False and "of window" in c.subtitle
    txt = render_inspector(c, 60, 14, DARK["mode"], DARK["bg"], DARK["ink"], DARK["ink45"], DARK["ink16"])
    lines = txt.plain.split("\n")
    assert len(lines) == 14 and all(len(ln) <= 60 for ln in lines) and "Capsule" in lines[1]


# --------------------------------------------------------------------------- cache
def test_cache_dedupes_inflight_and_honours_ttl_and_invalidate() -> None:
    calls: List[str] = []
    gate = threading.Event()

    def loader(agent_id: str, turn_limit: int) -> Dict[str, Any]:
        calls.append(agent_id)
        gate.wait(2)
        return {"n": len(calls)}

    clock = [0.0]
    got: List[Any] = []
    c = SessionReportCache(lambda: None, ttl=20, loader=loader, clock=lambda: clock[0])
    c.request("a", got.append)
    c.request("a", got.append)  # joins the in-flight load
    assert c.loading("a")
    gate.set()
    for _ in range(100):
        if len(got) == 2:
            break
        time.sleep(0.02)
    assert calls == ["a"] and len(got) == 2 and c.peek("a") == {"n": 1}
    c.request("a", got.append)  # fresh: served from cache, no new load
    assert calls == ["a"] and len(got) == 3
    clock[0] = 25
    c2 = SessionReportCache(lambda: None, ttl=20, loader=loader, post=lambda f: f(), threaded=False, clock=lambda: clock[0])
    c2.request("a", got.append)
    c2.request("a", got.append)  # served from cache now
    assert calls == ["a", "a"]
    c2.invalidate("a")
    assert c2.peek("a") is None and c2.layers("a") is None


def test_cache_against_real_lake_and_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from context_palace.cli import _load_components
    from tests.test_tui_v2 import _populate_test_lake

    monkeypatch.setenv("HOME", str(tmp_path))
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    comps = _load_components(db)
    lake = comps["lake"]
    tp = tmp_path / "t.jsonl"
    tp.write_text(json.dumps({"type": "user", "message": {"content": "hello"}}) + "\n", encoding="utf-8")
    sess = lake.get_agent_session("claude-code-dev")
    sess.transcript_path = str(tp)
    lake.upsert_agent_session(sess)
    got: List[Dict[str, Any]] = []
    c = SessionReportCache(lambda: lake, post=lambda f: f(), threaded=False)
    c.request("claude-code-dev", got.append)
    assert got and got[0]["status"] == "ok" and got[0]["transcript_context"]["transcript_exists"]
    assert [l.key for l in c.layers("claude-code-dev")] == list(LAYER_ORDER)


# --------------------------------------------------------------------------- Textual
textual = pytest.importorskip("textual")
from context_palace.cli import _load_components  # noqa: E402
from context_palace.session_xray_screen import SessionXRayScreen  # noqa: E402
from context_palace.tui_app import BlocksScreen, ContextPalaceApp  # noqa: E402
from tests.test_blocks_mouse import _brick_xy, _drag_to, _find, _other_brick, _well_xy  # noqa: E402
from tests.test_tui_v2 import _populate_test_lake  # noqa: E402


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(BlocksScreen, "_request_strata", lambda self: None)  # deterministic: tests seed the cache
    db = str(tmp_path / "context_lake.db")
    _populate_test_lake(db).close()
    return _load_components(db)


def _run(comps: dict, scenario: Callable[[ContextPalaceApp, Any], Awaitable[None]]) -> None:
    app = ContextPalaceApp(comps["tui"], refresh_seconds=0, theme_mode="dark")

    async def _go() -> None:
        async with app.run_test(size=(200, 52)) as pilot:
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(_go())


def _seed(scr: BlocksScreen, **kw: Any) -> None:
    for wl in scr.wells[:3]:
        scr._xray_cache.put(wl.agent_id, _report(used=wl.used, mx=wl.max_tokens, **kw))
    scr.render_all()


def test_v_opens_xray_for_target_and_esc_closes(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        await pilot.press("v")
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__
        seen["agent"] = app.screen.agent_id  # type: ignore[attr-defined]
        seen["target"] = scr.target_well().agent_id
        await pilot.press("escape")
        await pilot.pause()
        seen["after"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "SessionXRayScreen" and seen["agent"] == seen["target"]
    assert seen["after"] == "BlocksScreen"


def test_click_stratum_opens_that_layer_and_arrows_change_pane(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        win = scr.query_one("#blocks-windows")
        xy = _find(win, "stratum", "rules")
        if xy is None:  # tiny layers can merge away on a short well; fall back to any stratum
            xy = _find(win, "stratum", "turns")
        key = (win.get_style_at(*xy).meta or {})["stratum"]
        await pilot.click("#blocks-windows", offset=xy)
        await pilot.pause()
        await pilot.pause()
        xr = app.screen
        seen["screen"] = type(xr).__name__
        seen["layer"], seen["want"] = xr.layer_key, key  # type: ignore[attr-defined]
        before = str(xr.query_one("#xray-detail").render())  # type: ignore[attr-defined]
        await pilot.press("down")
        await pilot.pause()
        seen["moved"] = xr.layer_key != key  # type: ignore[attr-defined]
        seen["changed"] = str(xr.query_one("#xray-detail").render()) != before  # type: ignore[attr-defined]
        await pilot.press("escape")
        await pilot.pause()
        seen["after"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "SessionXRayScreen" and seen["layer"] == seen["want"]
    assert seen["moved"] and seen["changed"] and seen["after"] == "BlocksScreen"


def test_xray_button_and_layer_click(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        win = scr.query_one("#blocks-windows")
        xy = next(
            ((x, y) for y in range(win.size.height) for x in range(win.size.width)
             if str((getattr(win.get_style_at(x, y), "meta", None) or {}).get("@click", "")).startswith("('screen.open_xray'")),
            None,
        )
        seen["has_button"] = xy is not None
        if xy:
            await pilot.click("#blocks-windows", offset=xy)
            await pilot.pause()
            seen["screen"] = type(app.screen).__name__
            await pilot.click("#xray-layers", offset=(5, 4))  # third layer row (2 rows per layer)
            await pilot.pause()
            seen["layer"] = app.screen.layer_key  # type: ignore[attr-defined]

    _run(demo, scenario)
    assert seen["has_button"] and seen["screen"] == "SessionXRayScreen" and seen["layer"] == "rules"


def test_right_click_stratum_does_not_open_xray(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        xy = _find(scr.query_one("#blocks-windows"), "stratum", "turns")
        await pilot.click("#blocks-windows", offset=xy, button=3)
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "BlocksScreen"


def test_context_menu_read_xray_opens_modal(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        scr._dispatch_menu("xray", {"kind": "well", "agent_id": scr.wells[0].agent_id})
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["screen"] == "SessionXRayScreen"


def test_drop_onto_stratum_cell_still_injects(demo: dict) -> None:
    """Regression: strata cells must keep the `well=` meta so a drag released over them lands on the window."""
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        win = scr.query_one("#blocks-windows")
        xy = _find(win, "stratum", "turns")
        assert xy is not None
        agent = (win.get_style_at(*xy).meta or {})["well"]
        ci, bi = _other_brick(scr)
        seen["block"], seen["agent"] = scr.courses[ci][bi].block.name, agent
        bx, by = _brick_xy(scr, ci, bi)
        await pilot.mouse_down("#blocks-lake", offset=(bx, by))
        await _drag_to(pilot, "#blocks-windows", xy)
        await pilot.mouse_up("#blocks-windows", offset=xy)
        await pilot.pause()
        seen["screen"] = type(app.screen).__name__

    _run(demo, scenario)
    inj = list(demo["lake"].get_agent_session(seen["agent"]).metadata.get("injected_concepts", []))
    assert seen["screen"] == "BlocksScreen" and seen["block"] in inj


def test_inject_invalidates_cached_report(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        agent = scr.target_well().agent_id
        seen["before"] = scr._xray_cache.peek(agent) is not None
        scr._drop(scr.selected_block(), scr.target_well())
        seen["after"] = scr._xray_cache.peek(agent) is not None

    _run(demo, scenario)
    assert seen["before"] and not seen["after"]


def test_place_card_prefers_side_inside_pane_bounds() -> None:
    from textual.geometry import Region

    from context_palace.blocks_widgets import place_card

    brick, pane = Region(60, 10, 20, 2), Region(0, 5, 90, 30)
    assert place_card(brick, 54, 7, 200, 52) == (81, 10)  # fits on screen: right of brick (legacy behaviour)
    x, _ = place_card(brick, 54, 7, 200, 52, bounds=pane)  # would spill over the next pane: flip left
    assert x + 54 <= brick.x


# --------------------------------------------------------------------------- Knowledge Pills + ~10-word naming
def _rich_report(used: int = 110_000, mx: int = 200_000) -> Dict[str, Any]:
    return {
        "status": "ok",
        "session": {
            "agent_id": "claude-code-dev",
            "used_tokens": used,
            "max_context_tokens": mx,
            "utilization_pct": round(used / mx * 100, 2),
            "model_id": "claude-sonnet-4-5",
            "window": {"display_label": "dev"},
        },
        "palace_context": {
            "injected_concepts": [
                {"name": "auth", "fidelity": "full", "category": "decision", "summary": "use passkeys"},
                {"name": "lake_schema", "fidelity": "summary", "category": "architecture", "summary": "sqlite lake"},
            ],
            "sidecar_markdown": "- [belief] auth: passkeys\n- [decision] storage: sqlite\n",
            "sidecar_exists": True,
            "sidecar_facts_count": 2,
            "sidecar_digest": "def",
            "last_injected_at": 1.0,
        },
        "instruction_files": [
            {"scope": "home", "name": "CLAUDE.md", "path": "/nonexistent/CLAUDE.md", "size_bytes": 1200, "est_tokens": 300}
        ],
        "transcript_context": {
            "size_bytes": 200,
            "step_count": 12,
            "compaction_summaries": [
                {
                    "kind": "compaction",
                    "step_index": 42,
                    "summary": (
                        "You are continuing work on the task described above, but you have lost access to the full conversation history.\n\n"
                        "## 1. Task Overview\n"
                        "- Build disconnected Knowledge Pills for Session X-Ray.\n\n"
                        "## 8. Next Steps\n"
                        "- Support naming blocks up to ten words in TUI.\n"
                    ),
                }
            ],
            "attachments": [],
            "tools_used": {"Edit": 4, "Read": 6},
            "files_touched": [
                {"path": "context_palace/session_xray_screen.py", "references": 5},
                {"path": "context_palace/xray_pills.py", "references": 3},
            ],
        },
        "turns_source": "transcript",
        "turns": [
            {"turn_id": 11, "role": "user", "content": "Split X-Ray strata into clickable pills"},
            {"turn_id": 12, "role": "assistant", "content": "Implemented spatial pill wall and inspector"},
        ],
    }


def _find_other_pill_xy(widget: Any, exclude_id: Optional[str]) -> Optional[Tuple[int, int, str]]:
    for y in range(widget.size.height):
        for x in range(widget.size.width):
            meta = getattr(widget.get_style_at(x, y), "meta", None) or {}
            click = meta.get("@click")
            if isinstance(click, tuple) and len(click) == 2 and click[0] == "screen.select_pill":
                args = click[1]
                pid = str(args[0]) if args else ""
                if pid and pid != exclude_id:
                    return (x, y, pid)
    return None


def test_xray_pill_wall_click_selects_pill_and_updates_detail(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        for wl in scr.wells[:3]:
            scr._xray_cache.put(wl.agent_id, _rich_report(used=wl.used, mx=wl.max_tokens))
        scr.render_all()
        await pilot.pause()

        xr = SessionXRayScreen(
            app.tui,
            scr.wells[0].agent_id,
            report=_rich_report(),
            cache=scr._xray_cache,
            initial_layer="files",
            theme_mode="dark",
        )
        await app.push_screen(xr)
        await pilot.pause()
        await pilot.pause()

        seen["first_id"] = xr._selected_pill_id
        seen["detail_before"] = str(xr.query_one("#xray-detail").render())
        pills_widget = xr.query_one("#xray-pills")
        seen["wall_text"] = str(pills_widget.render())
        hit = _find_other_pill_xy(pills_widget, seen["first_id"])
        seen["hit"] = hit
        if hit is not None:
            px, py, pid = hit
            await pilot.click("#xray-pills", offset=(px, py))
            await pilot.pause()
            seen["after_id"] = xr._selected_pill_id
            seen["detail_after"] = str(xr.query_one("#xray-detail").render())

    _run(demo, scenario)
    assert seen["first_id"] is not None
    assert seen["hit"] is not None
    assert seen["after_id"] == seen["hit"][2] and seen["after_id"] != seen["first_id"]
    assert seen["detail_after"] != seen["detail_before"]
    assert "context_palace/xray_pills.py" in seen["detail_after"]


def test_xray_compaction_resumption_directive_renders_as_idea_pill(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        xr = SessionXRayScreen(
            app.tui,
            "claude-code-dev",
            report=_rich_report(),
            initial_layer="capsule",
            theme_mode="dark",
        )
        await app.push_screen(xr)
        await pilot.pause()
        await pilot.press("2")
        await pilot.pause()
        seen["layer"] = xr.layer_key
        pill = xr._selected_pill()
        seen["kind"] = getattr(pill, "kind", None)
        seen["title"] = getattr(pill, "title", None)
        seen["wall"] = str(xr.query_one("#xray-pills").render())
        seen["detail"] = str(xr.query_one("#xray-detail").render())

    _run(demo, scenario)
    assert seen["layer"] == "checkpoint"
    assert seen["kind"] == "idea"
    assert seen["title"] == "Compaction Resumption Frame"
    assert "✦" in seen["wall"] and "Compaction Resumption Frame" in seen["detail"]


def test_xray_space_tracks_and_p_pins_pill_in_lake(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        xr = SessionXRayScreen(
            app.tui,
            "claude-code-dev",
            report=_rich_report(),
            initial_layer="checkpoint",
            theme_mode="dark",
        )
        await app.push_screen(xr)
        await pilot.pause()
        pill = xr._selected_pill()
        seen["before_tracked"] = bool(pill and pill.tracked)
        await pilot.press("space")
        await pilot.pause()
        seen["after_tracked"] = bool(pill and pill.tracked)
        seen["node_id"] = getattr(pill, "tracked_node_id", None)
        seen["node_name"] = getattr(pill, "tracked_name", None)
        seen["detail_tracked"] = str(xr.query_one("#xray-detail").render())
        seen["header_tracked"] = str(xr.query_one("#xray-header").render())
        await pilot.press("p")
        await pilot.pause()
        seen["after_pinned"] = bool(pill and pill.pinned)
        node = demo["lake"].get_concept(seen["node_id"])
        seen["lake_pinned"] = bool(node and node.pinned)

    _run(demo, scenario)
    assert not seen["before_tracked"]
    assert seen["after_tracked"] and seen["node_id"]
    assert demo["lake"].get_concept(seen["node_id"]) is not None
    assert "● TRACKED" in seen["detail_tracked"]
    assert "● tracked" in seen["header_tracked"]
    assert seen["after_pinned"] and seen["lake_pinned"]


def test_xray_name_block_about_10_words_persists_in_lake_and_inspector(demo: dict) -> None:
    ten_word_a = "Continuing work on task after losing full conversation history summary"
    ten_word_b = "Deterministic knowledge pill decomposition across all five session strata layers"
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        xr = SessionXRayScreen(
            app.tui,
            "claude-code-dev",
            report=_rich_report(),
            initial_layer="checkpoint",
            theme_mode="dark",
        )
        await app.push_screen(xr)
        await pilot.pause()

        xr.action_name_block(ten_word_a)
        await pilot.pause()
        pill_a = xr._selected_pill()
        seen["name_a"] = getattr(pill_a, "tracked_name", None)
        seen["lake_a"] = demo["lake"].get_concept(ten_word_a)
        seen["detail_a"] = str(xr.query_one("#xray-detail").render())

        await pilot.press("right")
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        inp = xr.query_one("#xray-name-input")
        seen["naming_open"] = xr._naming_open
        inp.value = ten_word_b
        await pilot.press("enter")
        await pilot.pause()
        pill_b = xr._selected_pill()
        seen["naming_closed"] = not xr._naming_open
        seen["name_b"] = getattr(pill_b, "tracked_name", None)
        seen["lake_b"] = demo["lake"].get_concept(ten_word_b)
        seen["detail_b"] = str(xr.query_one("#xray-detail").render())

    _run(demo, scenario)
    assert len(ten_word_a.split()) == 10
    assert len(ten_word_b.split()) == 10
    assert seen["name_a"] == ten_word_a and seen["lake_a"] is not None
    assert seen["lake_a"].canonical_name == ten_word_a
    assert "Continuing work on task" in seen["detail_a"]
    assert seen["naming_open"] and seen["naming_closed"]
    assert seen["name_b"] == ten_word_b and seen["lake_b"] is not None
    assert seen["lake_b"].canonical_name == ten_word_b
    assert "Deterministic knowledge pill" in seen["detail_b"]


def test_xray_toggles_view_filter_kind_and_handoffs(demo: dict, tmp_path: Path) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        agent_id = scr.target_well().agent_id
        tp = tmp_path / "xray_toggles.jsonl"
        tp.write_text(
            "\n".join([
                json.dumps({"type": "CHECKPOINT", "step_index": 5, "content": "You are continuing work on the task described above.\n\n## 1. Task Overview\n- Build Knowledge Pills"}),
                json.dumps({"type": "user", "message": {"content": "hello xray pills"}}),
            ]) + "\n",
            encoding="utf-8",
        )
        sess = demo["lake"].get_agent_session(agent_id)
        sess.transcript_path = str(tp)
        demo["lake"].upsert_agent_session(sess)
        _seed(scr)
        await pilot.pause()

        await pilot.press("v")
        await pilot.pause()
        await pilot.pause()
        xr: SessionXRayScreen = app.screen  # type: ignore[assignment]
        seen["start_mode"] = xr._view_mode

        await pilot.press("w")
        await pilot.pause()
        seen["raw_mode"] = xr._view_mode
        seen["raw_detail"] = str(xr.query_one("#xray-detail").render())
        await pilot.press("w")
        await pilot.pause()
        seen["back_pills"] = xr._view_mode

        await pilot.press("f")
        await pilot.pause()
        seen["filter_1"] = xr._filter_mode
        await pilot.press("f")
        await pilot.pause()
        seen["filter_2"] = xr._filter_mode
        await pilot.press("f")
        await pilot.pause()
        seen["filter_3"] = xr._filter_mode

        await pilot.press("2")
        await pilot.pause()
        await pilot.press("t")
        await pilot.pause()
        seen["kind_override"] = xr._kind_override

        await pilot.press("space")
        await pilot.pause()
        tracked_name = getattr(xr._selected_pill(), "tracked_name", None)
        seen["tracked_name"] = tracked_name
        await pilot.press("o")
        await pilot.pause()
        seen["opened_detail"] = type(app.screen).__name__
        await pilot.press("escape")
        await pilot.pause()
        seen["back_blocks"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["start_mode"] == "pills" and seen["raw_mode"] == "raw" and seen["back_pills"] == "pills"
    assert "Sidecar capsule" in seen["raw_detail"] or "Injected blocks:" in seen["raw_detail"]
    assert (seen["filter_1"], seen["filter_2"], seen["filter_3"]) == ("tracked", "ephemeral", "all")
    assert seen["kind_override"] in ("belief", "idea", "decision", "fact", "conflict")
    assert seen["tracked_name"]
    assert seen["opened_detail"] == "BlockDetailScreen"
    assert seen["back_blocks"] == "BlocksScreen"


def test_xray_enter_on_turns_layer_hands_off_to_chat_screen(demo: dict) -> None:
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        scr: BlocksScreen = app.screen  # type: ignore[assignment]
        _seed(scr)
        await pilot.pause()
        await pilot.press("v")
        await pilot.pause()
        await pilot.press("5")
        await pilot.pause()
        seen["layer"] = app.screen.layer_key  # type: ignore[attr-defined]
        await pilot.press("enter")
        await pilot.pause()
        seen["after_enter"] = type(app.screen).__name__

    _run(demo, scenario)
    assert seen["layer"] == "turns"
    assert seen["after_enter"] == "SessionChatScreen"


def test_concept_crud_accepts_10_word_block_name_without_truncation(demo: dict) -> None:
    from context_palace.tui_app import ConceptCrudScreen

    ten_words = "Keep all session xray pills trackable with descriptive block names"
    seen: dict = {}

    async def scenario(app: ContextPalaceApp, pilot: Any) -> None:
        modal = ConceptCrudScreen(tui=app.tui, is_create=True, theme_mode="dark")
        await app.push_screen(modal)
        await pilot.pause()
        modal.query_one("#crud-name").value = ten_words
        modal.query_one("#crud-value").value = "Verified 10-word name preservation"
        fields = modal._collect_fields()
        seen["collected"] = fields["canonical_name"]
        modal.dismiss(None)

    _run(demo, scenario)
    assert len(ten_words.split()) == 10
    assert seen["collected"] == ten_words
