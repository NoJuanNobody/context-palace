"""Tests for the deep-sea jellyfish terminal screensaver and TUI/CLI integration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from context_palace.cli import build_parser, main
from context_palace.lake import ContextLake
from context_palace.model_registry import ModelContextRegistry
from context_palace.retrieval import DualDirectionRetriever
from context_palace.screensaver import (
    MAX_FPS,
    AdaptiveFrameBudget,
    JellyfishScene,
    JellyfishScreensaverApp,
    JellyfishScreensaverScreen,
    JellyfishScreensaverWidget,
    detect_color_mode,
    render_screensaver_snapshot,
    rgb_to_xterm256,
)
from context_palace.tui import MemoryPalaceTUI
from context_palace.tui_app import ContextPalaceApp


def _make_tui(tmp_path: Path) -> MemoryPalaceTUI:
    lake = ContextLake(str(tmp_path / "lake.db"))
    lake.create_concept(
        canonical_name="jellyfish_test_fact",
        category="architecture",
        value="Screensaver preserves prior state",
        summary="Test fact",
        source_agent_id="test-agent",
        confidence=0.95,
        pinned=True,
    )
    registry = ModelContextRegistry()
    retriever = DualDirectionRetriever(lake=lake)
    return MemoryPalaceTUI(lake=lake, registry=registry, retriever=retriever)


# ---------------------------------------------------------------------------
# Color mode & AdaptiveFrameBudget unit tests
# ---------------------------------------------------------------------------


def test_detect_color_mode_env_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    assert detect_color_mode("truecolor") == "truecolor"
    assert detect_color_mode("256") == "256"
    assert detect_color_mode("mono") == "mono"

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert detect_color_mode("auto") == "mono"

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert detect_color_mode("auto") == "truecolor"

    monkeypatch.delenv("COLORTERM", raising=False)
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    assert detect_color_mode("auto") == "256"

    monkeypatch.setenv("TERM", "dumb")
    assert detect_color_mode("auto") == "mono"


def test_rgb_to_xterm256_bounds() -> None:
    for rgb in [(0, 0, 0), (255, 255, 255), (128, 128, 128), (72, 204, 244), (236, 134, 226)]:
        idx = rgb_to_xterm256(rgb)
        assert 16 <= idx <= 255


def test_adaptive_frame_budget_caps_and_backs_off() -> None:
    budget = AdaptiveFrameBudget(target_fps=120.0)
    assert budget.target_fps == MAX_FPS
    assert budget.effective_fps <= MAX_FPS

    # Cheap frames stay near 30fps
    delay_fast = budget.record_frame(0.002)
    assert delay_fast > 0.0
    assert budget.effective_fps <= MAX_FPS

    # Slow frames (> budget_ratio of 33ms) force backoff
    for _ in range(8):
        budget.record_frame(0.060)
    assert budget.effective_fps < 20.0

    # Fast frames again recover smoothly
    for _ in range(25):
        budget.record_frame(0.001)
    assert budget.effective_fps > 20.0


# ---------------------------------------------------------------------------
# Pure renderer tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("color_mode", ["truecolor", "256", "mono"])
def test_scene_renders_all_color_modes_and_animates(color_mode: Any) -> None:
    scene = JellyfishScene(color_mode=color_mode, seed=7)
    f0 = scene.render_frame(72, 22, 0.0)
    f1 = scene.render_frame(72, 22, 1.4)
    lines0 = f0.plain.splitlines()
    lines1 = f1.plain.splitlines()
    assert len(lines0) == 22
    assert len(lines1) == 22
    assert all(len(line) == 72 for line in lines0)
    assert f0.plain != f1.plain


@pytest.mark.parametrize("size", [(1, 1), (8, 3), (40, 12), (140, 40)])
def test_scene_handles_terminal_sizes(size: tuple[int, int]) -> None:
    w, h = size
    scene = JellyfishScene(color_mode="truecolor")
    frame = scene.render_frame(w, h, 2.5)
    lines = frame.plain.splitlines()
    assert len(lines) == h
    assert all(len(line) == w for line in lines)


def test_snapshot_mono_has_no_ansi_color_codes() -> None:
    out = render_screensaver_snapshot(width=60, height=16, t=1.0, color_mode="mono")
    assert "\x1b[" not in out
    assert "press any key" in out


# ---------------------------------------------------------------------------
# Textual standalone widget & app tests
# ---------------------------------------------------------------------------


def test_standalone_screensaver_mounts_renders_resizes_and_exits() -> None:
    async def _run() -> None:
        app = JellyfishScreensaverApp(color_mode="truecolor", fps=30.0)
        async with app.run_test(size=(80, 24)) as pilot:
            widget = app.query_one("#jellyfish-screensaver", JellyfishScreensaverWidget)
            await pilot.pause(0.12)
            assert widget.frame_count >= 2

            # Resize should not crash and continues rendering
            await pilot.resize_terminal(100, 30)
            await pilot.pause(0.08)
            assert widget.size.width == 100
            assert widget.size.height == 30

            # Any keypress exits the standalone screensaver app cleanly
            await pilot.press("x")
            await pilot.pause(0.05)
            assert not app.is_running

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# ContextPalaceApp integration tests (keybinding + idle auto-start)
# ---------------------------------------------------------------------------


def test_tui_keybinding_opens_screensaver_and_returns_to_prior_state(tmp_path: Path) -> None:
    tui = _make_tui(tmp_path)

    async def _run() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, idle_screensaver_seconds=0.0)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            initial_screen = app.screen
            assert not isinstance(initial_screen, JellyfishScreensaverScreen)
            assert app.idle_screensaver_seconds == 0.0

            # Launch via keybinding 'S'
            await pilot.press("S")
            await pilot.pause(0.10)
            assert isinstance(app.screen, JellyfishScreensaverScreen)
            widget = app.screen.query_one("#jellyfish-screensaver", JellyfishScreensaverWidget)
            assert widget.frame_count >= 1

            # Any keypress dismisses back to the exact prior screen
            await pilot.press("space")
            await pilot.pause(0.05)
            assert app.screen is initial_screen
            assert app._screensaver_active is False

            # Also verify ctrl+j binding
            await pilot.press("ctrl+j")
            await pilot.pause(0.08)
            assert isinstance(app.screen, JellyfishScreensaverScreen)
            await pilot.press("q")
            await pilot.pause(0.05)
            assert app.screen is initial_screen
            assert app.is_running  # 'q' dismissed screensaver, did NOT quit main app

    asyncio.run(_run())


def test_tui_idle_timeout_default_off_and_autostart_when_enabled(tmp_path: Path) -> None:
    tui = _make_tui(tmp_path)

    async def _run_default_off() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0)
        assert app.idle_screensaver_seconds == 0.0
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.18)
            assert not isinstance(app.screen, JellyfishScreensaverScreen)

    async def _run_enabled() -> None:
        app = ContextPalaceApp(tui, refresh_seconds=0, idle_screensaver_seconds=0.12)
        async with app.run_test(size=(100, 30)) as pilot:
            prior = app.screen
            await pilot.pause(0.28)
            assert isinstance(app.screen, JellyfishScreensaverScreen)
            await pilot.press("a")
            await pilot.pause(0.05)
            assert app.screen is prior
            assert app._screensaver_active is False

    asyncio.run(_run_default_off())
    asyncio.run(_run_enabled())


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


def test_cli_screensaver_help_and_snapshot(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["screensaver", "--snapshot", "--width", "50", "--height", "12", "--color-mode", "256"])
    assert args.subcommand == "screensaver"
    assert args.snapshot is True
    assert args.color_mode == "256"

    tui_args = parser.parse_args(["tui", "--idle-screensaver", "180"])
    assert tui_args.idle_screensaver == 180.0

    rc = main(["screensaver", "--snapshot", "--width", "50", "--height", "12", "--color-mode", "mono"])
    assert rc == 0
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 12
