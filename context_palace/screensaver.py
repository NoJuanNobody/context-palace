"""Bioluminescent jellyfish screensaver designed for the Context Palace TUI.

Matches Context Palace's dual-mode Obsidian Mint (dark `#0d1210`) & Sage Mint
(light `#e8efe6`) aesthetic, rounded chrome framing, typography, and semantic
category palette (`◆ belief`, `✦ idea`, `▲ decision`, `■ fact`, `✕ conflict`):

- Layered depth: Obsidian/Sage Mint abyssal gradient with subtle caustic light
  beams, distant cerulean silhouette jelly, midground lavender-violet jelly,
  foreground emerald-mint hero jelly, and drifting semantic memory motes.
- Organic motion: gentle bell pulse contraction coupled with vertical thrust
  drift, plus flowing sine-wave tentacle physics clipped cleanly inside the
  framed viewport.
- Color fidelity & graceful degradation: truecolor (24-bit RGB) gradients with
  automatic xterm-256 and monochrome fallbacks.
- Adaptive frame pacing: capped at 30 FPS (18 FPS default for low idle CPU)
  with a dynamic frame budget that backs off automatically on slow renders.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

from rich.console import Console
from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.timer import Timer
from textual.widget import Widget

ColorMode = Literal["auto", "truecolor", "256", "mono"]
ResolvedColorMode = Literal["truecolor", "256", "mono"]
ThemeMode = Literal["dark", "light"]
RGB = Tuple[int, int, int]

MAX_FPS: float = 30.0
MIN_FPS: float = 6.0
DEFAULT_FPS: float = 18.0


# ---------------------------------------------------------------------------
# Color utilities (Truecolor -> 256-color -> Monochrome)
# ---------------------------------------------------------------------------


def detect_color_mode(requested: ColorMode = "auto") -> ResolvedColorMode:
    """Resolve the active color mode from user preference and terminal env."""
    if requested in ("truecolor", "256", "mono"):
        return requested

    if os.environ.get("NO_COLOR"):
        return "mono"

    term = os.environ.get("TERM", "").lower()
    if term in ("dumb", "vt100", "vt220"):
        return "mono"

    colorterm = os.environ.get("COLORTERM", "").lower()
    if "truecolor" in colorterm or "24bit" in colorterm:
        return "truecolor"

    if "256color" in term or "kitty" in term or "wezterm" in term or "ghostty" in term:
        term_program = os.environ.get("TERM_PROGRAM", "").lower()
        if term_program in ("iterm.app", "warpterminal", "vscode", "wezterm", "ghostty", "hyper"):
            return "truecolor"
        return "256"

    return "256" if term else "mono"


def lerp_rgb(c1: RGB, c2: RGB, t: float) -> RGB:
    """Linearly interpolate between two RGB colors with ``t`` clamped to [0, 1]."""
    clamped = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * clamped),
        int(c1[1] + (c2[1] - c1[1]) * clamped),
        int(c1[2] + (c2[2] - c1[2]) * clamped),
    )


def blend_rgb(bg: RGB, fg: RGB, alpha: float) -> RGB:
    """Alpha-composite ``fg`` over ``bg``."""
    return lerp_rgb(bg, fg, alpha)


def rgb_to_xterm256(rgb: RGB) -> int:
    """Quantize a 24-bit RGB tuple to the nearest xterm-256 palette index."""
    r, g, b = rgb
    if max(r, g, b) - min(r, g, b) < 12:
        avg = (r + g + b) / 3.0
        if avg < 5:
            return 16
        if avg > 246:
            return 231
        gray_idx = int(round((avg - 8.0) / 10.0))
        gray_idx = max(0, min(23, gray_idx))
        return 232 + gray_idx

    def _cube_level(v: int) -> int:
        if v < 48:
            return 0
        if v < 115:
            return 1
        return min(5, (v - 35) // 40)

    ri = _cube_level(r)
    gi = _cube_level(g)
    bi = _cube_level(b)
    return 16 + 36 * ri + 6 * gi + bi


def _rgb_to_hex(rgb: RGB) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


class StyleCache:
    """Caches Rich ``Style`` objects by quantized color key for fast rendering."""

    def __init__(self, mode: ResolvedColorMode) -> None:
        self.mode: ResolvedColorMode = mode
        self._cache: Dict[Tuple[object, ...], Style] = {}

    def get(
        self,
        fg: Optional[RGB],
        bg: Optional[RGB],
        *,
        bold: bool = False,
        dim: bool = False,
    ) -> Style:
        if self.mode == "mono":
            key: Tuple[object, ...] = ("mono", bold, dim)
            style = self._cache.get(key)
            if style is None:
                style = Style(bold=bold, dim=dim)
                self._cache[key] = style
            return style

        if self.mode == "256":
            fg_k: Optional[int] = rgb_to_xterm256(fg) if fg is not None else None
            bg_k: Optional[int] = rgb_to_xterm256(bg) if bg is not None else None
            key = ("256", fg_k, bg_k, bold, dim)
            style = self._cache.get(key)
            if style is None:
                style = Style(
                    color=f"color({fg_k})" if fg_k is not None else None,
                    bgcolor=f"color({bg_k})" if bg_k is not None else None,
                    bold=bold,
                    dim=dim,
                )
                self._cache[key] = style
            return style

        fg_q = (fg[0] & 0xFC, fg[1] & 0xFC, fg[2] & 0xFC) if fg is not None else None
        bg_q = (bg[0] & 0xFC, bg[1] & 0xFC, bg[2] & 0xFC) if bg is not None else None
        key = ("tc", fg_q, bg_q, bold, dim)
        style = self._cache.get(key)
        if style is None:
            style = Style(
                color=_rgb_to_hex(fg_q) if fg_q is not None else None,
                bgcolor=_rgb_to_hex(bg_q) if bg_q is not None else None,
                bold=bold,
                dim=dim,
            )
            self._cache[key] = style
        return style


# ---------------------------------------------------------------------------
# Adaptive frame budget (30fps cap, non-blocking event-loop protection)
# ---------------------------------------------------------------------------


@dataclass
class AdaptiveFrameBudget:
    """Tracks render cost and adapts frame intervals to keep the UI responsive."""

    target_fps: float = DEFAULT_FPS
    min_fps: float = MIN_FPS
    budget_ratio: float = 0.45
    ema_alpha: float = 0.25
    ema_render_sec: float = 0.0
    frames_rendered: int = 0
    _effective_interval: float = field(init=False)

    def __post_init__(self) -> None:
        self.target_fps = max(1.0, min(MAX_FPS, float(self.target_fps)))
        self.min_fps = max(1.0, min(self.target_fps, float(self.min_fps)))
        self._effective_interval = 1.0 / self.target_fps

    @property
    def min_interval(self) -> float:
        return 1.0 / self.target_fps

    @property
    def max_interval(self) -> float:
        return 1.0 / self.min_fps

    @property
    def effective_fps(self) -> float:
        return 1.0 / max(1e-6, self._effective_interval)

    def record_frame(self, render_duration_sec: float) -> float:
        """Record a frame's render time and return the delay until next frame."""
        dur = max(0.0, float(render_duration_sec))
        self.frames_rendered += 1
        if self.frames_rendered == 1:
            self.ema_render_sec = dur
        else:
            self.ema_render_sec = (
                self.ema_alpha * dur + (1.0 - self.ema_alpha) * self.ema_render_sec
            )

        needed_interval = self.ema_render_sec / max(0.05, self.budget_ratio)
        if needed_interval > self._effective_interval:
            self._effective_interval = min(self.max_interval, needed_interval)
        else:
            recovered = self._effective_interval * 0.90
            self._effective_interval = max(self.min_interval, recovered)

        return max(0.001, self._effective_interval - dur)


# ---------------------------------------------------------------------------
# Context Palace Obsidian Mint / Sage Mint Theme Palettes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ScreensaverPalette:
    frame_bg: RGB
    ocean_top: RGB
    ocean_mid: RGB
    ocean_bottom: RGB
    caustic: RGB
    ink: RGB
    ink_45: RGB
    ink_16: RGB
    belief: RGB
    idea: RGB
    decision: RGB
    fact: RGB
    conflict: RGB
    bubble: RGB
    label: str


_DARK_PALETTE = _ScreensaverPalette(
    frame_bg=(13, 18, 16),       # #0d1210 Obsidian Mint
    ocean_top=(18, 28, 24),      # #121c18 deep mint surface
    ocean_mid=(13, 18, 16),      # #0d1210 Obsidian Mint
    ocean_bottom=(9, 13, 11),    # #090d0b deep obsidian floor
    caustic=(45, 122, 88),       # #2d7a58 belief mint caustic
    ink=(216, 230, 223),         # #d8e6df DARK_INK
    ink_45=(104, 122, 114),      # #687a72 DARK_INK_45
    ink_16=(35, 46, 41),         # #232e29 DARK_INK_16
    belief=(95, 191, 146),       # #5fbf92
    idea=(165, 150, 236),        # #a596ec
    decision=(224, 170, 74),     # #e0aa4a
    fact=(106, 168, 216),        # #6aa8d8
    conflict=(224, 116, 112),    # #e07470
    bubble=(166, 219, 194),
    label="obsidian mint",
)

_LIGHT_PALETTE = _ScreensaverPalette(
    frame_bg=(232, 239, 230),    # #e8efe6 Sage Mint
    ocean_top=(238, 244, 236),   # #eef4ec sunlit sage
    ocean_mid=(232, 239, 230),   # #e8efe6 Sage Mint
    ocean_bottom=(218, 229, 216),# #dae5d8 deeper sage
    caustic=(184, 214, 196),     # soft celadon ray
    ink=(28, 28, 28),            # #1c1c1c LIGHT_INK
    ink_45=(107, 117, 109),      # #6b756d LIGHT_INK_45
    ink_16=(200, 211, 197),      # #c8d3c5 LIGHT_INK_16
    belief=(47, 122, 87),        # #2f7a57
    idea=(106, 90, 168),         # #6a5aa8
    decision=(168, 116, 26),     # #a8741a
    fact=(46, 102, 144),         # #2e6690
    conflict=(176, 65, 62),      # #b0413e
    bubble=(92, 138, 114),
    label="sage mint",
)


# ---------------------------------------------------------------------------
# Scene entities & layered parallax jellyfish renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanktonParticle:
    """Drifting semantic memory mote or bubble particle."""

    x_norm: float
    y_norm: float
    depth: float  # 0.0 (far) .. 1.0 (near)
    speed: float
    wobble_freq: float
    wobble_amp: float
    phase: float
    is_bubble: bool
    kind_idx: int = 0  # 0=belief, 1=idea, 2=decision, 3=fact


@dataclass(frozen=True)
class JellyfishEntity:
    """Parameters defining a single animated jellyfish in normalized space."""

    base_x: float
    base_y: float
    scale: float
    depth: float
    pulse_speed: float
    phase: float
    drift_x_amp: float
    drift_y_amp: float
    tentacle_count: int
    rim_color: RGB
    bell_color: RGB
    core_color: RGB
    tentacle_color: RGB


class JellyfishScene:
    """Deterministic, pure-Python renderer for the Context Palace jellyfish scene."""

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        theme_mode: ThemeMode = "dark",
        seed: int = 42,
        show_hint: bool = True,
    ) -> None:
        self.requested_color_mode: ColorMode = color_mode
        self.color_mode: ResolvedColorMode = detect_color_mode(color_mode)
        self.theme_mode: ThemeMode = "light" if theme_mode == "light" else "dark"
        self.show_hint: bool = show_hint
        self._pal: _ScreensaverPalette = _LIGHT_PALETTE if self.theme_mode == "light" else _DARK_PALETTE
        self._styles = StyleCache(self.color_mode)
        self._rng = random.Random(seed)
        self.particles: List[PlanktonParticle] = self._build_particles(count=46)
        self.jellies: List[JellyfishEntity] = self._build_jellies()

    def _build_particles(self, count: int) -> List[PlanktonParticle]:
        out: List[PlanktonParticle] = []
        for idx in range(count):
            depth = self._rng.uniform(0.18, 1.0)
            is_bubble = (idx % 3 == 0) and depth > 0.40
            out.append(
                PlanktonParticle(
                    x_norm=self._rng.random(),
                    y_norm=self._rng.random(),
                    depth=depth,
                    speed=0.010 + depth * (0.036 if is_bubble else 0.018),
                    wobble_freq=self._rng.uniform(0.5, 1.5),
                    wobble_amp=self._rng.uniform(0.004, 0.015) * (0.5 + depth),
                    phase=self._rng.uniform(0.0, math.tau),
                    is_bubble=is_bubble,
                    kind_idx=idx % 4,
                )
            )
        return out

    def _build_jellies(self) -> List[JellyfishEntity]:
        """Three well-separated jellies colored with Context Palace semantic accents."""
        p = self._pal
        if self.theme_mode == "light":
            return [
                # Far left — Fact Cerulean silhouette
                JellyfishEntity(
                    base_x=0.17,
                    base_y=0.31,
                    scale=0.40,
                    depth=0.34,
                    pulse_speed=0.88,
                    phase=1.9,
                    drift_x_amp=0.025,
                    drift_y_amp=0.045,
                    tentacle_count=4,
                    rim_color=(46, 102, 144),
                    bell_color=(98, 148, 182),
                    core_color=(36, 82, 120),
                    tentacle_color=(72, 122, 158),
                ),
                # Mid right — Idea Lavender-Violet
                JellyfishEntity(
                    base_x=0.81,
                    base_y=0.40,
                    scale=0.56,
                    depth=0.64,
                    pulse_speed=1.10,
                    phase=3.8,
                    drift_x_amp=0.032,
                    drift_y_amp=0.060,
                    tentacle_count=5,
                    rim_color=(90, 74, 152),
                    bell_color=(138, 124, 192),
                    core_color=(78, 62, 138),
                    tentacle_color=(112, 98, 170),
                ),
                # Hero center — Belief Emerald Mint
                JellyfishEntity(
                    base_x=0.47,
                    base_y=0.34,
                    scale=0.80,
                    depth=1.0,
                    pulse_speed=1.25,
                    phase=0.0,
                    drift_x_amp=0.045,
                    drift_y_amp=0.070,
                    tentacle_count=7,
                    rim_color=(36, 102, 72),
                    bell_color=(76, 154, 118),
                    core_color=(47, 122, 87),
                    tentacle_color=(58, 136, 98),
                ),
            ]
        return [
            # Far left — Fact Cerulean silhouette
            JellyfishEntity(
                base_x=0.17,
                base_y=0.31,
                scale=0.40,
                depth=0.34,
                pulse_speed=0.88,
                phase=1.9,
                drift_x_amp=0.025,
                drift_y_amp=0.045,
                tentacle_count=4,
                rim_color=(112, 174, 218),
                bell_color=(42, 95, 136),
                core_color=(148, 202, 238),
                tentacle_color=(68, 126, 168),
            ),
            # Mid right — Idea Lavender-Violet
            JellyfishEntity(
                base_x=0.81,
                base_y=0.40,
                scale=0.56,
                depth=0.64,
                pulse_speed=1.10,
                phase=3.8,
                drift_x_amp=0.032,
                drift_y_amp=0.060,
                tentacle_count=5,
                rim_color=(196, 186, 246),
                bell_color=(94, 79, 160),
                core_color=(224, 170, 112),  # warm decision-amber bioluminescent core
                tentacle_color=(138, 124, 208),
            ),
            # Hero center — Belief Emerald Mint (signature Context Palace glow)
            JellyfishEntity(
                base_x=0.47,
                base_y=0.34,
                scale=0.80,
                depth=1.0,
                pulse_speed=1.25,
                phase=0.0,
                drift_x_amp=0.045,
                drift_y_amp=0.070,
                tentacle_count=7,
                rim_color=(168, 238, 204),
                bell_color=(45, 122, 88),
                core_color=(132, 224, 182),
                tentacle_color=(82, 178, 134),
            ),
        ]

    def _row_bg_color(self, ny: float) -> RGB:
        p = self._pal
        if ny < 0.45:
            return lerp_rgb(p.ocean_top, p.ocean_mid, ny / 0.45)
        return lerp_rgb(p.ocean_mid, p.ocean_bottom, (ny - 0.45) / 0.55)

    def _fill_ocean_bg(
        self,
        bgs: List[List[RGB]],
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        t: float,
    ) -> None:
        """Fill interior viewport with Obsidian/Sage Mint gradient + subtle swaying caustics."""
        vw = max(1, x1 - x0)
        vh = max(1, y1 - y0)
        caustic = self._pal.caustic
        c_strength = 0.08 if self.theme_mode == "light" else 0.11

        for y in range(y0, y1):
            ny = (y - y0) / max(1, vh - 1)
            row_base = self._row_bg_color(ny)
            row_bgs = bgs[y]
            if ny < 0.68:
                fade = (1.0 - ny / 0.68) * c_strength
                phase_y = -ny * 1.35
                for x in range(x0, x1):
                    nx = (x - x0) / max(1, vw - 1)
                    rc = nx * 5.8 + phase_y
                    ray = math.sin(rc + t * 0.18) * 0.5 + math.sin(rc * 1.6 - t * 0.12 + 0.9) * 0.5
                    if ray > 0.30:
                        row_bgs[x] = blend_rgb(row_base, caustic, ((ray - 0.30) / 0.70) * fade)
                    else:
                        row_bgs[x] = row_base
            else:
                for x in range(x0, x1):
                    row_bgs[x] = row_base

    def render_frame(self, width: int, height: int, t: float) -> Text:
        """Render a single Context Palace-framed jellyfish frame at ``width`` x ``height``."""
        w = max(1, int(width))
        h = max(1, int(height))
        p = self._pal

        chars: List[List[str]] = [[" "] * w for _ in range(h)]
        fgs: List[List[Optional[RGB]]] = [[None] * w for _ in range(h)]
        bgs: List[List[RGB]] = [[p.frame_bg] * w for _ in range(h)]
        bolds: List[List[bool]] = [[False] * w for _ in range(h)]
        dims: List[List[bool]] = [[False] * w for _ in range(h)]

        # Determine whether terminal is large enough for Context Palace rounded chrome
        framed = w >= 30 and h >= 9
        if framed:
            # Outer rounded frame at x=1..w-2, y=0..h-1; header at y=1, rule at y=2,
            # viewport at y=3..h-4, bottom rule at y=h-3, footer at y=h-2.
            vx0, vx1 = 2, w - 2
            vy0, vy1 = 3, h - 3
        else:
            vx0, vx1 = 0, w
            vy0, vy1 = 0, h

        # 1. Background gradient + subtle caustic rays inside viewport
        self._fill_ocean_bg(bgs, vx0, vy0, vx1, vy1, t)

        # 2. Far drifting memory motes
        self._draw_particles(chars, fgs, bgs, bolds, dims, vx0, vy0, vx1, vy1, t, min_depth=0.0, max_depth=0.50)

        # 3. Layered parallax jellyfish (back-to-front)
        for jelly in self.jellies:
            if jelly.depth >= 0.9:
                self._draw_particles(
                    chars, fgs, bgs, bolds, dims, vx0, vy0, vx1, vy1, t, min_depth=0.50, max_depth=0.82
                )
            self._draw_jellyfish(chars, fgs, bgs, bolds, dims, vx0, vy0, vx1, vy1, t, jelly)

        # 4. Foreground luminous motes & bubbles
        self._draw_particles(chars, fgs, bgs, bolds, dims, vx0, vy0, vx1, vy1, t, min_depth=0.82, max_depth=1.10)

        # 5. Context Palace rounded frame, header, and footer (drawn last so nothing overlaps)
        if framed:
            self._draw_chrome(chars, fgs, bgs, bolds, dims, w, h, t)
        elif self.show_hint and h >= 5 and w >= 18:
            self._draw_compact_hint(chars, fgs, bgs, bolds, dims, w, h, t)

        # Assemble Rich Text with per-row run-length encoding
        text = Text(no_wrap=True)
        is_mono = self.color_mode == "mono"
        get_style = self._styles.get
        append = text.append
        for y in range(h):
            row_chars = chars[y]
            row_fgs = fgs[y]
            row_bgs = bgs[y]
            row_bolds = bolds[y]
            row_dims = dims[y]

            run_start = 0
            cur_style = get_style(
                row_fgs[0],
                None if is_mono else row_bgs[0],
                bold=row_bolds[0],
                dim=row_dims[0],
            )
            for x in range(1, w):
                st = get_style(
                    row_fgs[x],
                    None if is_mono else row_bgs[x],
                    bold=row_bolds[x],
                    dim=row_dims[x],
                )
                if st is not cur_style and st != cur_style:
                    append("".join(row_chars[run_start:x]), style=cur_style)
                    run_start = x
                    cur_style = st
            append("".join(row_chars[run_start:w]), style=cur_style)
            if y < h - 1:
                append("\n")
        return text

    def _put_str(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        x: int,
        y: int,
        s: str,
        fg: RGB,
        *,
        bg: Optional[RGB] = None,
        bold: bool = False,
        dim: bool = False,
        max_x: Optional[int] = None,
    ) -> int:
        if not 0 <= y < len(chars):
            return x
        limit = len(chars[y]) if max_x is None else min(max_x, len(chars[y]))
        for i, ch in enumerate(s):
            xx = x + i
            if 0 <= xx < limit:
                chars[y][xx] = ch
                fgs[y][xx] = fg
                if bg is not None:
                    bgs[y][xx] = bg
                bolds[y][xx] = bold
                dims[y][xx] = dim
        return x + len(s)

    def _draw_chrome(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        w: int,
        h: int,
        t: float,
    ) -> None:
        """Draw Context Palace rounded frame, header bar, divider rules, and footer."""
        p = self._pal
        is_mono = self.color_mode == "mono"
        left_x, right_x = 1, w - 2
        inner_w = right_x - left_x - 1
        border_fg = p.ink_45

        # Rounded box corners & borders (matching Context Palace #window border: round)
        tl, tr, bl, br = ("+", "+", "+", "+") if is_mono else ("╭", "╮", "╰", "╯")
        hz, vt = ("-", "|") if is_mono else ("─", "│")

        self._put_str(chars, fgs, bgs, bolds, dims, left_x, 0, tl + hz * inner_w + tr, border_fg, bg=p.frame_bg)
        self._put_str(chars, fgs, bgs, bolds, dims, left_x, h - 1, bl + hz * inner_w + br, border_fg, bg=p.frame_bg)
        for y in range(1, h - 1):
            self._put_str(chars, fgs, bgs, bolds, dims, left_x, y, vt, border_fg, bg=p.frame_bg)
            self._put_str(chars, fgs, bgs, bolds, dims, right_x, y, vt, border_fg, bg=p.frame_bg)

        # Header row (y = 1)
        clock = time.strftime("%H:%M")
        cx = left_x + 2
        cx = self._put_str(chars, fgs, bgs, bolds, dims, cx, 1, f"{clock} ", p.ink_45, bg=p.frame_bg, max_x=right_x - 1)
        cx = self._put_str(chars, fgs, bgs, bolds, dims, cx, 1, "Context Palace", p.ink, bg=p.frame_bg, bold=True, max_x=right_x - 1)
        cx = self._put_str(chars, fgs, bgs, bolds, dims, cx, 1, " / Screensaver", p.ink_45, bg=p.frame_bg, max_x=right_x - 1)

        # Right side of header: semantic glyph legend + IDLE badge
        if not is_mono:
            legend_items = [
                ("◆ ", p.belief, "belief  "),
                ("✦ ", p.idea, "idea  "),
                ("▲ ", p.decision, "decision  "),
                ("■ ", p.fact, "fact  "),
            ]
        else:
            legend_items = [("* ", p.ink, "belief  ")]
        idle_tag = " IDLE "
        legend_len = sum(len(g) + len(lbl) for g, _, lbl in legend_items) + len(idle_tag) + 2
        if cx + legend_len + 2 < right_x - 1:
            rx = right_x - 1 - legend_len
            for glyph, col, lbl in legend_items:
                rx = self._put_str(chars, fgs, bgs, bolds, dims, rx, 1, glyph, col, bg=p.frame_bg, bold=True)
                rx = self._put_str(chars, fgs, bgs, bolds, dims, rx, 1, lbl, p.ink_45, bg=p.frame_bg)
            rx = self._put_str(chars, fgs, bgs, bolds, dims, rx, 1, "· ", p.ink_45, bg=p.frame_bg)
            self._put_str(chars, fgs, bgs, bolds, dims, rx, 1, idle_tag, p.frame_bg, bg=p.ink, bold=True)
        elif cx + len(idle_tag) + 2 < right_x - 1:
            rx = right_x - 1 - len(idle_tag)
            self._put_str(chars, fgs, bgs, bolds, dims, rx, 1, idle_tag, p.frame_bg, bg=p.ink, bold=True)

        # Subtle top & bottom divider hairlines (y = 2 and y = h - 3)
        self._put_str(chars, fgs, bgs, bolds, dims, left_x + 1, 2, hz * inner_w, p.ink_16, bg=p.frame_bg)
        self._put_str(chars, fgs, bgs, bolds, dims, left_x + 1, h - 3, hz * inner_w, p.ink_16, bg=p.frame_bg)

        # Footer row (y = h - 2)
        fy = h - 2
        for x in range(left_x + 1, right_x):
            chars[fy][x] = " "
            bgs[fy][x] = p.frame_bg
        left_foot = f"context-palace · {p.label}"
        self._put_str(chars, fgs, bgs, bolds, dims, left_x + 2, fy, left_foot, p.ink_45, bg=p.frame_bg, max_x=right_x - 1)

        if self.show_hint:
            hint = "press any key to return"
            breath = 0.55 + 0.35 * (0.5 + 0.5 * math.sin(t * 1.1))
            hint_fg = blend_rgb(p.frame_bg, p.ink, breath)
            hx = right_x - 1 - len(hint)
            if hx > left_x + 2 + len(left_foot) + 2:
                self._put_str(chars, fgs, bgs, bolds, dims, hx, fy, hint, hint_fg, bg=p.frame_bg)
            elif right_x - left_x > len(hint) + 4:
                self._put_str(chars, fgs, bgs, bolds, dims, left_x + 2, fy, hint, hint_fg, bg=p.frame_bg, max_x=right_x - 1)

    def _draw_compact_hint(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        w: int,
        h: int,
        t: float,
    ) -> None:
        hint = " press any key "
        if len(hint) > w:
            return
        start_x = (w - len(hint)) // 2
        y = h - 1
        breath = 0.5 + 0.35 * (0.5 + 0.5 * math.sin(t * 1.0))
        fg = blend_rgb(self._pal.frame_bg, self._pal.ink, breath)
        self._put_str(chars, fgs, bgs, bolds, dims, start_x, y, hint, fg, dim=True)

    def _draw_particles(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        t: float,
        *,
        min_depth: float,
        max_depth: float,
    ) -> None:
        vw = x1 - x0
        vh = y1 - y0
        if vw <= 0 or vh <= 0:
            return
        is_mono = self.color_mode == "mono"
        p_pal = self._pal
        mote_colors = (p_pal.belief, p_pal.idea, p_pal.decision, p_pal.fact)
        mote_glyphs = ("◆", "✦", "▲", "■")

        for pt in self.particles:
            if not (min_depth <= pt.depth < max_depth):
                continue
            y_frac = (pt.y_norm - t * pt.speed) % 1.0
            x_frac = (pt.x_norm + math.sin(t * pt.wobble_freq + pt.phase) * pt.wobble_amp) % 1.0
            px = x0 + int(x_frac * vw)
            py = y0 + int(y_frac * vh)
            if not (x0 <= px < x1 and y0 <= py < y1):
                continue

            twinkle = 0.50 + 0.50 * math.sin(t * 1.6 + pt.phase)
            if pt.is_bubble:
                ch = "∘" if (pt.depth > 0.72 and not is_mono) else ("°" if not is_mono else "o")
                color = blend_rgb(bgs[py][px], p_pal.bubble, 0.30 + 0.45 * pt.depth * twinkle)
                chars[py][px] = ch
                fgs[py][px] = color
                bolds[py][px] = False
                dims[py][px] = pt.depth < 0.50
            else:
                if pt.depth > 0.86 and twinkle > 0.88 and not is_mono:
                    ch = mote_glyphs[pt.kind_idx]
                elif pt.depth > 0.60 and not is_mono:
                    ch = "•"
                else:
                    ch = "·" if not is_mono else "."
                accent = mote_colors[pt.kind_idx]
                color = blend_rgb(bgs[py][px], accent, 0.25 + 0.52 * pt.depth * twinkle)
                chars[py][px] = ch
                fgs[py][px] = color
                bolds[py][px] = pt.depth > 0.86 and twinkle > 0.90
                dims[py][px] = pt.depth < 0.55 or twinkle < 0.45

    def _draw_jellyfish(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        t: float,
        jelly: JellyfishEntity,
    ) -> None:
        vw = x1 - x0
        vh = y1 - y0
        if vw < 6 or vh < 4:
            return
        is_mono = self.color_mode == "mono"

        pulse_wave = math.sin(t * jelly.pulse_speed + jelly.phase)
        contraction = 0.5 + 0.5 * pulse_wave

        thrust_offset = -math.cos(t * jelly.pulse_speed + jelly.phase) * 0.028 * jelly.scale
        drift_y = math.sin(t * 0.22 * jelly.depth + jelly.phase) * jelly.drift_y_amp
        drift_x = math.sin(t * 0.17 * jelly.depth + jelly.phase * 1.3) * jelly.drift_x_amp

        cx = x0 + (jelly.base_x + drift_x) * vw
        cy = y0 + (jelly.base_y + drift_y + thrust_offset) * vh

        base_r = max(2.0, min(vw * 0.125, vh * 0.30) * jelly.scale)
        rx = base_r * (1.72 - 0.22 * contraction)
        ry = base_r * (0.74 + 0.12 * contraction)

        # ---- 1. Flowing, delicate tentacles (strictly clipped to [x0..x1, y0..y1])
        tentacle_len = max(3, int(ry * (2.4 + 0.45 * jelly.scale)))
        n_tentacles = max(2, jelly.tentacle_count)
        bell_bottom_y = cy + ry * 0.18

        for idx in range(n_tentacles):
            frac = (idx / max(1, n_tentacles - 1)) * 2.0 - 1.0
            is_oral_arm = abs(frac) < 0.35
            anchor_x = cx + frac * rx * 0.68
            strand_len = int(tentacle_len * (1.14 if is_oral_arm else (0.92 - 0.20 * abs(frac))))
            strand_phase = jelly.phase + idx * 0.92

            prev_tx: Optional[int] = None
            for step in range(1, max(2, strand_len + 1)):
                s_norm = step / max(1, strand_len)
                wave_amp = (0.35 + 2.0 * (s_norm ** 1.25)) * jelly.scale
                wave_x = (
                    math.sin(s_norm * 4.2 - t * (jelly.pulse_speed * 1.25) + strand_phase)
                    * wave_amp
                    + math.sin(s_norm * 1.9 - t * 0.7 + idx) * (0.30 * wave_amp)
                )
                tx = int(round(anchor_x + wave_x))
                ty = int(round(bell_bottom_y + step))
                if not (x0 <= tx < x1 and y0 <= ty < y1):
                    prev_tx = tx
                    continue

                travel_glow = 0.5 + 0.5 * math.sin(s_norm * 4.8 - t * 2.2 + strand_phase)
                alpha = max(0.10, (1.0 - s_norm * 0.84) * (0.45 + 0.55 * jelly.depth))
                strand_rgb = lerp_rgb(
                    jelly.tentacle_color,
                    jelly.core_color,
                    0.35 * travel_glow if is_oral_arm else 0.15 * travel_glow,
                )
                fg_rgb = blend_rgb(bgs[ty][tx], strand_rgb, alpha)

                dx_step = 0 if prev_tx is None else (tx - prev_tx)
                prev_tx = tx

                if is_oral_arm:
                    if s_norm > 0.80:
                        ch = "·" if not is_mono else "."
                    elif dx_step > 0:
                        ch = "╲" if not is_mono else "\\"
                    elif dx_step < 0:
                        ch = "╱" if not is_mono else "/"
                    else:
                        ch = "│" if (s_norm < 0.55 and not is_mono) else ("┆" if not is_mono else "|")
                else:
                    if s_norm > 0.74:
                        ch = "·" if not is_mono else "."
                    elif dx_step > 0:
                        ch = "╲" if not is_mono else "\\"
                    elif dx_step < 0:
                        ch = "╱" if not is_mono else "/"
                    else:
                        ch = "┊" if not is_mono else ":"

                chars[ty][tx] = ch
                fgs[ty][tx] = fg_rgb
                bolds[ty][tx] = is_oral_arm and s_norm < 0.30 and jelly.depth > 0.8 and travel_glow > 0.7
                dims[ty][tx] = s_norm > 0.62 or jelly.depth < 0.45

        # ---- 2. Smooth, translucent bioluminescent bell
        y_min = max(y0, int(math.floor(cy - ry - 1)))
        y_max = min(y1 - 1, int(math.ceil(cy + ry * 0.22)))
        x_min = max(x0, int(math.floor(cx - rx - 1)))
        x_max = min(x1 - 1, int(math.ceil(cx + rx + 1)))

        skirt_y = min(y_max, int(round(cy + ry * 0.16)))

        for y in range(y_min, y_max + 1):
            dy = (y - cy) / max(0.5, ry)
            if dy < -1.02 or dy > 0.22:
                continue
            for x in range(x_min, x_max + 1):
                dx = (x - cx) / max(0.5, rx)
                r2 = dx * dx + (dy * dy * (0.95 if dy < 0 else 2.8))
                margin_wave = 0.05 * math.sin(dx * 9.0 + t * 1.9 + jelly.phase) if dy > -0.05 else 0.0
                if r2 > 1.0 + margin_wave:
                    continue

                dist = math.sqrt(max(0.0, r2))
                core_dist = math.hypot(dx * 1.45, (dy + 0.25) * 1.65)
                core_glow = max(0.0, 1.0 - core_dist) * (0.55 + 0.45 * contraction)
                rim_glow = max(0.0, (dist - 0.72) / 0.28)

                body = lerp_rgb(jelly.bell_color, jelly.core_color, core_glow * 0.80)
                body = lerp_rgb(body, jelly.rim_color, rim_glow * 0.78)

                opacity = (0.34 + 0.54 * jelly.depth) * (0.55 + 0.45 * max(core_glow, rim_glow))
                fg_rgb = blend_rgb(bgs[y][x], body, min(0.95, opacity))
                bg_factor = 0.20 if self.theme_mode == "light" else 0.30
                bg_tint = blend_rgb(bgs[y][x], body, min(0.42, opacity * bg_factor))

                if y >= skirt_y and dy > 0.02:
                    # Single-row delicate scalloped skirt edge
                    if is_mono:
                        ch = "~" if (x + y) % 2 == 0 else "."
                    else:
                        ch = "◡" if abs(dx) < 0.82 else "·"
                elif core_glow > 0.55:
                    ch = "▓" if (jelly.depth > 0.75 and not is_mono) else ("▒" if not is_mono else "@")
                elif core_glow > 0.25 or rim_glow > 0.65:
                    ch = "▒" if not is_mono else "+"
                else:
                    ch = "░" if not is_mono else ":"

                chars[y][x] = ch
                fgs[y][x] = fg_rgb
                bgs[y][x] = bg_tint
                bolds[y][x] = (core_glow > 0.60 or rim_glow > 0.78) and jelly.depth > 0.75
                dims[y][x] = jelly.depth < 0.42 and rim_glow < 0.40


# ---------------------------------------------------------------------------
# Textual Widget, Screen, and Standalone App
# ---------------------------------------------------------------------------


class JellyfishScreensaverWidget(Widget):
    """Textual widget rendering the Context Palace animated jellyfish screensaver."""

    DEFAULT_CSS = """
    JellyfishScreensaverWidget {
        width: 1fr;
        height: 1fr;
        background: #0d1210;
    }
    JellyfishScreensaverWidget.theme-light {
        background: #e8efe6;
    }
    """

    can_focus = True

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        theme_mode: ThemeMode = "dark",
        fps: float = DEFAULT_FPS,
        show_hint: bool = True,
        seed: int = 42,
        name: Optional[str] = None,
        id: Optional[str] = None,
        classes: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes)
        self.theme_mode: ThemeMode = "light" if theme_mode == "light" else "dark"
        self.scene = JellyfishScene(
            color_mode=color_mode,
            theme_mode=self.theme_mode,
            seed=seed,
            show_hint=show_hint,
        )
        self.budget = AdaptiveFrameBudget(target_fps=fps)
        self._start_time: float = time.monotonic()
        self._elapsed: float = 0.0
        self._frame_count: int = 0
        self._tick_timer: Optional[Timer] = None
        self._running: bool = False
        self._last_frame: Optional[Text] = None

    @property
    def frame_count(self) -> int:
        """Total number of rendered animation frames."""
        return self._frame_count

    def on_mount(self) -> None:
        self.set_class(self.theme_mode == "light", "theme-light")
        self._start_time = time.monotonic()
        self._running = True
        self._schedule_next_tick(self.budget.min_interval)

    def on_unmount(self) -> None:
        self._running = False
        if self._tick_timer is not None:
            self._tick_timer.stop()
            self._tick_timer = None

    def on_resize(self, _event: events.Resize) -> None:
        self._last_frame = None
        self.refresh()

    def _schedule_next_tick(self, delay: float) -> None:
        if not self._running:
            return
        if self._tick_timer is not None:
            self._tick_timer.stop()
        self._tick_timer = self.set_timer(delay, self._on_tick)

    def _on_tick(self) -> None:
        if not self._running:
            return
        t0 = time.monotonic()
        self._elapsed = t0 - self._start_time
        w = max(1, self.size.width)
        h = max(1, self.size.height)
        self._last_frame = self.scene.render_frame(w, h, self._elapsed)
        self._frame_count += 1
        render_dur = time.monotonic() - t0
        next_delay = self.budget.record_frame(render_dur)
        self.refresh()
        self._schedule_next_tick(next_delay)

    def render(self) -> Text:
        w = max(1, self.size.width)
        h = max(1, self.size.height)
        if self._last_frame is None:
            t0 = time.monotonic()
            self._elapsed = t0 - self._start_time
            self._last_frame = self.scene.render_frame(w, h, self._elapsed)
            self._frame_count += 1
            self.budget.record_frame(time.monotonic() - t0)
        return self._last_frame


class JellyfishScreensaverScreen(Screen[None]):
    """Full-screen Textual Screen that dismisses cleanly on any keypress."""

    DEFAULT_CSS = """
    JellyfishScreensaverScreen {
        background: #0d1210;
        padding: 0;
        margin: 0;
    }
    JellyfishScreensaverScreen.theme-light {
        background: #e8efe6;
    }
    """

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        theme_mode: ThemeMode = "dark",
        fps: float = DEFAULT_FPS,
        show_hint: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self._color_mode: ColorMode = color_mode
        self._theme_mode: ThemeMode = "light" if theme_mode == "light" else "dark"
        self._fps: float = fps
        self._show_hint: bool = show_hint
        self._seed: int = seed

    def on_mount(self) -> None:
        self.set_class(self._theme_mode == "light", "theme-light")

    def compose(self) -> ComposeResult:
        yield JellyfishScreensaverWidget(
            color_mode=self._color_mode,
            theme_mode=self._theme_mode,
            fps=self._fps,
            show_hint=self._show_hint,
            seed=self._seed,
            id="jellyfish-screensaver",
        )

    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        self.dismiss(None)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        self.dismiss(None)


class JellyfishScreensaverApp(App[None]):
    """Standalone Textual application for launching the jellyfish screensaver."""

    TITLE = "Context Palace — Screensaver"

    CSS = """
    Screen {
        background: #0d1210;
        padding: 0;
        margin: 0;
    }
    Screen.theme-light {
        background: #e8efe6;
    }
    """

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        theme_mode: ThemeMode = "dark",
        fps: float = DEFAULT_FPS,
        show_hint: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self._color_mode: ColorMode = color_mode
        self._theme_mode: ThemeMode = "light" if theme_mode == "light" else "dark"
        self._fps: float = fps
        self._show_hint: bool = show_hint
        self._seed: int = seed

    def on_mount(self) -> None:
        self.screen.set_class(self._theme_mode == "light", "theme-light")

    def compose(self) -> ComposeResult:
        yield JellyfishScreensaverWidget(
            color_mode=self._color_mode,
            theme_mode=self._theme_mode,
            fps=self._fps,
            show_hint=self._show_hint,
            seed=self._seed,
            id="jellyfish-screensaver",
        )

    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        self.exit()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        self.exit()


def render_screensaver_snapshot(
    *,
    width: int = 80,
    height: int = 24,
    t: float = 1.5,
    color_mode: ColorMode = "auto",
    theme_mode: ThemeMode = "dark",
    show_hint: bool = True,
    seed: int = 42,
) -> str:
    """Render a single static frame to an ANSI/plain string for previews or CI."""
    scene = JellyfishScene(
        color_mode=color_mode,
        theme_mode=theme_mode,
        seed=seed,
        show_hint=show_hint,
    )
    frame = scene.render_frame(width, height, t)
    color_system: Optional[Literal["standard", "256", "truecolor", "windows"]]
    if scene.color_mode == "mono":
        color_system = None
    elif scene.color_mode == "256":
        color_system = "256"
    else:
        color_system = "truecolor"
    console = Console(
        width=max(1, width),
        height=max(1, height),
        force_terminal=(color_system is not None),
        color_system=color_system,
        record=True,
        legacy_windows=False,
    )
    with console.capture() as capture:
        console.print(frame, end="")
    return capture.get()


def run_screensaver(
    *,
    color_mode: ColorMode = "auto",
    theme_mode: ThemeMode = "dark",
    fps: float = DEFAULT_FPS,
    snapshot: bool = False,
    width: int = 80,
    height: int = 24,
    show_hint: bool = True,
    seed: int = 42,
) -> int:
    """Entry point used by the CLI to run the jellyfish screensaver."""
    if snapshot:
        print(
            render_screensaver_snapshot(
                width=width,
                height=height,
                t=1.5,
                color_mode=color_mode,
                theme_mode=theme_mode,
                show_hint=show_hint,
                seed=seed,
            )
        )
        return 0

    app = JellyfishScreensaverApp(
        color_mode=color_mode,
        theme_mode=theme_mode,
        fps=fps,
        show_hint=show_hint,
        seed=seed,
    )
    app.run()
    return 0
