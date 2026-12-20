"""Deep-sea animated jellyfish screensaver for the Context Palace TUI.

Provides a calming, layered parallax bioluminescent jellyfish scene rendered in
the terminal with:

- Layered depth: deep-ocean gradient with subtle surface caustic rays, far
  bioluminescent plankton & distant silhouette jellies, midground drifting
  bubbles & secondary jellyfish, and a foreground hero jellyfish.
- Organic motion: gentle bell pulse contraction coupled with vertical thrust
  drift, plus trailing sine-wave tentacle physics with phase lag.
- Color fidelity & graceful degradation: truecolor (24-bit RGB) gradients with
  automatic xterm-256 and monochrome fallbacks.
- Adaptive frame pacing: capped at 30 FPS with a dynamic frame budget that
  backs off automatically if a frame renders slowly so the Textual event loop
  is never blocked.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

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
RGB = Tuple[int, int, int]

MAX_FPS: float = 30.0
MIN_FPS: float = 6.0
DEFAULT_FPS: float = 30.0

_MONO_RAMP = " .·:;=+*#%@"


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
        # Most modern macOS/Linux terminals with 256color also support truecolor
        # when TERM_PROGRAM is set (iTerm2, Warp, Apple_Terminal, vscode, etc.).
        term_program = os.environ.get("TERM_PROGRAM", "").lower()
        if term_program in ("iterm.app", "warpterminal", "vscode", "wezterm", "ghostty", "hyper"):
            return "truecolor"
        return "256"

    # Default to 256-color when TERM is present, otherwise mono.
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
    # Check grayscale ramp (232..255) if channels are very close
    if max(r, g, b) - min(r, g, b) < 12:
        avg = (r + g + b) / 3.0
        if avg < 5:
            return 16
        if avg > 246:
            return 231
        gray_idx = int(round((avg - 8.0) / 10.0))
        gray_idx = max(0, min(23, gray_idx))
        return 232 + gray_idx

    # 6x6x6 color cube (16..231)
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


def _luminance(rgb: RGB) -> float:
    return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0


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

        # Truecolor: quantize to 4-step buckets so cache stays bounded & hot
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
    """Tracks render cost and adapts frame intervals to keep the UI responsive.

    Never exceeds ``target_fps`` (clamped to ``MAX_FPS = 30.0``). If frame render
    times exceed ``budget_ratio`` of the frame interval, the delay backs off
    smoothly down to ``min_fps`` and recovers once frames become cheap again.
    """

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

        # Desired interval so render consumes <= budget_ratio of wall time
        needed_interval = self.ema_render_sec / max(0.05, self.budget_ratio)
        if needed_interval > self._effective_interval:
            # Back off promptly if we're over budget
            self._effective_interval = min(self.max_interval, needed_interval)
        else:
            # Gently recover toward target_fps
            recovered = self._effective_interval * 0.90
            self._effective_interval = max(self.min_interval, recovered)

        # Sleep the remaining portion of the interval (at least 1ms to yield loop)
        return max(0.001, self._effective_interval - dur)


# ---------------------------------------------------------------------------
# Scene entities & layered parallax jellyfish renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanktonParticle:
    """Drifting deep-sea plankton or bubble particle."""

    x_norm: float
    y_norm: float
    depth: float  # 0.0 (far) .. 1.0 (near)
    speed: float
    wobble_freq: float
    wobble_amp: float
    phase: float
    is_bubble: bool


@dataclass(frozen=True)
class JellyfishEntity:
    """Parameters defining a single animated jellyfish in normalized space."""

    base_x: float  # 0..1 horizontal anchor
    base_y: float  # 0..1 vertical anchor
    scale: float  # visual size multiplier (0.45 distant .. 1.0 hero)
    depth: float  # parallax depth 0..1 (higher = closer / brighter)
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
    """Deterministic, pure-Python renderer for the deep-sea jellyfish scene."""

    # Deep ocean vertical palette (top -> mid -> abyss)
    _OCEAN_TOP: RGB = (6, 22, 46)
    _OCEAN_MID: RGB = (4, 14, 30)
    _OCEAN_BOTTOM: RGB = (2, 7, 16)
    _CAUSTIC_COLOR: RGB = (38, 128, 178)
    _BUBBLE_COLOR: RGB = (148, 226, 252)
    _PLANKTON_COLOR: RGB = (92, 198, 226)

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        seed: int = 42,
        show_hint: bool = True,
    ) -> None:
        self.requested_color_mode: ColorMode = color_mode
        self.color_mode: ResolvedColorMode = detect_color_mode(color_mode)
        self.show_hint: bool = show_hint
        self._styles = StyleCache(self.color_mode)
        self._rng = random.Random(seed)
        self.particles: List[PlanktonParticle] = self._build_particles(count=56)
        self.jellies: List[JellyfishEntity] = self._build_jellies()

    def _build_particles(self, count: int) -> List[PlanktonParticle]:
        out: List[PlanktonParticle] = []
        for idx in range(count):
            depth = self._rng.uniform(0.15, 1.0)
            is_bubble = (idx % 3 == 0) and depth > 0.35
            out.append(
                PlanktonParticle(
                    x_norm=self._rng.random(),
                    y_norm=self._rng.random(),
                    depth=depth,
                    speed=0.012 + depth * (0.048 if is_bubble else 0.022),
                    wobble_freq=self._rng.uniform(0.6, 1.8),
                    wobble_amp=self._rng.uniform(0.004, 0.018) * (0.5 + depth),
                    phase=self._rng.uniform(0.0, math.tau),
                    is_bubble=is_bubble,
                )
            )
        return out

    def _build_jellies(self) -> List[JellyfishEntity]:
        # Sorted back-to-front so painter's algorithm layers depth cleanly.
        return [
            # Far background jellyfish (subtle indigo-cyan silhouette)
            JellyfishEntity(
                base_x=0.20,
                base_y=0.34,
                scale=0.45,
                depth=0.30,
                pulse_speed=0.95,
                phase=1.8,
                drift_x_amp=0.045,
                drift_y_amp=0.065,
                tentacle_count=3,
                rim_color=(56, 128, 176),
                bell_color=(36, 86, 138),
                core_color=(96, 118, 198),
                tentacle_color=(42, 98, 146),
            ),
            # Midground secondary jellyfish (soft lavender-aqua)
            JellyfishEntity(
                base_x=0.77,
                base_y=0.48,
                scale=0.68,
                depth=0.62,
                pulse_speed=1.18,
                phase=3.7,
                drift_x_amp=0.055,
                drift_y_amp=0.085,
                tentacle_count=5,
                rim_color=(122, 212, 246),
                bell_color=(84, 148, 224),
                core_color=(194, 126, 242),
                tentacle_color=(98, 166, 226),
            ),
            # Foreground hero jellyfish (bioluminescent cyan-aqua with coral-violet core)
            JellyfishEntity(
                base_x=0.48,
                base_y=0.38,
                scale=1.0,
                depth=1.0,
                pulse_speed=1.35,
                phase=0.0,
                drift_x_amp=0.075,
                drift_y_amp=0.105,
                tentacle_count=7,
                rim_color=(168, 244, 255),
                bell_color=(72, 204, 244),
                core_color=(236, 134, 226),
                tentacle_color=(116, 214, 248),
            ),
        ]

    def _ocean_bg(self, x: int, y: int, width: int, height: int, t: float) -> RGB:
        """Compute deep-ocean background color with gentle swaying caustic rays."""
        ny = y / max(1, height - 1)
        if ny < 0.45:
            base = lerp_rgb(self._OCEAN_TOP, self._OCEAN_MID, ny / 0.45)
        else:
            base = lerp_rgb(self._OCEAN_MID, self._OCEAN_BOTTOM, (ny - 0.45) / 0.55)

        if ny < 0.72:
            nx = x / max(1, width - 1)
            # Soft angled sunbeams swaying slowly near the upper water column
            ray_coord = nx * 6.5 - ny * 1.4
            ray = (
                math.sin(ray_coord + t * 0.22) * 0.5
                + math.sin(ray_coord * 1.7 - t * 0.15 + 1.1) * 0.5
            )
            if ray > 0.25:
                intensity = ((ray - 0.25) / 0.75) * (1.0 - ny / 0.72) * 0.16
                base = blend_rgb(base, self._CAUSTIC_COLOR, intensity)
        return base

    def render_frame(self, width: int, height: int, t: float) -> Text:
        """Render a single frame at ``width`` x ``height`` for timestamp ``t``."""
        w = max(1, int(width))
        h = max(1, int(height))

        # Per-cell buffers: char, fg RGB (or None), bg RGB, bold, dim
        chars: List[List[str]] = [[" "] * w for _ in range(h)]
        fgs: List[List[Optional[RGB]]] = [[None] * w for _ in range(h)]
        bgs: List[List[RGB]] = [
            [self._ocean_bg(x, y, w, h, t) for x in range(w)] for y in range(h)
        ]
        bolds: List[List[bool]] = [[False] * w for _ in range(h)]
        dims: List[List[bool]] = [[False] * w for _ in range(h)]

        # 1. Far particles (depth < 0.5)
        self._draw_particles(chars, fgs, bgs, bolds, dims, w, h, t, min_depth=0.0, max_depth=0.5)

        # 2. Background & midground jellies + interleaved particles
        for jelly in self.jellies:
            if jelly.depth >= 0.9:
                # Draw mid-near particles behind the hero jellyfish
                self._draw_particles(
                    chars, fgs, bgs, bolds, dims, w, h, t, min_depth=0.5, max_depth=0.82
                )
            self._draw_jellyfish(chars, fgs, bgs, bolds, dims, w, h, t, jelly)

        # 3. Foreground bubbles & sparkling plankton
        self._draw_particles(chars, fgs, bgs, bolds, dims, w, h, t, min_depth=0.82, max_depth=1.1)

        # 4. Calming subtle exit whisper at the bottom
        if self.show_hint and h >= 5 and w >= 24:
            self._draw_hint(chars, fgs, bgs, bolds, dims, w, h, t)

        # Assemble Rich Text using run-length encoding per line for low overhead
        text = Text(no_wrap=True)
        is_mono = self.color_mode == "mono"
        for y in range(h):
            row_chars = chars[y]
            row_fgs = fgs[y]
            row_bgs = bgs[y]
            row_bolds = bolds[y]
            row_dims = dims[y]

            run_start = 0
            cur_style = self._styles.get(
                row_fgs[0],
                None if is_mono else row_bgs[0],
                bold=row_bolds[0],
                dim=row_dims[0],
            )
            for x in range(1, w):
                st = self._styles.get(
                    row_fgs[x],
                    None if is_mono else row_bgs[x],
                    bold=row_bolds[x],
                    dim=row_dims[x],
                )
                if st != cur_style:
                    text.append("".join(row_chars[run_start:x]), style=cur_style)
                    run_start = x
                    cur_style = st
            text.append("".join(row_chars[run_start:w]), style=cur_style)
            if y < h - 1:
                text.append("\n")
        return text

    def _draw_particles(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        w: int,
        h: int,
        t: float,
        *,
        min_depth: float,
        max_depth: float,
    ) -> None:
        is_mono = self.color_mode == "mono"
        for p in self.particles:
            if not (min_depth <= p.depth < max_depth):
                continue
            # Rising drift wraps seamlessly from bottom to top
            y_frac = (p.y_norm - t * p.speed) % 1.0
            x_frac = (
                p.x_norm + math.sin(t * p.wobble_freq + p.phase) * p.wobble_amp
            ) % 1.0
            px = int(x_frac * w)
            py = int(y_frac * h)
            if not (0 <= px < w and 0 <= py < h):
                continue

            twinkle = 0.55 + 0.45 * math.sin(t * 1.9 + p.phase)
            if p.is_bubble:
                ch = "○" if (p.depth > 0.78 and not is_mono) else ("∘" if p.depth > 0.55 else "°")
                if is_mono:
                    ch = "o" if p.depth > 0.75 else "°"
                color = blend_rgb(bgs[py][px], self._BUBBLE_COLOR, 0.35 + 0.50 * p.depth * twinkle)
                chars[py][px] = ch
                fgs[py][px] = color
                bolds[py][px] = p.depth > 0.85 and twinkle > 0.85
                dims[py][px] = p.depth < 0.45
            else:
                ch = "✦" if (p.depth > 0.85 and twinkle > 0.92 and not is_mono) else ("·" if p.depth < 0.6 else "•")
                if is_mono:
                    ch = "*" if (p.depth > 0.85 and twinkle > 0.9) else "."
                color = blend_rgb(bgs[py][px], self._PLANKTON_COLOR, 0.25 + 0.55 * p.depth * twinkle)
                chars[py][px] = ch
                fgs[py][px] = color
                bolds[py][px] = False
                dims[py][px] = p.depth < 0.55 or twinkle < 0.5

    def _draw_jellyfish(
        self,
        chars: List[List[str]],
        fgs: List[List[Optional[RGB]]],
        bgs: List[List[RGB]],
        bolds: List[List[bool]],
        dims: List[List[bool]],
        w: int,
        h: int,
        t: float,
        jelly: JellyfishEntity,
    ) -> None:
        is_mono = self.color_mode == "mono"

        # Gentle contraction pulse: 0 = relaxed wide dome, 1 = contracted thrust
        pulse_wave = math.sin(t * jelly.pulse_speed + jelly.phase)
        contraction = 0.5 + 0.5 * pulse_wave

        # Coupled vertical propulsion drift (rises smoothly after contraction)
        thrust_offset = -math.cos(t * jelly.pulse_speed + jelly.phase) * 0.032 * jelly.scale
        drift_y = math.sin(t * 0.24 * jelly.depth + jelly.phase) * jelly.drift_y_amp
        drift_x = math.sin(t * 0.19 * jelly.depth + jelly.phase * 1.3) * jelly.drift_x_amp

        cx = (jelly.base_x + drift_x) * w
        cy = (jelly.base_y + drift_y + thrust_offset) * h

        # Scale bell radii proportionally to terminal size (aspect ~2:1 chars)
        base_r = max(2.2, min(w * 0.14, h * 0.34) * jelly.scale)
        rx = base_r * (1.75 - 0.26 * contraction)
        ry = base_r * (0.72 + 0.14 * contraction)

        # ---- 1. Trailing glowing tentacles (drawn first so bell rim overlaps cleanly)
        tentacle_len = max(3, int(ry * (2.6 + 0.55 * jelly.scale)))
        n_tentacles = max(2, jelly.tentacle_count)
        bell_bottom_y = cy + ry * 0.22

        for idx in range(n_tentacles):
            frac = (idx / max(1, n_tentacles - 1)) * 2.0 - 1.0  # -1 .. +1
            is_oral_arm = abs(frac) < 0.38
            anchor_x = cx + frac * rx * 0.72
            strand_len = int(tentacle_len * (1.18 if is_oral_arm else (0.95 - 0.18 * abs(frac))))
            strand_phase = jelly.phase + idx * 0.85

            for step in range(1, max(2, strand_len + 1)):
                s_norm = step / max(1, strand_len)
                # Trailing sine wave: amplitude grows smoothly down the tentacle
                wave_amp = (0.45 + 2.35 * (s_norm ** 1.25)) * jelly.scale
                wave_x = (
                    math.sin(s_norm * 4.4 - t * (jelly.pulse_speed * 1.35) + strand_phase)
                    * wave_amp
                    + math.sin(s_norm * 2.1 - t * 0.8 + idx) * (0.35 * wave_amp)
                )
                tx = int(round(anchor_x + wave_x))
                ty = int(round(bell_bottom_y + step))
                if not (0 <= tx < w and 0 <= ty < h):
                    continue

                # Smooth bioluminescent fade along tentacle + traveling glow pulse
                travel_glow = 0.5 + 0.5 * math.sin(s_norm * 5.0 - t * 2.4 + strand_phase)
                alpha = max(0.08, (1.0 - s_norm * 0.86) * (0.42 + 0.58 * jelly.depth))
                strand_rgb = lerp_rgb(jelly.tentacle_color, jelly.core_color, 0.28 * travel_glow if is_oral_arm else 0.12)
                fg_rgb = blend_rgb(bgs[ty][tx], strand_rgb, alpha)

                # Pick flowing glyph based on local wave slope
                slope = math.cos(s_norm * 4.4 - t * (jelly.pulse_speed * 1.35) + strand_phase)
                if is_oral_arm:
                    ch = "§" if (not is_mono and s_norm < 0.55) else ("~" if abs(slope) > 0.45 else "│")
                    if is_mono:
                        ch = "S" if s_norm < 0.45 else ("~" if abs(slope) > 0.45 else "|")
                else:
                    if s_norm > 0.75:
                        ch = "·" if not is_mono else "."
                    elif slope > 0.45:
                        ch = "\\"
                    elif slope < -0.45:
                        ch = "/"
                    else:
                        ch = "┆" if not is_mono else ":"

                chars[ty][tx] = ch
                fgs[ty][tx] = fg_rgb
                bolds[ty][tx] = is_oral_arm and s_norm < 0.35 and jelly.depth > 0.8
                dims[ty][tx] = s_norm > 0.65 or jelly.depth < 0.45

        # ---- 2. Translucent glowing bell (upper dome + frilled margin)
        y_min = max(0, int(math.floor(cy - ry - 1)))
        y_max = min(h - 1, int(math.ceil(cy + ry * 0.35)))
        x_min = max(0, int(math.floor(cx - rx - 1)))
        x_max = min(w - 1, int(math.ceil(cx + rx + 1)))

        for y in range(y_min, y_max + 1):
            dy = (y - cy) / max(0.5, ry)
            if dy < -1.02 or dy > 0.32:
                continue
            for x in range(x_min, x_max + 1):
                dx = (x - cx) / max(0.5, rx)
                # Slightly flattened organic dome curve
                r2 = dx * dx + (dy * dy * (0.95 if dy < 0 else 2.2))
                # Subtle scalloped lower bell margin
                margin_wave = 0.06 * math.sin(dx * 10.0 + t * 2.1 + jelly.phase) if dy > -0.1 else 0.0
                if r2 > 1.0 + margin_wave:
                    continue

                dist = math.sqrt(max(0.0, r2))
                # Inner bioluminescent core peaks slightly below dome center
                core_dist = math.hypot(dx * 1.4, (dy + 0.22) * 1.6)
                core_glow = max(0.0, 1.0 - core_dist) * (0.55 + 0.45 * contraction)
                rim_glow = max(0.0, (dist - 0.68) / 0.32)

                # Blend core -> bell body -> luminous outer rim
                body = lerp_rgb(jelly.bell_color, jelly.core_color, core_glow * 0.85)
                body = lerp_rgb(body, jelly.rim_color, rim_glow * 0.85)

                # Subtle translucency over deep-ocean background
                opacity = (0.38 + 0.56 * jelly.depth) * (0.62 + 0.38 * max(core_glow, rim_glow))
                fg_rgb = blend_rgb(bgs[y][x], body, min(1.0, opacity))
                bg_tint = blend_rgb(bgs[y][x], body, min(0.55, opacity * 0.35))

                # Choose soft shading glyph by dome density & position
                if dy > 0.08:
                    # Frilled translucent bell skirt
                    ch = "≈" if not is_mono else "~"
                elif rim_glow > 0.55:
                    ch = "▓" if (jelly.depth > 0.7 and not is_mono) else ("▒" if not is_mono else "#")
                elif core_glow > 0.42:
                    ch = "█" if (jelly.depth > 0.8 and not is_mono) else ("▓" if not is_mono else "@")
                elif dist < 0.72:
                    ch = "▒" if not is_mono else "+"
                else:
                    ch = "░" if not is_mono else ":"

                chars[y][x] = ch
                fgs[y][x] = fg_rgb
                bgs[y][x] = bg_tint
                bolds[y][x] = (core_glow > 0.5 or rim_glow > 0.7) and jelly.depth > 0.75
                dims[y][x] = jelly.depth < 0.42 and rim_glow < 0.4

    def _draw_hint(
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
        hint = " context palace · press any key to return "
        if len(hint) > w - 2:
            hint = " press any key "
        if len(hint) > w:
            return
        start_x = (w - len(hint)) // 2
        y = h - 2
        breath = 0.35 + 0.25 * (0.5 + 0.5 * math.sin(t * 0.9))
        for i, ch in enumerate(hint):
            x = start_x + i
            chars[y][x] = ch
            fgs[y][x] = blend_rgb(bgs[y][x], (156, 218, 236), breath)
            bolds[y][x] = False
            dims[y][x] = True


# ---------------------------------------------------------------------------
# Textual Widget, Screen, and Standalone App
# ---------------------------------------------------------------------------


class JellyfishScreensaverWidget(Widget):
    """Textual widget rendering the animated jellyfish deep-sea screensaver."""

    DEFAULT_CSS = """
    JellyfishScreensaverWidget {
        width: 1fr;
        height: 1fr;
        background: #030a16;
    }
    """

    can_focus = True

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        fps: float = DEFAULT_FPS,
        show_hint: bool = True,
        seed: int = 42,
        name: Optional[str] = None,
        id: Optional[str] = None,
        classes: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes)
        self.scene = JellyfishScene(color_mode=color_mode, seed=seed, show_hint=show_hint)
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
        background: #030a16;
        padding: 0;
        margin: 0;
    }
    """

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        fps: float = DEFAULT_FPS,
        show_hint: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self._color_mode: ColorMode = color_mode
        self._fps: float = fps
        self._show_hint: bool = show_hint
        self._seed: int = seed

    def compose(self) -> ComposeResult:
        yield JellyfishScreensaverWidget(
            color_mode=self._color_mode,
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

    CSS = """
    Screen {
        background: #030a16;
        padding: 0;
        margin: 0;
    }
    """

    def __init__(
        self,
        *,
        color_mode: ColorMode = "auto",
        fps: float = DEFAULT_FPS,
        show_hint: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self._color_mode: ColorMode = color_mode
        self._fps: float = fps
        self._show_hint: bool = show_hint
        self._seed: int = seed

    def compose(self) -> ComposeResult:
        yield JellyfishScreensaverWidget(
            color_mode=self._color_mode,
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
    show_hint: bool = True,
    seed: int = 42,
) -> str:
    """Render a single static frame to an ANSI/plain string for previews or CI."""
    scene = JellyfishScene(color_mode=color_mode, seed=seed, show_hint=show_hint)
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
                show_hint=show_hint,
                seed=seed,
            )
        )
        return 0

    app = JellyfishScreensaverApp(
        color_mode=color_mode,
        fps=fps,
        show_hint=show_hint,
        seed=seed,
    )
    app.run()
    return 0
