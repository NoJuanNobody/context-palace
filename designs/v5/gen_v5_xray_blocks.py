"""Generate Context Palace v5 — Blockified Session X-Ray (Knowledge Pills) in FigCraft.

Produces:
1. `designs/v5/context_palace_v5_xray_blocks.figcraft` (2-page GUI + TUI master spec)
2. `designs/v5/context_palace_v5_xray_tui.figcraft` (standalone 200×54 Terminal TUI edition)

TUI Screens (`200×54` Menlo, Obsidian Mint Dark & Sage Mint Light matching `SessionXRayScreen`):
- `T1`: Checkpoint Spatial Pill Wall + Click-to-Read Pill Inspector (dark)
- `T2`: Rules & Hooks Stratum Pillified (light)
- `T3`: Files/Tools & Turn Preview Pillified (dark)
- `T4`: Track-as-Block Promotion Lifecycle `○ -> ●` (light)
- `T5`: Palace Capsule Fidelity Pill Wall (dark)
- `T6`: Live Chat Turns Chronological Topic Pill Wall (light)

Run:
    python3 designs/v5/gen_v5_xray_blocks.py
"""
from __future__ import annotations

import json
import math
import os
import zipfile
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "context_palace_v5_xray_blocks.figcraft")
OUT_TUI = os.path.join(HERE, "context_palace_v5_xray_tui.figcraft")

CW, CH = 8.0, 17.0
FS = CW / 0.6021
COLS, ROWS = 200, 54

# ------------------------------------------------------------------ palettes (matching blocks.py / tui_view.py)
THEMES: Dict[str, Dict[str, Any]] = {
    "light": {
        "bg": "#e8efe6",
        "ink": "#1c1c1c",
        "ink45": "#646964",
        "ink16": "#c7cdc6",
        "panel": "#dde5db",
        "chrome": "#2b2b2b",
        "chrome_txt": "#d6d6d6",
        "cat": {
            "belief":   ("#2f7a57", "#f1f6ef", "#c6dccd", "#2b4a3a", "#2f7a57"),
            "idea":     ("#6a5aa8", "#f3f1fa", "#d5d0ea", "#40366a", "#6a5aa8"),
            "decision": ("#a8741a", "#fbf6ec", "#e6d6b4", "#5a4210", "#a8741a"),
            "fact":     ("#2e6690", "#eef4f9", "#c6d6e3", "#22445e", "#2e6690"),
            "conflict": ("#b0413e", "#fbefee", "#e8c9c7", "#6e2624", "#b0413e"),
        },
        "warn": "#b0413e",
        "ok": "#2f7a57",
    },
    "dark": {
        "bg": "#0d1210",
        "ink": "#d8e6df",
        "ink45": "#7a9086",
        "ink16": "#232e29",
        "panel": "#121a17",
        "chrome": "#1b1f1d",
        "chrome_txt": "#9aa8a1",
        "cat": {
            "belief":   ("#2d7a58", "#eaf6ef", "#173a2b", "#8fc4a8", "#5fbf92"),
            "idea":     ("#5e4fa0", "#efecfb", "#272247", "#b3a8e6", "#a596ec"),
            "decision": ("#94661a", "#fbf3e3", "#3a2d12", "#dcc08a", "#e0aa4a"),
            "fact":     ("#2a5f88", "#e9f2fa", "#15293a", "#93b9d6", "#6aa8d8"),
            "conflict": ("#9c3a37", "#fbeceb", "#3d1a19", "#e0a3a0", "#e07470"),
        },
        "warn": "#e07470",
        "ok": "#5fbf92",
    },
}

GLYPH = {"belief": "◆", "idea": "✦", "decision": "▲", "fact": "■", "conflict": "✕"}

# GUI Palette (Obsidian Slate + Emerald/Violet/Amber/Blue/Rose)
G_BG = "#070A10"
G_INK = "#0B0F17"
G_PANEL = "#0F1520"
G_PANEL2 = "#131B28"
G_LINE = "#1E293B"
G_LINE2 = "#2A3648"
G_TXT = "#E6EDF3"
G_MUTED = "#94A3B8"
G_DIM = "#64748B"
G_MINT = "#10B981"
G_EMERALD = "#34D399"
G_VIOLET = "#A78BFA"
G_VIOLET_BG = "#1B1530"
G_BLUE = "#38BDF8"
G_BLUE_BG = "#0C1E2E"
G_TEAL = "#2DD4BF"
G_AMBER = "#FBBF24"
G_AMBER_BG = "#291D0B"
G_ROSE = "#FB7185"
G_ROSE_BG = "#2B1218"
G_MINT_BG = "#0B241B"

GUI_KIND_STYLE: Dict[str, Tuple[str, str, str]] = {
    "belief": (G_EMERALD, G_MINT_BG, "◆"),
    "idea": (G_VIOLET, G_VIOLET_BG, "★"),
    "decision": (G_AMBER, G_AMBER_BG, "▲"),
    "fact": (G_BLUE, G_BLUE_BG, "■"),
    "conflict": (G_ROSE, G_ROSE_BG, "×"),
}

# ------------------------------------------------------------------ FigCraft node builder
nodes: Dict[int, Dict[str, Any]] = {}
_next = [1]


def alloc_id() -> int:
    nid = _next[0]
    _next[0] += 1
    return nid


def rgba(h: str, a: Optional[float] = None) -> Dict[str, float]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    al = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
    if a is not None:
        al = float(a)
    return {"r": r, "g": g, "b": b, "a": al}


def paint(h: str, a: Optional[float] = None) -> Dict[str, Any]:
    return {"type": "solid", "color": rgba(h, a), "opacity": 1.0, "visible": True, "blend": "normal"}


def stroke_cfg(w: float = 1.0, dashes: Optional[List[float]] = None, align: str = "inside") -> Dict[str, Any]:
    return {
        "weight": float(w),
        "align": align,
        "sides": None,
        "cap_start": "none",
        "cap_end": "none",
        "join": "miter",
        "miter_limit": 4.0,
        "dashes": dashes or [],
    }


def tf(x: float, y: float) -> List[float]:
    return [1.0, 0.0, 0.0, 1.0, float(x), float(y)]


def add(parent: int, node: Dict[str, Any]) -> int:
    nid = alloc_id()
    node["id"] = nid
    node["parent"] = parent
    nodes[nid] = node
    nodes[parent].setdefault("children", []).append(nid)
    return nid


def g_shadow(color: str = "#000000", a: float = 0.42, y: float = 14, blur: float = 32) -> List[Dict[str, Any]]:
    return [
        {
            "type": "dropShadow",
            "color": rgba(color, a),
            "offset": [0.0, float(y)],
            "radius": float(blur),
            "spread": 0.0,
            "blend": "normal",
            "show_behind": False,
            "visible": True,
        }
    ]


def n_frame(
    parent: int,
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: Optional[str] = None,
    line: Optional[str] = None,
    lw: float = 1.0,
    r: float = 0.0,
    clip: bool = False,
    effects: Optional[List[Dict[str, Any]]] = None,
    alpha: Optional[float] = None,
    dashes: Optional[List[float]] = None,
) -> int:
    n: Dict[str, Any] = {
        "name": name,
        "type": "frame",
        "children": [],
        "transform": tf(x, y),
        "width": float(w),
        "height": float(h),
        "fills": [paint(fill, alpha)] if fill else [],
        "clip": clip,
    }
    if line:
        n["strokes"] = [paint(line)]
        n["stroke"] = stroke_cfg(lw, dashes=dashes)
    if r:
        rr = [float(v) for v in (r if isinstance(r, list) else [r] * 4)]
        n["corners"] = {"radii": rr, "smoothing": 0.6}
    if effects:
        n["effects"] = effects
    return add(parent, n)


def n_rect(
    parent: int,
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: Optional[str] = None,
    line: Optional[str] = None,
    lw: float = 1.0,
    r: float = 0.0,
    dashes: Optional[List[float]] = None,
    alpha: Optional[float] = None,
    align: str = "inside",
) -> int:
    n: Dict[str, Any] = {
        "name": name,
        "type": "rectangle",
        "blend": "normal",
        "transform": tf(x, y),
        "width": float(w),
        "height": float(h),
        "fills": [paint(fill, alpha)] if fill else [],
    }
    if line:
        n["strokes"] = [paint(line)]
        n["stroke"] = stroke_cfg(lw, dashes, align=align)
    if r:
        n["corners"] = {"radii": [float(r)] * 4, "smoothing": 0.4}
    return add(parent, n)


def n_text(
    parent: int,
    s: str,
    x: float,
    y: float,
    color: str = G_TXT,
    bold: bool = False,
    size: float = 12.0,
    lh: Optional[float] = None,
    ls: float = 0.0,
    family: str = "Inter",
    w: Optional[float] = None,
    align: str = "left",
    style_name: Optional[str] = None,
) -> int:
    lhv = float(lh or round(size * 1.4))
    lines = max(1, s.count("\n") + 1)
    if w:
        cpl = max(1, int(w / (size * 0.56)))
        lines = sum(max(1, math.ceil(len(ln) / cpl)) for ln in s.split("\n"))
        est_w = float(w)
    else:
        max_len = max((len(ln) for ln in s.split("\n")), default=1)
        adv = 0.6021 if family == "Menlo" else 0.56
        est_w = max(4.0, float(max_len * size * adv + 2))
    n: Dict[str, Any] = {
        "name": s[:40].replace("\n", " "),
        "type": "text",
        "characters": s,
        "style": {
            "font_family": family,
            "font_style": style_name or ("Bold" if bold else "Regular"),
            "font_size": float(size),
            "line_height": {"unit": "pixels", "value": lhv},
            "letter_spacing": {"unit": "pixels", "value": float(ls)},
            "decoration": "none",
            "case": "original",
            "fills": None,
            "link": None,
        },
        "auto_resize": "height" if w else "widthAndHeight",
        "blend": "normal",
        "transform": tf(x, y),
        "width": est_w,
        "height": float(lines * lhv),
        "fills": [paint(color)],
        "align_h": align,
        "child_layout": {
            "sizing_h": "fixed" if w else "hug",
            "sizing_v": "hug",
            "absolute": False,
            "min_w": None,
            "max_w": None,
            "min_h": None,
            "max_h": None,
            "grid_column": None,
            "grid_row": None,
            "grid_column_span": 0,
            "grid_row_span": 0,
        },
    }
    return add(parent, n)


def pill(
    parent: int,
    label: str,
    x: float,
    y: float,
    fg: str,
    bg: str,
    border: Optional[str] = None,
    size: float = 11.0,
    bold: bool = True,
    family: str = "Inter",
    px: float = 10.0,
    py: float = 4.0,
    dashes: Optional[List[float]] = None,
    lw: float = 1.0,
) -> Tuple[int, float]:
    adv = 0.6021 if family == "Menlo" else 0.56
    tw = len(label) * size * adv
    pw = round(tw + px * 2)
    ph = round(size * 1.35 + py * 2)
    box_id = n_frame(parent, f"pill:{label[:20]}", x, y, pw, ph, fill=bg, line=border, lw=lw, r=round(ph / 2), dashes=dashes)
    n_text(box_id, label, px, py - 0.5, color=fg, bold=bold, size=size, lh=round(size * 1.35), family=family)
    return box_id, float(pw)


def knowledge_pill_card(
    parent: int,
    x: float,
    y: float,
    w: float,
    h: float,
    kind: str,
    title: str,
    meta: str,
    tracked: bool = False,
    selected: bool = False,
    pinned: bool = False,
) -> int:
    """Render a discrete, disconnected clickable Knowledge Pill (2-line brick/pill hybrid)."""
    fg, bg_tint, glyph = GUI_KIND_STYLE[kind]
    fill = bg_tint if (tracked or selected) else G_INK
    border = "#F8FAFC" if selected else fg
    lw = 2.0 if selected else (1.2 if tracked else 1.0)
    dashes = None if (tracked or selected) else [4.0, 3.0]
    card = n_frame(parent, f"kpill:{title[:18]}", x, y, w, h, fill=fill, line=border, lw=lw, r=10, dashes=dashes)

    # Left kind accent dot/bar
    n_rect(card, "accent", 0, 8, 4, h - 16, fill=fg, r=2)
    # Glyph + Title
    status_dot = "●" if tracked else "○"
    n_text(card, glyph, 12, 8, fg, bold=True, size=12)
    max_title_chars = max(10, int((w - 52) / 6.8))
    t_disp = title if len(title) <= max_title_chars else title[: max_title_chars - 1] + "…"
    n_text(card, t_disp, 28, 8, "#F8FAFC" if selected else G_TXT, bold=True, size=11.5)
    n_text(card, status_dot, w - 20, 8, G_EMERALD if tracked else G_MUTED, bold=True, size=12)

    # Bottom metadata line
    sub = meta + (" · pin" if pinned else "")
    n_text(card, sub, 28, 28, fg if selected else G_MUTED, size=10, family="Menlo")
    return card


# ================================================================== PAGE 1: GUI VISUAL WORKFLOW
def gui_topbar(root: int, subtitle: str, badge_label: str, live_label: str = "LIVE · agy-ffc4337a") -> None:
    bar = n_frame(root, "topbar", 0, 0, 1440, 64, fill=G_INK, line=G_LINE, lw=1.0)
    for idx, (cx, cy, col) in enumerate([(24, 22, G_EMERALD), (35, 22, G_VIOLET), (24, 33, G_AMBER), (35, 33, G_BLUE)]):
        n_rect(bar, f"logo-{idx}", cx, cy, 9, 9, fill=col, r=2)
    n_text(bar, "Context Palace", 54, 21, G_TXT, bold=True, size=15)
    n_text(bar, f"/  {subtitle}", 174, 22, G_MUTED, size=13)
    sbox = n_frame(bar, "search", 470, 14, 410, 36, fill=G_PANEL2, line=G_LINE2, r=8)
    n_text(sbox, "Search pills across checkpoint, rules, files, turns...", 14, 10, G_MUTED, size=11.5)
    n_text(sbox, "⌘K", 374, 10, G_TXT, bold=True, size=11, family="Menlo")

    pw2 = round(len(live_label) * 11 * 0.6021 + 20)
    x2 = 1416.0 - pw2
    pw1 = round(len(badge_label) * 11 * 0.56 + 22)
    x1 = x2 - 12.0 - pw1
    pill(bar, badge_label, x1, 17, G_EMERALD, G_MINT_BG, border=G_MINT, size=11, px=11)
    pill(bar, live_label, x2, 17, G_TXT, G_PANEL2, border=G_LINE2, size=11, family="Menlo")


def gui_footer(root: int, hints: List[Tuple[str, str]]) -> None:
    bar = n_frame(root, "footer", 0, 852, 1440, 48, fill=G_INK, line=G_LINE, lw=1.0)
    x = 24.0
    for k, desc in hints:
        _, pw = pill(bar, k, x, 11, G_TXT, G_PANEL2, border=G_LINE2, size=11, family="Menlo", px=8, py=4)
        n_text(bar, desc, x + pw + 8, 15, G_MUTED, size=11.5)
        x += pw + 8 + len(desc) * 6.5 + 20


def build_g1(page_id: int, ox: float, oy: float) -> None:
    """G1: Blockified Checkpoint X-Ray + Click-to-Read Pill Inspector (Zero Connections)."""
    n_text(page_id, "G1 · Blockified Session X-Ray — Checkpoint Pill Wall & Track-as-Block Inspector", ox, oy - 42, G_TXT, bold=True, size=20)
    root = n_frame(page_id, "G1 · Blockified Session X-Ray", ox, oy, 1440, 900, fill=G_BG, r=12, clip=True, effects=g_shadow())
    gui_topbar(root, "Windows / agy-ffc4337a / X-Ray Blocks", "30 / 132 pills tracked ●")

    # Top strata budget + pill filter bar (8pt grid: x=24, y=76, w=1392, h=88)
    hdr = n_frame(root, "strata-budget-bar", 24, 76, 1392, 88, fill=G_PANEL, line=G_LINE2, r=12)
    n_text(hdr, "SESSION ANATOMY · agy-ffc4337a (gemini-4-hydrogen) · 567,131 / 1,000,000 tok (56.7%)", 16, 12, G_TXT, bold=True, size=12)
    # Segmented toggle: [Pill Wall] vs [Raw .md]
    _, vw = pill(hdr, "◉ Pill Wall", 1184, 8, G_INK, G_MINT, size=10.5, px=10, py=4)
    pill(hdr, "Raw .md", 1184 + vw + 8, 8, G_MUTED, G_PANEL2, border=G_LINE2, size=10.5, px=10, py=4)

    bar_bg = n_frame(hdr, "bar", 16, 36, 1360, 14, fill="#080B12", line=G_LINE2, r=5, clip=True)
    sx = 0.0
    for sname, sw, scol in [("Turns 543.4K", 740, G_TEAL), ("Rules 17.1K", 44, G_BLUE), ("Checkpoint 6.0K", 28, G_AMBER), ("Capsule 1.6K", 16, G_MINT), ("Files 0.7K", 10, G_VIOLET)]:
        n_rect(bar_bg, sname, sx, 0, sw, 14, fill=scol)
        sx += sw + 2
    n_rect(bar_bg, "80pct-mark", 1088, 0, 2, 14, fill=G_ROSE)

    fx = 16.0
    for flbl, on in [("All Pills (132)", True), ("● Tracked in Lake (30)", False), ("○ Ephemeral Only (102)", False), ("★ Resumption & Tasks", False), ("◆ Rules & Constraints", False)]:
        _, pw = pill(hdr, flbl, fx, 58, G_INK if on else G_MUTED, G_EMERALD if on else G_PANEL2, border=G_EMERALD if on else G_LINE, size=10, px=10, py=3)
        fx += pw + 8

    # Column 1: Left Strata Rail (x=24, y=176, w=264, h=660)
    rail = n_frame(root, "strata-rail", 24, 176, 264, 660, fill=G_PANEL, line=G_LINE, r=12)
    n_text(rail, "CONTEXT STRATA (1–5)", 16, 16, G_MUTED, bold=True, size=11, ls=0.8)
    rail_items = [
        ("1 · Capsule", "1.6K · 21 pills · 21 ●", G_EMERALD, False),
        ("2 · Checkpoint #491", "6.0K · 18 pills · 3 ●", G_AMBER, True),
        ("3 · Rules & Hooks", "17.1K · 14 pills · 2 ●", G_BLUE, False),
        ("4 · Files & Tools", "703t · 39 pills · 0 ●", G_VIOLET, False),
        ("5 · Live Turns", "543.4K · 40 pills · 4 ●", G_TEAL, False),
    ]
    ry = 44.0
    for rtitle, rsub, rcol, active in rail_items:
        rc = n_frame(rail, f"rail-{rtitle[:8]}", 12, ry, 240, 76, fill="#172420" if active else G_PANEL2, line=G_MINT if active else G_LINE, lw=1.8 if active else 1.0, r=8)
        n_rect(rc, "accent", 0, 10, 4, 56, fill=rcol, r=2)
        n_text(rc, rtitle, 14, 14, "#F8FAFC" if active else G_TXT, bold=True, size=12.5)
        n_text(rc, rsub, 14, 38, rcol if active else G_MUTED, size=11, family="Menlo")
        if active:
            pill(rc, "PILLS", 182, 12, G_INK, G_MINT, size=9, px=6, py=2)
        ry += 84.0

    # Rail footer card: Block Tracking Status
    trk_box = n_frame(rail, "tracking-summary", 12, 476, 240, 168, fill=G_INK, line=G_LINE2, r=8)
    n_text(trk_box, "BLOCK TRACKING STATUS", 14, 12, G_MUTED, bold=True, size=10.5)
    n_text(trk_box, "● Solid Pill = Tracked in Lake\n○ Dashed Pill = In-Window Only\n\nClick any pill to read what it is.\nPress [space] to track as block.", 14, 34, G_TXT, size=11, w=212)
    pill(trk_box, "[b] Track Entire Checkpoint", 14, 128, G_EMERALD, G_MINT_BG, border=G_MINT, size=10.5, px=12, py=5)

    # Column 2: Center Spatial Pill Wall (NO CONNECTIONS — pure clickable nodes!) (x=304, y=176, w=688, h=660)
    wall = n_frame(root, "pill-wall-pane", 304, 176, 688, 660, fill=G_PANEL, line=G_LINE, r=12)
    n_text(wall, "CHECKPOINT #491 · 18 KNOWLEDGE PILLS (DISCONNECTED SPATIAL NODES — CLICK TO READ)", 16, 16, G_AMBER, bold=True, size=11, ls=0.6)
    n_text(wall, "23.8K char compaction summary parsed into atomic ideas, decisions, facts, constraints & conflicts", 16, 36, G_MUTED, size=11)

    # Group 1: Resumption Frame & User Requests
    n_text(wall, "RESUMPTION FRAME & USER REQUESTS (3)", 16, 68, G_MUTED, bold=True, size=10, ls=0.8)
    knowledge_pill_card(wall, 16, 88, 224, 52, "idea", "Compaction Resumption Frame", "idea · 38t · L0-L2", tracked=False, selected=True)
    knowledge_pill_card(wall, 248, 88, 212, 52, "idea", "Req #1: TinCan Cmd-K Ripout", "idea · 118t · req #1", tracked=True)
    knowledge_pill_card(wall, 468, 88, 204, 52, "idea", "Req #2: Status & Swarm Plan", "idea · 28t · req #2", tracked=False)

    # Group 2: Task Overview & Completed Audit Fixes
    n_text(wall, "TASK OVERVIEW & COMPLETED FIXES (6)", 16, 160, G_MUTED, bold=True, size=10, ls=0.8)
    knowledge_pill_card(wall, 16, 180, 212, 52, "decision", "Rip Out Car/iOS Mockups", "decision · 45t · done", tracked=True)
    knowledge_pill_card(wall, 236, 180, 220, 52, "decision", "Discord Room Roster Chat", "decision · 62t · done", tracked=False)
    knowledge_pill_card(wall, 464, 180, 208, 52, "fact", "Fix copilot_ui Double JSON", "fact · 52t · audit", tracked=True)
    knowledge_pill_card(wall, 16, 240, 216, 52, "fact", "Fix mesh_os_ui Harness Bar", "fact · 48t · audit", tracked=False)
    knowledge_pill_card(wall, 240, 240, 212, 52, "fact", "Fix tincan_brew CLI Dispatch", "fact · 41t · audit", tracked=False)
    knowledge_pill_card(wall, 460, 240, 212, 52, "decision", "Ad-Supported Credit Home", "decision · 54t · scope", tracked=False)

    # Group 3: Key Findings, Conflicts & Active Constraints
    n_text(wall, "KEY FINDINGS, CONFLICTS & CONSTRAINTS (5)", 16, 312, G_MUTED, bold=True, size=10, ls=0.8)
    knowledge_pill_card(wall, 16, 332, 220, 52, "conflict", "pytest Bare Hang PID 27871", "conflict · 64t · find #1", tracked=True)
    knowledge_pill_card(wall, 244, 332, 216, 52, "conflict", "Rust Test Xcode SDK Err", "conflict · 58t · find #2", tracked=False)
    knowledge_pill_card(wall, 468, 332, 204, 52, "belief", "Never Re-Open Read Files", "belief · 41t · rule #3", tracked=True, pinned=True)
    knowledge_pill_card(wall, 16, 392, 224, 52, "belief", "Edit Directly From Code Map", "belief · 37t · rule #4", tracked=False)
    knowledge_pill_card(wall, 248, 392, 220, 52, "belief", "Read <=100 Lines Only If Err", "belief · 34t · rule #5", tracked=False)

    # Group 4: Next Steps & Code Map Snapshots
    n_text(wall, "NEXT STEPS & CODE MAP SNAPSHOTS (4)", 16, 464, G_MUTED, bold=True, size=10, ls=0.8)
    knowledge_pill_card(wall, 16, 484, 212, 52, "idea", "Next 1: node --check HTML", "idea · 44t · step #1", tracked=False)
    knowledge_pill_card(wall, 236, 484, 216, 52, "idea", "Next 2: 53-File pytest Sweep", "idea · 56t · step #2", tracked=False)
    knowledge_pill_card(wall, 460, 484, 212, 52, "idea", "Next 3: Emerald Summary Div", "idea · 34t · step #3", tracked=False)
    knowledge_pill_card(wall, 16, 544, 324, 52, "fact", "Code Map: 5 UI Modules & Line Ranges", "fact · 410t · §4 map", tracked=False)
    knowledge_pill_card(wall, 348, 544, 324, 52, "fact", "Files Already Read: 14 Paths Cached", "fact · 320t · §3 read", tracked=False)

    # Bottom navigation hint inside wall
    wall_tip = n_frame(wall, "wall-hint", 16, 612, 656, 34, fill=G_INK, line=G_LINE, r=6)
    n_text(wall_tip, "No connecting wires: spatial groups preserve context cleanly. Use ←↑↓→ or click any pill to read on the right →", 12, 9, G_MUTED, size=10.5)

    # Column 3: Click-to-Read Pill Inspector & Block Tracker (x=1008, y=176, w=408, h=660)
    insp = n_frame(root, "pill-inspector", 1008, 176, 408, 660, fill=G_PANEL, line=G_MINT, lw=1.5, r=12)
    pill(insp, "★ IDEA", 16, 16, G_VIOLET, G_VIOLET_BG, border=G_VIOLET, size=10, px=10, py=3)
    pill(insp, "○ EPHEMERAL · NOT IN LAKE", 104, 16, G_AMBER, G_AMBER_BG, border=G_AMBER, size=10, px=10, py=3)
    n_text(insp, "Compaction Resumption Frame", 16, 48, "#F8FAFC", bold=True, size=16)
    n_text(insp, "Checkpoint #491 · lines 1–3 · ~38 tokens (0.6% of stratum)", 16, 74, G_MUTED, size=11, family="Menlo")

    # Section: What this pill is
    what_card = n_frame(insp, "what-this-is", 16, 104, 376, 108, fill=G_INK, line=G_LINE2, r=8)
    n_text(what_card, "WHAT THIS KNOWLEDGE PILL IS", 14, 10, G_EMERALD, bold=True, size=10, ls=0.8)
    n_text(what_card, "Harness-injected compaction framing directive explaining that full conversation history was truncated and instructing the model to resume efficiently using the structured summary below.", 14, 30, G_TXT, size=11.5, w=348)

    # Section: Exact scrubbed content
    raw_card = n_frame(insp, "exact-content", 16, 224, 376, 148, fill=G_INK, line=G_VIOLET, lw=1.0, r=8)
    n_text(raw_card, "EXACT PILL CONTENT (SCRUBBED)", 14, 10, G_VIOLET, bold=True, size=10, ls=0.8)
    n_text(raw_card, "“You are continuing work on the task described above, but you have lost access to the full conversation history, and need to resume work efficiently using the progress summary below:”", 14, 32, "#F8FAFC", size=12, w=348)
    n_text(raw_card, "kind: antigravity_checkpoint · step: 491", 14, 118, G_MUTED, size=10, family="Menlo")

    # Section: Track as Block controls
    trk_panel = n_frame(insp, "track-controls", 16, 384, 376, 260, fill=G_INK, line=G_LINE2, r=8)
    n_text(trk_panel, "TRACK THIS PILL AS A LAKE BLOCK", 14, 12, G_TXT, bold=True, size=10.5, ls=0.7)
    n_text(trk_panel, "Assign epistemic kind ([t] cycle):", 14, 36, G_MUTED, size=10.5)
    kx = 14.0
    for klbl, on, col in [("◆ Belief", False, G_EMERALD), ("★ Idea", True, G_VIOLET), ("▲ Dec", False, G_AMBER), ("■ Fact", False, G_BLUE)]:
        _, kpw = pill(trk_panel, klbl, kx, 56, G_INK if on else col, col if on else G_PANEL2, border=col, size=10, px=8, py=3)
        kx += kpw + 8

    n_text(trk_panel, "Canonical node name in Context Lake:", 14, 92, G_MUTED, size=10.5)
    slug_box = n_frame(trk_panel, "slug-input", 14, 112, 348, 32, fill=G_PANEL2, line=G_LINE2, r=6)
    n_text(slug_box, "compaction_resumption_frame", 10, 8, G_EMERALD, bold=True, size=11.5, family="Menlo")

    cta1 = n_frame(trk_panel, "cta-track", 14, 156, 348, 40, fill=G_MINT, r=8)
    n_text(cta1, "[space]  Track Pill as Lake Block  (○ → ●)", 38, 12, G_INK, bold=True, size=12)

    cta2 = n_frame(trk_panel, "cta-pin", 14, 204, 170, 38, fill=G_PANEL2, line=G_MINT, r=8)
    n_text(cta2, "[p] Track & Pin", 34, 11, G_EMERALD, bold=True, size=11)

    cta3 = n_frame(trk_panel, "cta-raw", 192, 204, 170, 38, fill=G_PANEL2, line=G_LINE2, r=8)
    n_text(cta3, "[r] View Raw .md", 30, 11, G_TXT, size=11)

    gui_footer(root, [("1–5", "Switch Stratum"), ("←↑↓→", "Select Pill"), ("space", "Track as Block"), ("p", "Track & Pin"), ("f", "Filter ●/○"), ("w", "Pill / Raw"), ("esc", "Close")])


def build_g2(page_id: int, ox: float, oy: float) -> None:
    """G2: All 5 Strata Pillified — Rules/Hooks, Files/Tools, Live Turns, Capsule."""
    n_text(page_id, "G2 · Pillifying Every Stratum — Rules, Files/Tools, Live Turns & Capsule", ox, oy - 42, G_TXT, bold=True, size=20)
    root = n_frame(page_id, "G2 · All Strata Pillified", ox, oy, 1440, 900, fill=G_BG, r=12, clip=True, effects=g_shadow())
    gui_topbar(root, "X-Ray Blocks / All Strata Matrix", "4 Strata Decomposed into Clickable Pills")

    quads = [
        (
            24, 76, "3 · RULES & HOOKS (14 PILLS · 17.1K TOK)", G_BLUE,
            "Markdown rule files & hook outputs split by section/directive so 16.8K CLAUDE.md bloat is inspectable",
            [
                ("belief", "FAU Z-Number Z23961745", "~/AGENTS.md · 28t", True, True, True),
                ("belief", "Summary-Only + Emerald Div", "~/AGENTS.md · 84t", True, False, True),
                ("belief", "Context Palace MCP Rules", "plugin/AGENTS · 102t", True, False, False),
                ("fact", "CLAUDE: ArtCraft 15-App Table", "~/.claude · 4.2K", False, False, False),
                ("fact", "CLAUDE: Vercel Deploy Matrix", "~/.claude · 3.1K", False, False, False),
                ("idea", "Hook: PostInvocation Delta", "agy_hook · 320t", False, False, False),
            ],
            "READ: ◆ FAU Z-Number Z23961745 (● PINNED) — Institutional graduate ID & summary formatting rule injected at session root.",
        ),
        (
            732, 76, "4 · FILES & TOOLS (39 PILLS · 703 TOK)", G_VIOLET,
            "Every touched file & invoked tool rendered as a hotness-tagged pill with call frequency and module role",
            [
                ("fact", "mesh_os_ui.py (91×)", "UI · 91 refs", False, True, False),
                ("fact", "copilot_ui.py (27×)", "UI · 27 refs", True, False, False),
                ("fact", "workstation_ui.py (26×)", "UI · 26 refs", False, False, False),
                ("fact", "server.py (26×)", "API · 26 refs", False, False, False),
                ("idea", "Tool: read_file (317×)", "tool · 42% calls", False, False, False),
                ("decision", "Tool: edit_file (96×)", "tool · 13% calls", False, False, False),
            ],
            "READ: ■ mesh_os_ui.py (91× references) — Hottest file in window; click [space] to track file contract as a Lake Block.",
        ),
        (
            24, 468, "5 · LIVE CHAT TURNS (40 PILLS · 543.4K TOK)", G_TEAL,
            "Chronological turns compressed into 3-5 word topic pills with extracted block badges & chat jump",
            [
                ("idea", "T612 YOU: Inspect Window Context", "user · 140t · 1 blk", True, True, False),
                ("fact", "T613 ASST: Added session_xray", "asst · 1.2K", False, False, False),
                ("decision", "T618 ASST: 18/18 X-Ray Green", "asst · 480t · test", True, False, False),
                ("conflict", "T621 ASST: Bare pytest Hang", "asst · 310t · err", False, False, False),
                ("idea", "T625 YOU: Add Pill Wall Design", "user · 96t", False, False, False),
                ("idea", "T628 YOU: Blockify X-Ray Strata", "user · 112t", False, False, False),
            ],
            "READ: ★ T612 YOU — “can we look inside and see what context is loaded on the windows?” -> [Enter Open in Chat] or [space Track].",
        ),
        (
            732, 468, "1 · PALACE CAPSULE (21 PILLS · 1.6K TOK)", G_MINT,
            "Injected window blocks & sidecar markdown facts pillified with fidelity badges (full vs ≈ summary)",
            [
                ("belief", "inside_context_loaded_windows", "full · 56t", True, True, True),
                ("fact", "compackt_inject_mocked_because", "≈ sum · 31t", True, False, True),
                ("idea", "plug_context_management_system", "full · 68t", True, False, True),
                ("decision", "dark_mode_clickable_manageable", "full · 94t", True, False, True),
                ("conflict", "capsule <= 4K bloat guard", "sidecar · 42t", True, False, False),
                ("belief", "sqlite_wal_bitemporal", "sidecar · 51t", True, False, True),
            ],
            "READ: ◆ inside_context_loaded_windows (● PINNED · full fidelity) — [r] Toggle Summary Fidelity · [o] Open BlockDetail.",
        ),
    ]

    for qx, qy, title, col, desc, pills_data, read_line in quads:
        card = n_frame(root, f"quad-{title[:10]}", qx, qy, 684, 372, fill=G_PANEL, line=G_LINE2, r=12)
        n_text(card, title, 18, 16, col, bold=True, size=12, ls=0.6)
        n_text(card, desc, 18, 36, G_MUTED, size=11, w=648)

        px, py = 18.0, 68.0
        for idx, (k, ptitle, pmeta, trk, sel, pin) in enumerate(pills_data):
            col_idx = idx % 3
            row_idx = idx // 3
            knowledge_pill_card(card, px + col_idx * 218, py + row_idx * 64, 210, 54, k, ptitle, pmeta, tracked=trk, selected=sel, pinned=pin)

        # Inline Click-to-Read bar at bottom of quadrant
        rbox = n_frame(card, "quad-read", 18, 212, 648, 92, fill=G_INK, line=col, lw=1.0, r=8)
        n_text(rbox, read_line, 14, 14, G_TXT, size=11.5, w=620)
        pill(rbox, "[space] Track / Inspect Block", 14, 54, G_INK, G_MINT, size=10, px=10, py=3)
        pill(rbox, "[p] Pin to Capsule", 214, 54, G_TXT, G_PANEL2, border=G_LINE2, size=10, px=10, py=3)

        # Bottom summary strip
        n_text(card, "No edges/wires · Every node maps 1:1 to a Trackable ConceptNode in ~/.context_palace/context_lake.db", 18, 336, G_DIM, size=10.5, family="Menlo")

    gui_footer(root, [("1–5", "Jump Stratum"), ("click", "Read Pill Content"), ("space", "Track as Lake Block"), ("p", "Pin to Capsule"), ("esc", "Back to Wells")])


# ================================================================== PAGE 2: 200x54 TERMINAL TUI
class Canvas:
    def __init__(self, theme: str, cols: int = COLS, rows: int = ROWS) -> None:
        self.theme_name = theme
        self.t = THEMES[theme]
        self.cols, self.rows = cols, rows
        self.ch = [[" "] * cols for _ in range(rows)]
        self.fg = [[self.t["ink"]] * cols for _ in range(rows)]
        self.bg: List[List[Optional[str]]] = [[None] * cols for _ in range(rows)]
        self.bold = [[False] * cols for _ in range(rows)]
        self.boxes: List[Tuple[int, int, int, int, str, str]] = []
        self.rules: List[Tuple[int, int, int, str, bool]] = []
        self.over: set[Tuple[int, int]] = set()
        self.layers: List[Canvas] = []

    def overlay(self) -> "Canvas":
        o = Canvas(self.theme_name, self.cols, self.rows)
        self.layers.append(o)
        return o

    def put(self, x: int, y: int, s: str, fg: Optional[str] = None, bg: Optional[str] = None, bold: bool = False) -> None:
        if not (0 <= y < self.rows):
            return
        for i, c in enumerate(s):
            xx = x + i
            if 0 <= xx < self.cols:
                self.ch[y][xx] = c
                self.fg[y][xx] = fg or self.t["ink"]
                if bg is not None:
                    self.bg[y][xx] = bg
                self.bold[y][xx] = bold

    def fill(self, x: int, y: int, w: int, h: int, bg: Optional[str], char: str = " ", fg: Optional[str] = None) -> None:
        for yy in range(max(0, y), min(self.rows, y + h)):
            for xx in range(max(0, x), min(self.cols, x + w)):
                self.bg[yy][xx] = bg
                self.ch[yy][xx] = char
                if fg:
                    self.fg[yy][xx] = fg

    def box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        color: Optional[str] = None,
        style: str = "round",
        title: Optional[str] = None,
        right: Optional[str] = None,
        bg: Optional[str] = None,
    ) -> None:
        self.fill(x, y, w, h, bg)
        col = color or self.t["ink"]
        self.boxes.append((x, y, w, h, col, style))
        if title:
            tstr = f" {title} "
            self.put(x + 2, y, tstr, col, bg=bg or self.t["bg"], bold=True)
            self.over.update((x + 2 + i, y) for i in range(len(tstr)))
        if right:
            rstr = f" {right} "
            self.put(x + w - len(rstr) - 3, y, rstr, self.t["ink45"], bg=bg or self.t["bg"])
            self.over.update((x + w - len(rstr) - 3 + i, y) for i in range(len(rstr)))

    def rule(self, x: int, y: int, w: int, color: Optional[str] = None, dashed: bool = False) -> None:
        self.rules.append((x, y, w, color or self.t["ink16"], dashed))

    def dim(self, amount: float = 0.72) -> None:
        bgc = self.t["bg"]
        for y in range(self.rows):
            for x in range(self.cols):
                self.fg[y][x] = mix(self.fg[y][x], bgc, amount)
                if self.bg[y][x]:
                    self.bg[y][x] = mix(self.bg[y][x], bgc, amount)
        self.boxes = [(a, b, c, d, mix(e, bgc, amount), f) for (a, b, c, d, e, f) in self.boxes]
        self.rules = [(a, b, c, mix(d, bgc, amount), e) for (a, b, c, d, e) in self.rules]

    def pill_brick(
        self,
        x: int,
        y: int,
        w: int,
        cat: str,
        title: str,
        meta: str,
        tracked: bool = False,
        selected: bool = False,
    ) -> None:
        t = self.t
        hb, hf, cb, cf, gc = t["cat"][cat]
        dot = "●" if tracked else "○"
        gl = GLYPH[cat]
        if selected:
            bgc, fgc, glc = t["ink"], t["bg"], gc
            meta_fg = mix(fgc, bgc, 0.25)
        elif tracked:
            bgc, fgc, glc = hb, hf, hf
            meta_fg = mix(fgc, bgc, 0.28)
        else:
            bgc, fgc, glc = cb, cf, gc
            meta_fg = mix(fgc, bgc, 0.28)
        self.fill(x, y, w, 2, bgc)
        self.put(x + 1, y, gl, glc, bgc, True)
        max_lbl = max(4, w - 6)
        lbl = title if len(title) <= max_lbl else title[: max_lbl - 1] + "…"
        self.put(x + 3, y, lbl, fgc, bgc, selected or tracked)
        self.put(x + w - 2, y, dot, glc if selected else fgc, bgc, True)
        self.put(x + 3, y + 1, meta[: max(1, w - 4)], meta_fg, bgc)


def mix(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def safe_char(c: str) -> bool:
    o = ord(c)
    return o < 0x7F or 0x2500 <= o <= 0x25FF or c in "·…◆✦▲■✕✓⏎→←↑↓▸●○◉"


def emit_tui_layer(cv: Canvas, term: int) -> None:
    runs: Dict[Tuple[int, int, str], List[int]] = {}
    for yy in range(cv.rows):
        xx = 0
        while xx < cv.cols:
            b = cv.bg[yy][xx]
            if b is None:
                xx += 1
                continue
            x0 = xx
            ov = (xx, yy) in cv.over
            while xx < cv.cols and cv.bg[yy][xx] == b and ((xx, yy) in cv.over) == ov:
                xx += 1
            runs.setdefault((x0, xx - x0, b), []).append(yy)
    rects = []
    for (x0, w, b), ys in runs.items():
        ys.sort()
        start = prev = ys[0]
        for yy in ys[1:] + [None]:
            if yy is not None and yy == prev + 1:
                prev = yy
                continue
            rects.append((x0, start, w, prev - start + 1, b))
            if yy is not None:
                start = prev = yy
    late = []
    for (x0, y0, w, h, b) in sorted(rects, key=lambda r: (r[1], r[0])):
        if h == 1 and all((xx, y0) in cv.over for xx in range(x0, x0 + w)):
            late.append((x0, y0, w, h, b))
            continue
        n_rect(term, "cell-bg", x0 * CW, y0 * CH, w * CW, h * CH, fill=b)

    for (bx, by, bw, bh, col, style) in cv.boxes:
        X, Y, Wd, Hd = (bx + 0.5) * CW, (by + 0.5) * CH, (bw - 1) * CW, (bh - 1) * CH
        if style == "double":
            n_rect(term, "border-dbl-out", X - 1.5, Y - 1.5, Wd + 3, Hd + 3, line=col, lw=1.0, align="center")
            n_rect(term, "border-dbl-in", X + 1.5, Y + 1.5, Wd - 3, Hd - 3, line=col, lw=1.0, align="center")
        else:
            n_rect(
                term,
                f"border-{style}",
                X,
                Y,
                Wd,
                Hd,
                line=col,
                lw=2.0 if style == "heavy" else 1.0,
                r=CW * 0.75 if style == "round" else 0.0,
                dashes=[CW * 0.5, CW * 0.5] if style == "dashed" else None,
                align="center",
            )
    for (rx, ry, rw, col, dashed) in cv.rules:
        if dashed:
            for k in range(rw):
                n_rect(term, "rule-dash", (rx + k) * CW + 1, (ry + 0.5) * CH, CW * 0.55, 1.0, fill=col)
        else:
            n_rect(term, "rule-line", rx * CW, (ry + 0.5) * CH, rw * CW, 1.0, fill=col)

    for (x0, y0, w, h, b) in late:
        n_rect(term, "title-bg", x0 * CW, y0 * CH, w * CW, h * CH, fill=b)

    for yy in range(cv.rows):
        xx = 0
        while xx < cv.cols:
            c = cv.ch[yy][xx]
            if c == " ":
                xx += 1
                continue
            if not safe_char(c):
                n_text(term, c, xx * CW, yy * CH, color=cv.fg[yy][xx], bold=cv.bold[yy][xx], size=FS, lh=CH, family="Menlo")
                xx += 1
                continue
            st = (cv.fg[yy][xx], cv.bold[yy][xx])
            x0, buf, spaces = xx, "", 0
            while xx < cv.cols:
                c = cv.ch[yy][xx]
                if c == " ":
                    if spaces >= 1:
                        break
                    spaces = 1
                    buf += c
                    xx += 1
                    continue
                if not safe_char(c) or (cv.fg[yy][xx], cv.bold[yy][xx]) != st:
                    break
                spaces = 0
                buf += c
                xx += 1
            buf = buf.rstrip()
            xx = max(xx - spaces, x0 + 1)
            n_text(term, buf, x0 * CW, yy * CH, color=st[0], bold=st[1], size=FS, lh=CH, family="Menlo")


def emit_terminal_window(cv: Canvas, parent: int, name: str, x: float, y: float, title: str) -> int:
    t = cv.t
    W, H = cv.cols * CW, cv.rows * CH
    pad = 14
    win = n_frame(parent, name, x, y, W + pad * 2, H + pad * 2 + 30, fill=t["chrome"], r=12, clip=True, effects=g_shadow(a=0.35, y=18, blur=40))
    for i, c in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        n_rect(win, f"tl-{i}", 14 + i * 20, 10, 12, 12, fill=c, r=6)
    n_text(win, title, (W + pad * 2) / 2 - len(title) * 3.5, 7, color=t["chrome_txt"], bold=True, size=12, lh=16, family="Inter")
    term = n_frame(win, "terminal 200x54", pad, 30 + pad, W, H, fill=t["bg"], clip=True)
    for li, layer in enumerate([cv] + cv.layers):
        tgt = term if li == 0 else n_frame(term, f"overlay-{li}", 0, 0, W, H)
        emit_tui_layer(layer, tgt)
    return win


def tui_chrome(cv: Canvas, active_tab: str = "Blocks", subtitle: str = "LIVE · agy-ffc4337a") -> None:
    t = cv.t
    cv.fill(0, 0, COLS, 2, t["bg"])
    cv.put(1, 0, "15:08", t["ink45"])
    cv.put(COLS - len(subtitle) - 2, 0, subtitle, t["ink45"])
    cv.put(1, 1, "Context Palace", t["ink"], bold=True)
    cv.put(16, 1, f"/  {active_tab}", t["ink45"])
    x = COLS - 36
    for tab in ["Palace", "Blocks", "Graph", "List All"]:
        on = tab == active_tab
        lbl = f" {tab} "
        cv.put(x, 1, lbl, t["bg"] if on else t["ink45"], t["ink"] if on else None, on)
        x += len(lbl) + 1


def tui_footer(cv: Canvas, keys: List[Tuple[str, str]], status: str = "") -> None:
    t = cv.t
    cv.fill(0, ROWS - 1, COLS, 1, t["bg"])
    x = 1
    for k, d in keys:
        kstr = f"[{k}]"
        cv.put(x, ROWS - 1, kstr, t["ink"], bold=True)
        cv.put(x + len(kstr) + 1, ROWS - 1, d, t["ink45"])
        x += len(kstr) + len(d) + 3
    if status:
        cv.put(x + 1, ROWS - 1, "| " + status[: COLS - x - 4], t["ok"], bold=True)


def draw_tui_bg(cv: Canvas) -> None:
    t = cv.t
    cv.box(1, 3, 120, 44, t["ink45"], "round", "UNIVERSAL CONTEXT · 28 blocks", "newest on top")
    cv.box(123, 3, 76, 44, t["ink45"], "round", "CONTEXT WINDOWS · strata & drop targets", "[v] read")
    cv.box(1, 47, 198, 5, t["ink45"], "round", "SELECTED", "")


def draw_xray_shell(
    ov: Canvas,
    active_layer: int,
    status_badge: str = "30/132 ● tracked",
    view_mode: str = "PILLS",
) -> Tuple[int, int, int, int, int, int]:
    """Draw shared 3-column X-Ray modal frame: Strata Rail (30) | Pill Wall (96) | Pill Reader (60)."""
    t = ov.t
    mx, my, mw, mh = 6, 3, 188, 46
    ov.box(mx, my, mw, mh, t["ok"], "round", "SESSION CONTEXT X-RAY · agy-ffc4337a (gemini-4-hydrogen) · BLOCKIFIED", "w mode · f filter · esc close", bg=t["bg"])

    # Header bar (2 rows)
    ov.put(mx + 3, my + 2, f"567.1K / 1.0M tok (56.7%)  ·  {status_badge}", t["ink"], bold=True)
    # Mode toggle pills at top-right
    mode_on = view_mode == "PILLS"
    ov.put(mx + mw - 38, my + 2, " [w] PILLS ", t["bg"] if mode_on else t["ink45"], t["ok"] if mode_on else None, mode_on)
    ov.put(mx + mw - 26, my + 2, " RAW ", t["bg"] if not mode_on else t["ink45"], t["ink"] if not mode_on else None, not mode_on)
    ov.put(mx + mw - 19, my + 2, " [f] ALL ● ○ ", t["ink45"], t["panel"])

    # Segmented strata bar
    ov.fill(mx + 3, my + 3, 98, 1, t["cat"]["fact"][0])
    ov.put(mx + 4, my + 3, " Turns 543.4K (54%) ", t["cat"]["fact"][1], t["cat"]["fact"][0], True)
    ov.fill(mx + 102, my + 3, 14, 1, t["cat"]["idea"][0])
    ov.put(mx + 103, my + 3, " Rules 17K ", t["cat"]["idea"][1], t["cat"]["idea"][0], True)
    ov.fill(mx + 117, my + 3, 10, 1, t["cat"]["decision"][0])
    ov.put(mx + 118, my + 3, " CP 6K ", t["cat"]["decision"][1], t["cat"]["decision"][0], True)
    ov.fill(mx + 128, my + 3, 8, 1, t["cat"]["belief"][0])
    ov.put(mx + 129, my + 3, " Cap ", t["cat"]["belief"][1], t["cat"]["belief"][0], True)
    ov.fill(mx + 137, my + 3, 47, 1, t["ink16"])
    ov.put(mx + 139, my + 3, " Free: 432.9K (80% ->)", t["ink45"], t["ink16"])
    ov.rule(mx + 1, my + 5, mw - 2)

    # Vertical dividers: col1=32, col2=94, col3=60
    div1 = mx + 33
    div2 = div1 + 95
    for yy in range(my + 6, my + mh - 3):
        ov.put(div1, yy, "│", t["ink16"])
        ov.put(div2, yy, "│", t["ink16"])

    # Left Strata Rail
    ov.put(mx + 3, my + 6, "STRATA (↑↓ / 1-5)", t["ink45"], bold=True)
    layers = [
        ("1 Capsule", "1.6K · 21p · 21●", "belief"),
        ("2 Checkpoint", "6.0K · 18p ·  3●", "decision"),
        ("3 Rules", "17.1K · 14p ·  2●", "fact"),
        ("4 Files", "703t · 39p ·  0●", "idea"),
        ("5 Turns", "543K · 40p ·  4●", "belief"),
    ]
    ry = my + 8
    for idx, (lbl, sub, cat) in enumerate(layers, start=1):
        sel = idx == active_layer
        if sel:
            ov.fill(mx + 2, ry, 30, 3, t["panel"])
            ov.put(mx + 2, ry, "▌", t["ok"], bold=True)
            ov.put(mx + 2, ry + 1, "▌", t["ok"], bold=True)
        ov.put(mx + 4, ry, lbl, t["ok"] if sel else t["ink"], bold=True)
        ov.put(mx + 4, ry + 1, "  " + sub, t["cat"][cat][4] if sel else t["ink45"])
        ry += 4

    ov.rule(mx + 2, ry + 1, 30)
    ov.put(mx + 3, ry + 2, "LEGEND", t["ink45"], bold=True)
    ov.put(mx + 3, ry + 4, "● solid = tracked block", t["ok"])
    ov.put(mx + 3, ry + 5, "○ tint  = in-window", t["ink45"])
    ov.put(mx + 3, ry + 7, "◆ belief  ✦ idea", t["ink45"])
    ov.put(mx + 3, ry + 8, "▲ decisn  ■ fact  ✕ err", t["ink45"])

    ov.rule(mx + 1, my + mh - 3, mw - 2)
    return mx, my, mw, mh, div1, div2


def tui_screen_t1() -> Canvas:
    """T1: Checkpoint Spatial Pill Wall + Click-to-Read Pill Inspector (dark)."""
    cv = Canvas("dark")
    tui_chrome(cv, "Blocks")
    draw_tui_bg(cv)
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh, div1, div2 = draw_xray_shell(ov, active_layer=2)

    # Center Pill Wall (x = div1+2 .. div2-2 => 91 cols)
    px = div1 + 2
    ov.put(px, my + 6, "CHECKPOINT #491 · 18 KNOWLEDGE PILLS (click or ←↑↓→ to read)", t["ok"], bold=True)
    ov.rule(px, my + 7, 91)

    ov.put(px, my + 8, "RESUMPTION FRAME & USER REQUESTS (3)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 10, 30, "idea", "Compaction Resumption Frame", "idea · 38t · L0-L2", tracked=False, selected=True)
    ov.pill_brick(px + 31, my + 10, 30, "idea", "Req #1: Cmd-K Ripout", "idea · 118t · req#1", tracked=True)
    ov.pill_brick(px + 62, my + 10, 29, "idea", "Req #2: Swarm Plan", "idea · 28t · req#2", tracked=False)

    ov.put(px, my + 14, "TASK OVERVIEW & COMPLETED FIXES (6)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 16, 30, "decision", "Rip Out Car/iOS Mockups", "decision · 45t · done", tracked=True)
    ov.pill_brick(px + 31, my + 16, 30, "decision", "Discord Room Roster", "decision · 62t · done", tracked=False)
    ov.pill_brick(px + 62, my + 16, 29, "fact", "Fix copilot_ui JSON", "fact · 52t · audit", tracked=True)
    ov.pill_brick(px, my + 19, 30, "fact", "Fix mesh_os_ui Bar", "fact · 48t · audit", tracked=False)
    ov.pill_brick(px + 31, my + 19, 30, "fact", "Fix tincan_brew CLI", "fact · 41t · audit", tracked=False)
    ov.pill_brick(px + 62, my + 19, 29, "decision", "Ad Credits Home", "decision · 54t · scope", tracked=False)

    ov.put(px, my + 23, "KEY FINDINGS, CONFLICTS & CONSTRAINTS (5)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 25, 30, "conflict", "pytest Bare Hang 27871", "conflict · 64t · find", tracked=True)
    ov.pill_brick(px + 31, my + 25, 30, "conflict", "Rust Test Xcode SDK", "conflict · 58t · find", tracked=False)
    ov.pill_brick(px + 62, my + 25, 29, "belief", "No Re-Open Read Files", "belief · 41t · pin", tracked=True)
    ov.pill_brick(px, my + 28, 45, "belief", "Edit Directly From Code Map", "belief · 37t · constraint #4", tracked=False)
    ov.pill_brick(px + 46, my + 28, 45, "belief", "Read <=100 Lines Only If Err", "belief · 34t · constraint #5", tracked=False)

    ov.put(px, my + 32, "NEXT STEPS & CODE MAP SNAPSHOTS (4)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 34, 30, "idea", "Next 1: node --check", "idea · 44t · step #1", tracked=False)
    ov.pill_brick(px + 31, my + 34, 30, "idea", "Next 2: 53-File Test", "idea · 56t · step #2", tracked=False)
    ov.pill_brick(px + 62, my + 34, 29, "idea", "Next 3: Summary Div", "idea · 34t · step #3", tracked=False)
    ov.pill_brick(px, my + 37, 45, "fact", "Code Map: 5 UI Modules", "fact · 410t · §4 map", tracked=False)
    ov.pill_brick(px + 46, my + 37, 45, "fact", "Files Read: 14 Paths", "fact · 320t · §3 read", tracked=False)

    # Right Pill Inspector (x = div2+2 .. mx+mw-2 => 57 cols)
    rx = div2 + 2
    ov.put(rx, my + 6, "✦ Compaction Resumption Frame", t["cat"]["idea"][4], bold=True)
    ov.put(rx + 42, my + 6, "○ EPHEMERAL", t["cat"]["decision"][4], bold=True)
    ov.put(rx, my + 7, "idea · ~38 tok · Checkpoint #491 (L0-L2)", t["ink45"])
    ov.rule(rx, my + 8, 56)

    ov.put(rx, my + 10, "WHAT THIS PILL IS", t["ink45"], bold=True)
    for i, ln in enumerate([
        "Harness compaction framing directive explaining",
        "prior turns were truncated and telling the model",
        "to resume using the structured summary below.",
    ]):
        ov.put(rx, my + 11 + i, ln, t["ink"])

    ov.rule(rx, my + 15, 56, dashed=True)
    ov.put(rx, my + 16, "EXACT CONTENT", t["cat"]["idea"][4], bold=True)
    for i, ln in enumerate([
        "“You are continuing work on the task described",
        "above, but you have lost access to the full",
        "conversation history, and need to resume work",
        "efficiently using the progress summary below:”",
    ]):
        ov.put(rx, my + 17 + i, ln, t["ink"], bold=(i == 0))

    ov.rule(rx, my + 22, 56, dashed=True)
    ov.put(rx, my + 23, "PROVENANCE & TRACKING", t["ink45"], bold=True)
    ov.put(rx, my + 24, "origin: antigravity_checkpoint · step 491", t["ink45"])
    ov.put(rx, my + 25, "slug:   compaction_resumption_frame", t["ok"])
    ov.put(rx, my + 26, "kind:   [t] ◆ Belief  ✦ IDEA  ▲ Dec  ■ Fact", t["ink"])

    ov.fill(rx, my + 29, 54, 3, t["ok"])
    ov.put(rx + 6, my + 30, "[space] TRACK PILL AS LAKE BLOCK (○ → ●)", t["bg"], t["ok"], True)
    ov.fill(rx, my + 33, 54, 1, t["panel"])
    ov.put(rx + 2, my + 33, "[p] Track & Pin to Capsule    [b] Track All 18", t["ink"], t["panel"], True)

    ov.put(mx + 3, my + mh - 2, "[1-5] Strata  [←↑↓→] Pill  [space] Track as Block  [p] Pin  [w] Raw .md  [esc] Close", t["ink45"])
    tui_footer(cv, [("←↑↓→", "Select Pill"), ("space", "Track Block"), ("p", "Pin"), ("w", "Raw"), ("esc", "Back")])
    return cv


def tui_screen_t2() -> Canvas:
    """T2: Rules & Hooks Stratum Pillified (Sage Light)."""
    cv = Canvas("light")
    tui_chrome(cv, "Blocks")
    draw_tui_bg(cv)
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh, div1, div2 = draw_xray_shell(ov, active_layer=3, status_badge="14 rule pills · 17.1K")

    px = div1 + 2
    ov.put(px, my + 6, "RULES & HOOKS · 14 KNOWLEDGE PILLS (sections extracted from AGENTS/GEMINI/CLAUDE.md)", t["ok"], bold=True)
    ov.rule(px, my + 7, 91)

    ov.put(px, my + 8, "~/AGENTS.md & ~/GEMINI.md (WORKSPACE ROOT · 304 TOK)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 10, 29, "belief", "FAU Z-Number Z23961745", "belief · 28t · pin", tracked=True, selected=True)
    ov.pill_brick(px + 30, my + 10, 30, "belief", "Summary-Only Protocol", "belief · 54t · pin", tracked=True)
    ov.pill_brick(px + 61, my + 10, 30, "decision", "Emerald Summary Div", "decision · 48t · pin", tracked=True)

    ov.put(px, my + 14, "~/.gemini/config/plugins/context-palace/rules/AGENTS.md (102 TOK)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 16, 45, "belief", "Context Lake Path & MCP", "belief · 58t · plugin", tracked=True)
    ov.pill_brick(px + 46, my + 16, 45, "fact", "Palace Tool Call Matrix", "fact · 44t · plugin", tracked=False)

    ov.put(px, my + 20, "~/.claude/CLAUDE.md · LARGE FILE DECOMPOSED BY SECTION (16.8K TOK)", t["warn"], bold=True)
    ov.pill_brick(px, my + 22, 30, "fact", "ArtCraft 15-App Grid", "fact · 4.2K · §1", tracked=False)
    ov.pill_brick(px + 31, my + 22, 30, "fact", "Vercel Deploy Matrix", "fact · 3.1K · §2", tracked=False)
    ov.pill_brick(px + 62, my + 22, 29, "fact", "Railway Service Rules", "fact · 2.4K · §3", tracked=False)
    ov.pill_brick(px, my + 25, 30, "belief", "OpSec Isolation Policy", "belief · 2.9K · §4", tracked=False)
    ov.pill_brick(px + 31, my + 25, 30, "fact", "Mobile Safari Triage", "fact · 2.1K · §5", tracked=False)
    ov.pill_brick(px + 62, my + 25, 29, "conflict", "16.8K Rule Overhead!", "conflict · bloat", tracked=False)

    ov.put(px, my + 29, "LIVE HOOK ATTACHMENTS (3)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 31, 30, "idea", "PostInvocation Delta", "hook · 140t · agy", tracked=False)
    ov.pill_brick(px + 31, my + 31, 30, "idea", "Sidecar Capsule Sync", "hook · 180t · agy", tracked=True)
    ov.pill_brick(px + 62, my + 31, 29, "fact", "Session Env Metadata", "hook · 64t · ctx", tracked=False)

    rx = div2 + 2
    ov.put(rx, my + 6, "◆ FAU Z-Number Z23961745", t["cat"]["belief"][4], bold=True)
    ov.put(rx + 42, my + 6, "● LAKE BLOCK", t["ok"], bold=True)
    ov.put(rx, my + 7, "belief · ~28 tok · ~/AGENTS.md (L4-L6)", t["ink45"])
    ov.rule(rx, my + 8, 56)

    ov.put(rx, my + 10, "WHAT THIS PILL IS", t["ink45"], bold=True)
    for i, ln in enumerate([
        "Workspace rule directive binding academic ID",
        "context so graduate school deliverables always",
        "reference FAU Z-Number accurately.",
    ]):
        ov.put(rx, my + 11 + i, ln, t["ink"])

    ov.rule(rx, my + 15, 56, dashed=True)
    ov.put(rx, my + 16, "EXACT RULE SECTION", t["cat"]["belief"][4], bold=True)
    for i, ln in enumerate([
        "## Academic Information",
        "- Institution: Florida Atlantic University (FAU)",
        "- FAU Z-Number (Student ID): Z23961745",
    ]):
        ov.put(rx, my + 17 + i, ln, t["ink"])

    ov.rule(rx, my + 21, 56, dashed=True)
    ov.put(rx, my + 22, "TRACKED BLOCK LINK", t["ink45"], bold=True)
    ov.put(rx, my + 23, "node_id:  c81a4e90 (● pinned in capsule)", t["ok"])
    ov.put(rx, my + 24, "scope:    workspace -> ~/AGENTS.md", t["ink45"])

    ov.fill(rx, my + 28, 54, 3, t["panel"])
    ov.put(rx + 7, my + 29, "[o] OPEN BLOCK DETAIL   [p] UNPIN", t["ink"], t["panel"], True)

    ov.put(mx + 3, my + mh - 2, "[1-5] Strata  [←↑↓→] Pill  [space] Track  [o] Open BlockDetail  [w] Raw Rule  [esc] Close", t["ink45"])
    tui_footer(cv, [("←↑↓→", "Select Pill"), ("o", "Open Block"), ("p", "Pin"), ("w", "Raw"), ("esc", "Back")])
    return cv


def tui_screen_t3() -> Canvas:
    """T3: Files/Tools & Live Turns Pillified (dark)."""
    cv = Canvas("dark")
    tui_chrome(cv, "Blocks")
    draw_tui_bg(cv)
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh, div1, div2 = draw_xray_shell(ov, active_layer=4, status_badge="39 files/tools · 40 turns")

    px = div1 + 2
    ov.put(px, my + 6, "FILES & TOOLS (39 PILLS)  ·  press [5] for Live Turns (40 pills)", t["ok"], bold=True)
    ov.rule(px, my + 7, 91)

    ov.put(px, my + 8, "HOT FILES TOUCHED IN WINDOW (30)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 10, 30, "fact", "mesh_os_ui.py", "91× · ui · 0●", tracked=False, selected=True)
    ov.pill_brick(px + 31, my + 10, 30, "fact", "copilot_ui.py", "27× · ui · 1●", tracked=True)
    ov.pill_brick(px + 62, my + 10, 29, "fact", "workstation_ui.py", "26× · ui", tracked=False)
    ov.pill_brick(px, my + 13, 30, "fact", "server.py", "26× · api", tracked=False)
    ov.pill_brick(px + 31, my + 13, 30, "fact", "arena_duel_ui.py", "24× · ui", tracked=False)
    ov.pill_brick(px + 62, my + 13, 29, "fact", "tincan_brew.py", "18× · cli", tracked=False)

    ov.put(px, my + 17, "TOOLS INVOKED IN TRAJECTORY (9)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 19, 30, "idea", "read_file (317×)", "42% of calls", tracked=False)
    ov.pill_brick(px + 31, my + 19, 30, "idea", "call_mcp_tool (126×)", "17% of calls", tracked=False)
    ov.pill_brick(px + 62, my + 19, 29, "decision", "run_command (106×)", "14% of calls", tracked=False)
    ov.pill_brick(px, my + 22, 30, "decision", "edit_file (96×)", "13% of calls", tracked=False)

    ov.put(px, my + 26, "PREVIEW: LAYER [5] LIVE TURNS PILLIFIED (40 TURNS)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 28, 30, "idea", "T612 YOU: Window X-Ray", "user · 1● blk", tracked=True)
    ov.pill_brick(px + 31, my + 28, 30, "fact", "T613 ASST: Added X-Ray", "asst · 1.2K", tracked=False)
    ov.pill_brick(px + 62, my + 28, 29, "decision", "T618 ASST: 18/18 Green", "asst · test", tracked=True)
    ov.pill_brick(px, my + 31, 45, "conflict", "T621 ASST: Bare pytest Hang PID", "asst · 310t · conflict", tracked=False)
    ov.pill_brick(px + 46, my + 31, 45, "idea", "T628 YOU: Blockify Session X-Ray", "user · 112t · active", tracked=False)

    rx = div2 + 2
    ov.put(rx, my + 6, "■ mesh_os_ui.py", t["cat"]["fact"][4], bold=True)
    ov.put(rx + 42, my + 6, "○ EPHEMERAL", t["cat"]["decision"][4], bold=True)
    ov.put(rx, my + 7, "file pill · 91× references · UI surface", t["ink45"])
    ov.rule(rx, my + 8, 56)

    ov.put(rx, my + 10, "WHAT THIS PILL IS", t["ink45"], bold=True)
    for i, ln in enumerate([
        "Most heavily referenced source file in this",
        "session window (91 tool call arguments across",
        "read_file & edit_file).",
    ]):
        ov.put(rx, my + 11 + i, ln, t["ink"])

    ov.rule(rx, my + 15, 56, dashed=True)
    ov.put(rx, my + 16, "FULL PATH & RELATED TURNS", t["cat"]["fact"][4], bold=True)
    ov.put(rx, my + 17, "~/dev/iot-federated-agent-memory/", t["ink"])
    ov.put(rx, my + 18, "  iot_federated_agent_memory/mesh_os_ui.py", t["ink"], bold=True)
    ov.put(rx, my + 20, "last touched: CP #491 fix #2 (#termHarnessBar)", t["ink45"])

    ov.fill(rx, my + 29, 54, 3, t["ok"])
    ov.put(rx + 6, my + 30, "[space] TRACK FILE ROLE AS LAKE BLOCK", t["bg"], t["ok"], True)
    ov.fill(rx, my + 33, 54, 1, t["panel"])
    ov.put(rx + 4, my + 33, "[⏎] Jump to Turn Log    [p] Track & Pin", t["ink"], t["panel"], True)

    ov.put(mx + 3, my + mh - 2, "[1-5] Strata  [←↑↓→] Pill  [space] Track as Block  [⏎] Open Chat Turn  [esc] Close", t["ink45"])
    tui_footer(cv, [("←↑↓→", "Select Pill"), ("space", "Track Block"), ("⏎", "Open Chat"), ("esc", "Back")])
    return cv


def tui_screen_t4() -> Canvas:
    """T4: Track-as-Block Promotion Lifecycle (○ -> ●) in Sage Light."""
    cv = Canvas("light")
    tui_chrome(cv, "Blocks")
    draw_tui_bg(cv)
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh, div1, div2 = draw_xray_shell(ov, active_layer=2, status_badge="31/132 ● (+1 tracked!)")

    px = div1 + 2
    ov.put(px, my + 6, "CHECKPOINT #491 · 18 KNOWLEDGE PILLS (compaction_resumption_frame promoted!)", t["ok"], bold=True)
    ov.rule(px, my + 7, 91)

    ov.put(px, my + 8, "RESUMPTION FRAME & USER REQUESTS (3)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 10, 30, "idea", "Compaction Resumption Frame", "idea · 38t · ● LAKE", tracked=True, selected=True)
    ov.pill_brick(px + 31, my + 10, 30, "idea", "Req #1: Cmd-K Ripout", "idea · 118t · ● LAKE", tracked=True)
    ov.pill_brick(px + 62, my + 10, 29, "idea", "Req #2: Swarm Plan", "idea · 28t · ○", tracked=False)

    ov.put(px, my + 14, "TASK OVERVIEW & COMPLETED FIXES (6)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 16, 30, "decision", "Rip Out Car/iOS Mockups", "decision · 45t · ● LAKE", tracked=True)
    ov.pill_brick(px + 31, my + 16, 30, "decision", "Discord Room Roster", "decision · 62t · ○", tracked=False)
    ov.pill_brick(px + 62, my + 16, 29, "fact", "Fix copilot_ui JSON", "fact · 52t · ● LAKE", tracked=True)

    # Toast banner inside pill pane showing live write to SQLite Lake
    ov.box(px, my + 22, 91, 6, t["ok"], "heavy", "✓ TRACKED AS LAKE BLOCK", bg=t["panel"])
    ov.put(px + 2, my + 24, "Created ConceptNode `compaction_resumption_frame` (node_id=a83f12c9, cat=task)", t["ink"], bold=True)
    ov.put(px + 2, my + 25, "Provenance: xray_checkpoint · source_agent=agy-ffc4337a · confidence=0.90", t["ink45"])

    rx = div2 + 2
    ov.put(rx, my + 6, "✦ compaction_resumption_frame", t["cat"]["idea"][4], bold=True)
    ov.put(rx + 42, my + 6, "● TRACKED", t["ok"], bold=True)
    ov.put(rx, my + 7, "idea · ~38 tok · node #a83f12c9 · rev #1", t["ink45"])
    ov.rule(rx, my + 8, 56)

    ov.put(rx, my + 10, "LAKE RECORD CREATED", t["ok"], bold=True)
    for i, ln in enumerate([
        "This X-Ray pill is now persisted in Context",
        "Lake SQLite WAL and visible on the Blocks",
        "Brick Wall for cross-window drag & drop.",
    ]):
        ov.put(rx, my + 11 + i, ln, t["ink"])

    ov.rule(rx, my + 15, 56, dashed=True)
    ov.put(rx, my + 16, "EXACT VALUE STORED", t["ink45"], bold=True)
    for i, ln in enumerate([
        "“You are continuing work on the task described",
        "above, but you have lost access to the full",
        "conversation history, and need to resume work",
        "efficiently using the progress summary below:”",
    ]):
        ov.put(rx, my + 17 + i, ln, t["ink"])

    ov.fill(rx, my + 29, 54, 3, t["ok"])
    ov.put(rx + 6, my + 30, "[o] OPEN IN BLOCK DETAIL   [p] PIN CAPSULE", t["bg"], t["ok"], True)

    ov.put(mx + 3, my + mh - 2, "[1-5] Strata  [←↑↓→] Pill  [o] Open BlockDetail  [p] Pin to Capsule  [esc] Close", t["ink45"])
    tui_footer(cv, [("o", "Open BlockDetail"), ("p", "Pin"), ("←↑↓→", "Select Pill"), ("esc", "Back")], status="Tracked compaction_resumption_frame -> Lake")
    return cv


def tui_screen_t5() -> Canvas:
    """T5: Palace Capsule Stratum Pillified (dark)."""
    cv = Canvas("dark")
    tui_chrome(cv, "Blocks")
    draw_tui_bg(cv)
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh, div1, div2 = draw_xray_shell(ov, active_layer=1, status_badge="21 capsule pills · 1.6K")

    px = div1 + 2
    ov.put(px, my + 6, "CAPSULE · 21 PILLS (injected blocks & sidecar facts — [r] toggle full/sum)", t["ok"], bold=True)
    ov.rule(px, my + 7, 91)

    ov.put(px, my + 8, "WINDOW CAPSULE BLOCKS (12 · FULL vs ≈SUM FIDELITY)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 10, 30, "belief", "inside_context_loaded_windows", "full · 56t · pin", tracked=True, selected=True)
    ov.pill_brick(px + 31, my + 10, 30, "belief", "compackt_inject_mocked_resps", "≈sum · 31t · pin", tracked=True)
    ov.pill_brick(px + 62, my + 10, 29, "idea", "plug_context_management", "full · 68t · pin", tracked=True)
    ov.pill_brick(px, my + 13, 30, "decision", "dark_mode_clickable_manageable", "full · 94t · pin", tracked=True)
    ov.pill_brick(px + 31, my + 13, 30, "conflict", "capsule <= 4K bloat guard", "sidecar · 42t", tracked=True)
    ov.pill_brick(px + 62, my + 13, 29, "fact", "tincan_wire_mesh", "full · 74t · act", tracked=True)

    ov.put(px, my + 17, "SIDECAR MARKDOWN & SESSION DELTAS (9)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 19, 30, "belief", "sqlite_wal_bitemporal", "sidecar · 51t · pin", tracked=True)
    ov.pill_brick(px + 31, my + 19, 30, "fact", "session_metadata_preserve", "sidecar · 39t", tracked=True)
    ov.pill_brick(px + 62, my + 19, 29, "idea", "xray_pill_schema", "delta · 88t · ○", tracked=False)
    ov.pill_brick(px, my + 22, 30, "fact", "preservable_session_keys", "sidecar · 62t", tracked=True)
    ov.pill_brick(px + 31, my + 22, 30, "decision", "argon_swarm_worktrees", "delta · 47t · ○", tracked=False)
    ov.pill_brick(px + 62, my + 22, 29, "fact", "figcraft_200x54_palette", "sidecar · 53t", tracked=True)

    rx = div2 + 2
    ov.put(rx, my + 6, "◆ inside_context_loaded_windows", t["cat"]["belief"][4], bold=True)
    ov.put(rx + 42, my + 6, "● PINNED", t["ok"], bold=True)
    ov.put(rx, my + 7, "belief · ~56 tok · injected full-fidelity", t["ink45"])
    ov.rule(rx, my + 8, 56)

    ov.put(rx, my + 10, "WHAT THIS PILL IS", t["ink45"], bold=True)
    for i, ln in enumerate([
        "Pinned Capsule ConceptNode injected at window",
        "turn root so active architecture constraints",
        "survive compaction without prose bloat.",
    ]):
        ov.put(rx, my + 11 + i, ln, t["ink"])

    ov.rule(rx, my + 15, 56, dashed=True)
    ov.put(rx, my + 16, "EXACT CAPSULE BLOCK", t["cat"]["belief"][4], bold=True)
    for i, ln in enumerate([
        "value: Users can inspect and click loaded",
        "windows directly; preserve session X-ray",
        "provenance across agent hops.",
    ]):
        ov.put(rx, my + 17 + i, ln, t["ink"])

    ov.rule(rx, my + 21, 56, dashed=True)
    ov.put(rx, my + 22, "FIDELITY & LAKE SYNC", t["ink45"], bold=True)
    ov.put(rx, my + 23, "mode:   [r] FULL (56 tok) vs ≈SUMMARY (19 tok)", t["ink"])
    ov.put(rx, my + 24, "node:   f49a120b · pinned=True · rev #4", t["ok"])

    ov.fill(rx, my + 29, 54, 3, t["ok"])
    ov.put(rx + 6, my + 30, "[r] TOGGLE FULL ↔ ≈SUMMARY   [o] DETAIL", t["bg"], t["ok"], True)
    ov.fill(rx, my + 33, 54, 1, t["panel"])
    ov.put(rx + 4, my + 33, "[p] Unpin Capsule    [space] New Revision", t["ink"], t["panel"], True)

    ov.put(mx + 3, my + mh - 2, "[1-5] Strata  [←↑↓→] Pill  [r] Toggle Full/Sum  [o] BlockDetail  [p] Pin  [esc] Close", t["ink45"])
    tui_footer(cv, [("←↑↓→", "Select Pill"), ("r", "Fidelity"), ("o", "BlockDetail"), ("p", "Pin"), ("esc", "Back")])
    return cv


def tui_screen_t6() -> Canvas:
    """T6: Live Chat Turns Chronological Topic Pill Wall (Sage Light)."""
    cv = Canvas("light")
    tui_chrome(cv, "Blocks")
    draw_tui_bg(cv)
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh, div1, div2 = draw_xray_shell(ov, active_layer=5, status_badge="40 turn pills · 543.4K")

    px = div1 + 2
    ov.put(px, my + 6, "LIVE CHAT TURNS · 40 TOPIC PILLS (543.4K tok · [⏎] jump to turn in chat)", t["ok"], bold=True)
    ov.rule(px, my + 7, 91)

    ov.put(px, my + 8, "ACTIVE SESSION WINDOW TURNS (6 RECENT)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 10, 30, "idea", "T612 YOU: Window X-Ray", "user · 140t · 1●", tracked=True, selected=True)
    ov.pill_brick(px + 31, my + 10, 30, "fact", "T613 ASST: Added X-Ray", "asst · 1.2K · ○", tracked=False)
    ov.pill_brick(px + 62, my + 10, 29, "decision", "T618 ASST: 18/18 Green", "asst · 480t · test", tracked=True)
    ov.pill_brick(px, my + 13, 30, "conflict", "T621 ASST: Bare pytest Hang", "asst · 310t · err", tracked=False)
    ov.pill_brick(px + 31, my + 13, 30, "idea", "T625 YOU: Add Pill Wall", "user · 96t · ○", tracked=False)
    ov.pill_brick(px + 62, my + 13, 29, "idea", "T628 YOU: Blockify X-Ray", "user · 112t · act", tracked=True)

    ov.put(px, my + 17, "EARLIER TRANSCRIPT TURNS & CHECKPOINTS (34)", t["ink45"], bold=True)
    ov.pill_brick(px, my + 19, 45, "idea", "T491 SYS: Compaction Summary Generated", "compaction · 6.0K tok · 18 child pills", tracked=False)
    ov.pill_brick(px + 46, my + 19, 45, "idea", "T510 YOU: Deep Research TUI vs GUI", "user · 185t · web + repo research", tracked=True)
    ov.pill_brick(px, my + 22, 45, "decision", "T542 ASST: FigCraft v5 Master Boards", "asst · 2.1K · gen_v5_xray_blocks.py", tracked=True)
    ov.pill_brick(px + 46, my + 22, 45, "decision", "T588 YOU: Argon Orchestrator Swarm Plan", "user · 220t · 4 isolated worktrees", tracked=False)

    rx = div2 + 2
    ov.put(rx, my + 6, "✦ T612 YOU: Window X-Ray", t["cat"]["idea"][4], bold=True)
    ov.put(rx + 42, my + 6, "● 1 BLOCK", t["ok"], bold=True)
    ov.put(rx, my + 7, "user turn · ~140 tok · turn_id=612", t["ink45"])
    ov.rule(rx, my + 8, 56)

    ov.put(rx, my + 10, "WHAT THIS PILL IS", t["ink45"], bold=True)
    for i, ln in enumerate([
        "User message compacted to 3-5 word topic",
        "pill; extracted 1 ConceptNode linked back to",
        "original transcript turn T612.",
    ]):
        ov.put(rx, my + 11 + i, ln, t["ink"])

    ov.rule(rx, my + 15, 56, dashed=True)
    ov.put(rx, my + 16, "SCRUBBED TURN EXCERPT", t["cat"]["idea"][4], bold=True)
    for i, ln in enumerate([
        "“can we look inside and see what context is",
        "loaded on the windows? inspect rules, files,",
        "checkpoints and turns directly in blocks?”",
    ]):
        ov.put(rx, my + 17 + i, ln, t["ink"], bold=(i == 0))

    ov.rule(rx, my + 21, 56, dashed=True)
    ov.put(rx, my + 22, "EXTRACTED & LINKED", t["ink45"], bold=True)
    ov.put(rx, my + 23, "linked: window_xray (● tracked in Lake)", t["ok"])
    ov.put(rx, my + 24, "source: agy-ffc4337a · ts=15:02:14", t["ink45"])

    ov.fill(rx, my + 29, 54, 3, t["ok"])
    ov.put(rx + 8, my + 30, "[⏎] OPEN TURN T612 IN SESSION CHAT", t["bg"], t["ok"], True)
    ov.fill(rx, my + 33, 54, 1, t["panel"])
    ov.put(rx + 3, my + 33, "[space] Track Turn Pill    [w] View Raw Turn", t["ink"], t["panel"], True)

    ov.put(mx + 3, my + mh - 2, "[1-5] Strata  [←↑↓→] Pill  [⏎] Open Chat  [space] Track  [w] Raw Turn  [esc] Close", t["ink45"])
    tui_footer(cv, [("←↑↓→", "Select Turn"), ("⏎", "Open Chat"), ("space", "Track Block"), ("w", "Raw"), ("esc", "Back")])
    return cv


def _populate_tui_page(page_id: int) -> None:
    tui_screens = [
        ("T1 · Blockified Checkpoint Pill Wall (dark)", tui_screen_t1(), "Context Palace — [v] X-Ray Blocks · Checkpoint #491"),
        ("T2 · Rules & Hooks Stratum Pillified (light)", tui_screen_t2(), "Context Palace — [v] X-Ray Blocks · Rules & Hooks"),
        ("T3 · Files/Tools & Live Turns Pillified (dark)", tui_screen_t3(), "Context Palace — [v] X-Ray Blocks · Files & Turns"),
        ("T4 · Track-as-Block Lifecycle ○ → ● (light)", tui_screen_t4(), "Context Palace — [v] X-Ray Blocks · Tracked in Lake"),
        ("T5 · Palace Capsule Fidelity Pill Wall (dark)", tui_screen_t5(), "Context Palace — [v] X-Ray Blocks · Palace Capsule"),
        ("T6 · Live Chat Turns Topic Pill Wall (light)", tui_screen_t6(), "Context Palace — [v] X-Ray Blocks · Live Chat Turns"),
    ]
    gw, gh = COLS * CW + 28 + 120, ROWS * CH + 58 + 140
    for idx, (label, cv, chrome_title) in enumerate(tui_screens):
        gx, gy = (idx % 3) * gw, (idx // 3) * gh
        n_text(page_id, label, gx, gy - 44, color="#1C1C1C", bold=True, size=22, lh=28, family="Inter")
        emit_terminal_window(cv, page_id, label, gx, gy, chrome_title)


def _new_page_node(page_id: int, name: str, bg_hex: str, proto_hex: str) -> None:
    nodes[page_id] = {
        "id": page_id,
        "name": name,
        "type": "page",
        "background": rgba(bg_hex),
        "flows": [],
        "prototype": {"device": "None", "background": rgba(proto_hex), "rotation": "portrait"},
        "guides": [],
        "children": [],
        "width": 0.0,
        "height": 0.0,
    }


def _write_figcraft(path: str, name: str, page_ids: List[int], current_page: int) -> None:
    doc = {
        "format": "figcraft",
        "version": 1,
        "imageIndex": [],
        "name": name,
        "pages": page_ids,
        "nodes": {str(k): v for k, v in nodes.items()},
        "next_id": _next[0],
        "styles": [],
        "variables": {"collections": [], "variables": []},
        "current_page": current_page,
        "document_colors": [],
        "comments": [],
    }
    os.makedirs(HERE, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("document.json", json.dumps(doc))
    print(f"WROTE {path} ({len(nodes)} nodes)")


def build_document() -> None:
    # 1. Master 2-page GUI + TUI .figcraft
    nodes.clear()
    _next[0] = 1
    page1_id = alloc_id()
    page2_id = alloc_id()
    _new_page_node(page1_id, "Page 1 · Visual Architecture (GUI)", "#04060A", "#04060A")
    _new_page_node(page2_id, "Page 2 · Terminal TUI (200x54)", "#CFD6CD", "#1E1E1E")
    build_g1(page1_id, 0.0, 0.0)
    build_g2(page1_id, 1560.0, 0.0)
    _populate_tui_page(page2_id)
    _write_figcraft(
        OUT,
        "Context Palace v5 — Blockified Session X-Ray (Knowledge Pills)",
        [page1_id, page2_id],
        page1_id,
    )

    # 2. Standalone Terminal TUI .figcraft (all 6 200x54 TUI screens on Page 1)
    nodes.clear()
    _next[0] = 1
    tui_page_id = alloc_id()
    _new_page_node(tui_page_id, "Terminal TUI · 200x54 (T1-T6)", "#CFD6CD", "#1E1E1E")
    _populate_tui_page(tui_page_id)
    _write_figcraft(
        OUT_TUI,
        "Context Palace v5 — Blockified Session X-Ray (Terminal TUI 200x54)",
        [tui_page_id],
        tui_page_id,
    )


if __name__ == "__main__":
    build_document()
