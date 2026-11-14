"""Generate Context Palace v4 — Session Context Reader & X-Ray Workflow in FigCraft.

Produces a 2-page `.figcraft` design system at `designs/v4/context_palace_v4_session_reader.figcraft`:
- Page 1 (`Visual Workflow · GUI Boards`): 3 high-resolution 1440×900 visual product screens
  in the Context Palace dark slate/emerald language (`G1` Window Strata Wells, `G2` Session
  Context X-Ray Drawer, `G3` Live Trajectory & Cross-Window Transplant).
- Page 2 (`Terminal TUI · 200×54 Textual`): 4 pixel-accurate 200×54 Menlo terminal screens in
  Sage Light (`#e8efe6`) and Obsidian Mint Dark (`#0d1210`) matching `designs/v3/context_palace_v3_tui_blocks`.

Run:
    python3 designs/v4/gen_v4_session_reader.py
"""
from __future__ import annotations

import json
import math
import os
import zipfile
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "context_palace_v4_session_reader.figcraft")

CW, CH = 8.0, 17.0
FS = CW / 0.6021
COLS, ROWS = 200, 54

# ------------------------------------------------------------------ palettes
THEMES: Dict[str, Dict[str, Any]] = {
    "light": {
        "bg": "#e8efe6",
        "ink": "#1c1c1c",
        "ink45": "#646964",  # darkened slightly for crisp >= 4.5:1 WCAG contrast on #e8efe6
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

# GUI Palette (matching context_palace_v3_blocks / Obsidian Mint accents)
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
G_BLUE = "#38BDF8"
G_TEAL = "#2DD4BF"
G_AMBER = "#FBBF24"
G_ROSE = "#FB7185"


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
        n["stroke"] = stroke_cfg(lw)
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
    py: float = 5.0,
) -> Tuple[int, float]:
    adv = 0.6021 if family == "Menlo" else 0.56
    tw = len(label) * size * adv
    pw = round(tw + px * 2)
    ph = round(size * 1.35 + py * 2)
    box_id = n_frame(parent, f"pill:{label[:20]}", x, y, pw, ph, fill=bg, line=border, lw=1.0, r=round(ph / 2))
    n_text(box_id, label, px, py - 0.5, color=fg, bold=bold, size=size, lh=round(size * 1.35), family=family)
    return box_id, float(pw)


# ================================================================== PAGE 1: GUI VISUAL WORKFLOW
def gui_topbar(root: int, subtitle: str, badge_label: str, badge_color: str = G_MINT) -> None:
    bar = n_frame(root, "topbar", 0, 0, 1440, 64, fill=G_INK, line=G_LINE, lw=1.0)
    # 4-square Context Palace glyph
    for idx, (cx, cy, col) in enumerate([(24, 22, G_EMERALD), (35, 22, G_VIOLET), (24, 33, G_AMBER), (35, 33, G_BLUE)]):
        n_rect(bar, f"logo-{idx}", cx, cy, 9, 9, fill=col, r=2)
    n_text(bar, "Context Palace", 54, 21, G_TXT, bold=True, size=15)
    n_text(bar, f"/  {subtitle}", 174, 22, G_MUTED, bold=False, size=13)
    # Center search bar
    sbox = n_frame(bar, "search", 470, 14, 410, 36, fill=G_PANEL2, line=G_LINE2, r=8)
    n_text(sbox, "Search loaded files, checkpoints, rules, turns...", 14, 10, G_DIM, size=12)
    n_text(sbox, "⌘K", 374, 10, G_MUTED, bold=True, size=11, family="Menlo")
    # Right-aligned status pills (strictly inside 1416px right margin)
    live_label = "LIVE · agy-50cdbc87"
    pw2 = round(len(live_label) * 11 * 0.6021 + 20)
    x2 = 1416.0 - pw2
    pw1 = round(len(badge_label) * 11 * 0.56 + 22)
    x1 = x2 - 10.0 - pw1
    pill(bar, badge_label, x1, 17, badge_color, "#0D241C" if badge_color == G_MINT else "#26121A", border=badge_color, size=11, px=11)
    pill(bar, live_label, x2, 17, G_TXT, G_PANEL2, border=G_LINE2, size=11, family="Menlo")


def gui_footer(root: int, hints: List[Tuple[str, str]]) -> None:
    bar = n_frame(root, "footer", 0, 852, 1440, 48, fill=G_INK, line=G_LINE, lw=1.0)
    x = 24.0
    for k, desc in hints:
        _, pw = pill(bar, k, x, 11, G_TXT, G_PANEL2, border=G_LINE2, size=11, family="Menlo", px=8, py=4)
        n_text(bar, desc, x + pw + 6, 15, G_MUTED, size=11.5)
        x += pw + 6 + len(desc) * 6.7 + 18


def build_g1(page_id: int, ox: float, oy: float) -> None:
    """G1: Window Strata Wells & Click-to-Inspect entry ([v] Read Window)."""
    n_text(page_id, "G1 · Window Strata Wells & Entry ([v] Read Context)", ox, oy - 42, G_TXT, bold=True, size=20)
    root = n_frame(page_id, "G1 · Window Strata Wells", ox, oy, 1440, 900, fill=G_BG, r=12, clip=True, effects=g_shadow())
    gui_topbar(root, "Windows · Session Strata", "339.9K / 1.0M tok (34%)")

    # Left column: Universal Context Pool
    left = n_frame(root, "universal-lake-col", 24, 80, 444, 756, fill=G_PANEL, line=G_LINE, r=12)
    n_text(left, "UNIVERSAL CONTEXT LAKE", 20, 18, G_TXT, bold=True, size=12, ls=0.8)
    n_text(left, "28 pinned blocks · ~/.context_palace/context_lake.db", 20, 38, G_MUTED, size=11.5)

    lake_cards = [
        ("inside_context_loaded_windows", "BELIEF · 56 tok · agy-50cdbc87", G_EMERALD, "#0B241B"),
        ("compackt_inject_mocked_because", "TASK · 31 tok · agy-50cdbc87", G_BLUE, "#0C1E2E"),
        ("plug_context_management_system", "ARCH · 68 tok · claude-a6a3df79", G_VIOLET, "#1B1530"),
        ("dark_mode_clickable_manageable", "DECISION · 94 tok · operator_tui", G_AMBER, "#291D0B"),
        ("better_way_identifying_context", "ARCH · 78 tok · agy-dee1625d", G_EMERALD, "#0B241B"),
        ("reasonable_viewing_order_graph", "ARCH · 64 tok · operator_tui", G_BLUE, "#0C1E2E"),
        ("final_check_before_stop", "TASK · 88 tok · agy-50cdbc87", G_VIOLET, "#1B1530"),
    ]
    cy = 72.0
    for title, meta, fg, bg in lake_cards:
        c = n_frame(left, f"lake-{title[:16]}", 20, cy, 404, 76, fill=bg, line=fg, lw=1.0, r=8)
        n_text(c, title, 14, 14, fg, bold=True, size=12.5, family="Menlo")
        n_text(c, meta, 14, 38, G_MUTED, size=11)
        cy += 88.0

    # Bottom tip inside left col
    tip = n_frame(left, "tip-card", 20, 692, 404, 48, fill=G_PANEL2, line=G_LINE2, r=8)
    n_text(tip, "Click any well layer on the right or press [v] to open X-Ray", 14, 16, G_TXT, size=11.5)

    # Right column: Context Windows as Strata Wells
    right = n_frame(root, "windows-col", 488, 80, 928, 756, fill=G_PANEL, line=G_LINE, r=12)
    n_text(right, "LIVE CONTEXT WINDOWS — REPLACING OPAQUE 'SESSION CONTEXT'", 20, 18, G_TXT, bold=True, size=12, ls=0.8)
    n_text(right, "Hover or double-click any layer inside a window well to read its loaded artifacts & turns", 20, 38, G_MUTED, size=11.5)

    windows_spec = [
        {
            "key": "1",
            "id": "agy-50cdbc87",
            "model": "gemini-4-hydrogen · MBP:ttys001",
            "badge": "ACTIVE · 34%",
            "badge_fg": G_EMERALD,
            "badge_bg": "#0D241C",
            "border": G_MINT,
            "used": "339.9K / 1.0M tok",
            "pct": "34.0%",
            "hot": False,
            "cta": "[v] Read Window X-Ray ->",
            "strata": [
                ("FREE HEADROOM", "660.1K free before 1M cap", 140, "#0A0E16", G_DIM, G_LINE, True),
                ("LIVE CHAT TURNS", "82.3K · 628 steps (transcript.jsonl)", 76, "#0B2926", G_TEAL, G_TEAL, False),
                ("ACTIVE FILES & TOOLS", "184.0K · 30 files · 173 tool calls", 112, "#1E1635", G_VIOLET, G_VIOLET, False),
                ("CHECKPOINT #491", "6.8K · Compaction Summary", 52, "#291D0B", G_AMBER, G_AMBER, False),
                ("RULES & HOOKS", "14.2K · AGENTS.md · GEMINI.md · agy-hook", 56, "#0E2236", G_BLUE, G_BLUE, False),
                ("PALACE CAPSULE", "1.6K · 21 pinned facts · digest af766617", 50, "#0D291E", G_EMERALD, G_MINT, False),
            ],
        },
        {
            "key": "2",
            "id": "claude_code-a6a3",
            "model": "claude-opus-5-5 · over 80% line",
            "badge": "OVER 80% · 84%",
            "badge_fg": G_ROSE,
            "badge_bg": "#2B1218",
            "border": G_ROSE,
            "used": "168.4K / 200K tok",
            "pct": "84.2%",
            "hot": True,
            "cta": "[v] Inspect Bloat",
            "cta2": "[z] Compact",
            "strata": [
                ("HEADROOM LOW", "31.6K free — compact soon", 46, "#190C11", G_ROSE, G_ROSE, True),
                ("LIVE CHAT TURNS", "48.2K · 129 turns + usage", 80, "#0B2926", G_TEAL, G_TEAL, False),
                ("FILES & TOOL LOGS", "88.4K · Sabina PRs, swarm diffs, pytest", 164, "#2A1520", G_ROSE, G_ROSE, False),
                ("AWAY_SUMMARY", "7.4K · Claude compaction summary", 56, "#291D0B", G_AMBER, G_AMBER, False),
                ("CLAUDE.md + HOOKS", "21.8K · claude-mem + UserPromptSubmit", 72, "#0E2236", G_BLUE, G_BLUE, False),
                ("PALACE CAPSULE", "2.6K · plug_context_management_system", 64, "#0D291E", G_EMERALD, G_MINT, False),
            ],
        },
        {
            "key": "3",
            "id": "codex-main",
            "model": "gpt-4o · 128K window",
            "badge": "HEALTHY · 32%",
            "badge_fg": G_BLUE,
            "badge_bg": "#0D2234",
            "border": G_LINE2,
            "used": "41.3K / 128K tok",
            "pct": "32.3%",
            "hot": False,
            "cta": "[v] Read Window",
            "strata": [
                ("FREE HEADROOM", "86.7K free before 128K limit", 296, "#0A0E16", G_DIM, G_LINE, True),
                ("LIVE CHAT TURNS", "16.0K · event_msg + response_item", 64, "#0B2926", G_TEAL, G_TEAL, False),
                ("FILES READ", "19.1K · CLI & MCP schema files", 68, "#1E1635", G_VIOLET, G_VIOLET, False),
                ("SYSTEM + PALACE", "6.2K · AGENTS.md + capsule", 66, "#0D291E", G_EMERALD, G_MINT, False),
            ],
        },
    ]

    wx = 20.0
    for ws in windows_spec:
        card = n_frame(right, f"well-{ws['id']}", wx, 68, 284, 668, fill=G_INK, line=ws["border"], lw=2.0 if ws["key"] == "1" else 1.5, r=10)
        n_text(card, f"[{ws['key']}] {ws['id']}", 14, 14, G_TXT, bold=True, size=13, family="Menlo")
        n_text(card, ws["model"], 14, 34, G_MUTED, size=10.5)
        pill(card, ws["badge"], 14, 54, ws["badge_fg"], ws["badge_bg"], border=ws["badge_fg"], size=10)

        # Well container
        well_box = n_frame(card, f"strata-{ws['id']}", 12, 86, 260, 518, fill="#070A10", line=G_LINE2, r=8, clip=True)
        sy = 6.0
        for s_title, s_sub, s_h, s_bg, s_fg, s_line, is_dashed in ws["strata"]:
            if is_dashed:
                sb = n_frame(well_box, s_title, 6, sy, 248, s_h, fill=s_bg)
                n_rect(sb, "dash-box", 0, 0, 248, s_h, line=s_line, lw=1.0, r=6, dashes=[5, 4])
            else:
                sb = n_frame(well_box, s_title, 6, sy, 248, s_h, fill=s_bg, line=s_line, lw=1.0, r=6)
            n_text(sb, s_title, 10, 7, s_fg, bold=True, size=10.5, family="Menlo")
            if s_h >= 46:
                n_text(sb, s_sub, 10, 23, G_TXT if not is_dashed else G_MUTED, size=10.5, w=228)
            sy += s_h + 4.0

        # 80% threshold marker across well_box at 20% from top (opaque pill on right so text never collides)
        th_col = G_ROSE if ws["hot"] else G_AMBER
        n_rect(well_box, "80pct-line", 4, 109, 152, 2, fill=th_col, alpha=0.85)
        pill(well_box, "80% COMPACT", 160, 100, th_col, "#070A10", border=th_col, size=9.0, family="Menlo", px=7, py=2)

        # Bottom metrics & CTA
        n_text(card, ws["used"], 14, 612, G_TXT, bold=True, size=11.5, family="Menlo")
        n_text(card, ws["pct"], 224, 612, G_ROSE if ws["hot"] else G_EMERALD, bold=True, size=11.5, family="Menlo")
        cta_bg = G_MINT if ws["key"] == "1" else G_PANEL2
        cta_fg = G_INK if ws["key"] == "1" else G_TXT
        _, cta_w = pill(card, ws["cta"], 14, 634, cta_fg, cta_bg, border=G_MINT if ws["key"] == "1" else G_LINE2, size=10.5)
        if ws.get("cta2"):
            pill(card, ws["cta2"], 14 + cta_w + 8, 634, G_ROSE, "#2B1218", border=G_ROSE, size=10.5)
        wx += 302.0

    gui_footer(root, [("1-3", "Target Window"), ("v", "Read Session X-Ray"), ("space", "Grab Block"), ("z", "Compact Bloat"), ("c", "Export .md")])


def build_g2(page_id: int, ox: float, oy: float) -> None:
    """G2: Session Context X-Ray Drawer — Proportional Token Gauge + Navigable Strata Reader."""
    n_text(page_id, "G2 · Session Context X-Ray Drawer (Loaded Anatomy & Live Reader)", ox, oy - 42, G_TXT, bold=True, size=20)
    root = n_frame(page_id, "G2 · Session X-Ray", ox, oy, 1440, 900, fill=G_BG, r=12, clip=True, effects=g_shadow())
    gui_topbar(root, "Windows / agy-50cdbc87 / Context X-Ray", "digest af766617 · SYNCED")

    # 1. Proportional Token Budget Gauge Bar
    gauge_card = n_frame(root, "token-gauge-card", 24, 78, 1392, 96, fill=G_PANEL, line=G_LINE2, r=12)
    n_text(gauge_card, "LOADED CONTEXT BUDGET · agy-50cdbc87 (gemini-4-hydrogen · MBP:ttys001 · pid 91820)", 18, 14, G_TXT, bold=True, size=12)
    n_text(gauge_card, "API Usage: 10,763 in · 163,464 cache_read · 421 out   |   339,906 / 1,000,000 tokens (33.99%)", 726, 14, G_EMERALD, bold=True, size=11.5, family="Menlo")

    bar_frame = n_frame(gauge_card, "budget-bar", 18, 40, 1356, 22, fill="#080B12", line=G_LINE2, r=6, clip=True)
    # Segments across 1356px (~34% filled, ~66% free)
    segs = [
        ("Files & Tools", 250, G_VIOLET),
        ("Live Turns", 112, G_TEAL),
        ("Rules & Hooks", 28, G_BLUE),
        ("Checkpoint", 18, G_AMBER),
        ("Palace Capsule", 12, G_MINT),
    ]
    sx = 0.0
    for sname, sw, scol in segs:
        n_rect(bar_frame, f"seg-{sname}", sx, 0, sw, 22, fill=scol)
        sx += sw + 1.0
    # 80% threshold line on bar
    n_rect(bar_frame, "bar-80pct", 1084, 0, 2, 22, fill=G_ROSE)

    lx = 18.0
    legend = [
        ("Files & Tools 184.0K", G_VIOLET),
        ("Chat Turns 82.3K", G_TEAL),
        ("Rules & Hooks 14.2K", G_BLUE),
        ("Checkpoint #491 6.8K", G_AMBER),
        ("Palace Capsule 1.6K", G_MINT),
        ("Free Headroom 660.1K (80% line @ 800K)", G_DIM),
    ]
    for lbl, col in legend:
        n_rect(gauge_card, f"dot-{lbl[:8]}", lx, 73, 10, 10, fill=col, r=3)
        n_text(gauge_card, lbl, lx + 15, 70, G_TXT if col != G_DIM else G_MUTED, size=11)
        lx += 15 + len(lbl) * 6.5 + 18

    # 2. Left Nav Column: Context Layers
    nav = n_frame(root, "xray-nav", 24, 188, 324, 650, fill=G_PANEL, line=G_LINE, r=12)
    n_text(nav, "CONTEXT LAYERS IN WINDOW", 16, 16, G_MUTED, bold=True, size=11, ls=0.8)
    layers = [
        ("1 · Palace Capsule Sidecar", "1.6K tok · 21 pinned facts · synced", G_EMERALD, False),
        ("2 · Compaction Checkpoint #491", "6.8K tok · 2 checkpoints in JSONL", G_AMBER, True),
        ("3 · Rule & Hook Injections", "14.2K tok · AGENTS · GEMINI · CLAUDE", G_BLUE, False),
        ("4 · Active Files & Tool Calls", "184.0K tok · 30 files · 173 calls", G_VIOLET, False),
        ("5 · Live Chat Trajectory", "82.3K tok · 628 steps · live JSONL", G_TEAL, False),
    ]
    ny = 46.0
    for title, sub, col, active in layers:
        card = n_frame(
            nav,
            f"nav-{title[:10]}",
            14,
            ny,
            296,
            84,
            fill="#172420" if active else G_PANEL2,
            line=G_MINT if active else G_LINE,
            lw=2.0 if active else 1.0,
            r=8,
        )
        n_rect(card, "accent", 0, 12, 4, 60, fill=col, r=2)
        n_text(card, title, 14, 16, G_TXT, bold=True, size=12.5)
        n_text(card, sub, 14, 40, col if active else G_MUTED, size=11)
        if active:
            pill(card, "READING", 220, 12, G_INK, G_MINT, size=9.5, px=7, py=2)
        ny += 94.0

    # Lake quick pool card at bottom of left nav
    lake_mini = n_frame(nav, "nav-lake-pool", 14, 526, 296, 108, fill=G_INK, line=G_LINE2, r=8)
    n_text(lake_mini, "PROACTIVE LAKE POOL", 14, 12, G_MUTED, bold=True, size=10.5)
    n_text(lake_mini, "28 pinned concepts feed capsules.\n0 manual window drops attached.", 14, 34, G_TXT, size=11.5, w=268)
    pill(lake_mini, "[i] Pin Specific Concept Here", 14, 72, G_EMERALD, "#0D241C", border=G_MINT, size=10.5)

    # 3. Center Reader Pane
    reader = n_frame(root, "xray-reader", 364, 188, 696, 650, fill=G_PANEL, line=G_LINE, r=12)
    tab_x = 18.0
    for tlabel, on in [("Full Layer Content", True), ("Rule Files (3)", False), ("Touched Files (30)", False), ("Raw Sidecar .md", False)]:
        _, pw = pill(reader, tlabel, tab_x, 14, G_INK if on else G_MUTED, G_MINT if on else G_PANEL2, border=G_MINT if on else G_LINE, size=11)
        tab_x += pw + 8

    doc_box = n_frame(reader, "reader-body", 18, 56, 660, 520, fill=G_INK, line=G_LINE2, r=8)
    sections = [
        ("CHECKPOINT #491 · COMPACTION SUMMARY (FULL FROM transcript_full.jsonl)", G_AMBER, 16, True, "Menlo"),
        ("# Resuming from a compaction — Sabina + Context Palace Integration", G_TXT, 42, True, "Inter"),
        ("1. Task Overview\n   Wire up Context Palace compact & inject across TUI, CLI, MCP, Antigravity hooks,\n   and Claude Code hooks so capsules persist and deliver cleanly into live sessions.", G_MUTED, 70, False, "Menlo"),
        ("2. Active Constraints & Rules Verified in Window", G_BLUE, 146, True, "Inter"),
        ("   • ~/AGENTS.md (380 B · ~95 tok)   • ~/GEMINI.md (380 B · ~95 tok)\n   • ~/.gemini/config/plugins/context-palace/rules/AGENTS.md (410 B · ~102 tok)", G_TXT, 170, False, "Menlo"),
        ("3. Injected Context Palace Capsule · ~/.context_palace/capsules/agy-50cdbc87.md", G_EMERALD, 224, True, "Inter"),
        ("   - [PINNED] inside_context_loaded_windows (arch) · src=agy-50cdbc87\n   - [PINNED] compackt_inject_mocked_because (task) · src=agy-50cdbc87\n   - [PINNED] plug_context_management_system (arch) · src=claude_code-a6a3df79\n   - [PINNED] better_way_identifying_context (arch) · src=agy-dee1625d", G_TXT, 248, False, "Menlo"),
        ("4. Delta Since Checkpoint #491 (+27 steps)", G_TEAL, 344, True, "Inter"),
        ("   • 173 tool_calls indexed across transcript.jsonl\n   • Top tools: run_command, read_file, edit_file · Hot: transcript_context.py (12x)", G_MUTED, 368, False, "Menlo"),
        ("CLI PARITY: context-palace read-session --agent-id agy-50cdbc87 --json", G_EMERALD, 466, True, "Menlo"),
    ]
    for txt, col, yy, b, fam in sections:
        n_text(doc_box, txt, 16, yy, col, bold=b, size=11.5 if fam == "Menlo" else 13, family=fam, w=628)

    # Bottom grab bar inside center pane
    grab_bar = n_frame(reader, "reader-actions", 18, 590, 660, 44, fill=G_PANEL2, line=G_LINE2, r=8)
    _, pw1 = pill(grab_bar, "[space] Extract Highlight -> New Lake Block", 10, 7, G_INK, G_MINT, size=11)
    pill(grab_bar, "[p] Promote Checkpoint to Pinned Capsule", 10 + pw1 + 10, 7, G_TXT, G_INK, border=G_LINE2, size=11)

    # 4. Right Inspector & Files Panel
    side = n_frame(root, "xray-side", 1076, 188, 340, 650, fill=G_PANEL, line=G_LINE, r=12)
    n_text(side, "TOP FILES LOADED IN WINDOW", 18, 16, G_TXT, bold=True, size=12)
    files = [
        ("transcript_context.py", "12x · Reader", G_VIOLET),
        ("tui_app.py", " 9x · TUI", G_VIOLET),
        ("agy_hook.py", " 6x · Hooks", G_BLUE),
        ("retrieval.py", " 5x · Capsule", G_EMERALD),
        ("cli.py", " 5x · CLI", G_BLUE),
        ("blocks.py", " 4x · Wells", G_TEAL),
        ("settings.json", " 3x · Hook cfg", G_AMBER),
    ]
    fy = 46.0
    for fn, role, col in files:
        fc = n_frame(side, f"file-{fn}", 18, fy, 304, 42, fill=G_INK, line=G_LINE, r=6)
        n_rect(fc, "fdot", 10, 15, 8, 12, fill=col, r=2)
        n_text(fc, fn, 24, 12, G_TXT, bold=True, size=11, family="Menlo")
        n_text(fc, role, 198, 12, G_MUTED, size=10.5, family="Menlo")
        fy += 48.0

    # Actions card on bottom-right
    act = n_frame(side, "xray-surgical-actions", 18, 404, 304, 228, fill=G_INK, line=G_MINT, r=10)
    n_text(act, "SURGICAL CONTEXT ACTIONS", 14, 14, G_EMERALD, bold=True, size=11)
    btns = [
        ("[->] Transplant Clean Layer to [2]", G_INK, G_MINT),
        ("[−]  Prune Stale Tool Logs (−42K)", G_TXT, G_PANEL2),
        ("[+]  Refresh & Queue Sidecar Push", G_TXT, G_PANEL2),
        ("[=]  Export Full Report (.md / JSON)", G_MUTED, G_PANEL2),
    ]
    by = 46.0
    for blabel, bfg, bbg in btns:
        b = n_frame(act, f"btn-{blabel[:12]}", 14, by, 276, 36, fill=bbg, line=G_MINT if bbg == G_MINT else G_LINE2, r=7)
        n_text(b, blabel, 14, 10, bfg, bold=(bbg == G_MINT), size=11.5)
        by += 44.0

    gui_footer(root, [("↑↓", "Select Layer"), ("tab", "Switch Pane"), ("space", "Grab to Lake"), ("/", "Search Context"), ("esc", "Back to Wells")])


def build_g3(page_id: int, ox: float, oy: float) -> None:
    """G3: Live Trajectory (628 steps) & Surgical Cross-Window Transplant."""
    n_text(page_id, "G3 · Merged Live Trajectory & Cross-Window Context Transplant", ox, oy - 42, G_TXT, bold=True, size=20)
    root = n_frame(page_id, "G3 · Trajectory & Transplant", ox, oy, 1440, 900, fill=G_BG, r=12, clip=True, effects=g_shadow())
    gui_topbar(root, "Windows · Surgical Transplant", "Delta: 339.9K -> 7.9K (−97.7%)")

    # Left: Live Trajectory Reader (merging transcript.jsonl + tool_calls + checkpoints)
    traj = n_frame(root, "live-traj", 24, 78, 744, 758, fill=G_PANEL, line=G_LINE, r=12)
    n_text(traj, "MERGED LIVE TRAJECTORY (transcript.jsonl · 628 steps, not stale SQLite subset)", 20, 16, G_TXT, bold=True, size=12)
    pill(traj, "Filter: Turns + Checkpoints + Tools", 20, 40, G_EMERALD, "#0D241C", border=G_MINT, size=10.5)

    items = [
        ("CHECKPOINT #491 · COMPACTION BOUNDARY", "Compact summary preserving 33 Sabina tickets & Context Palace wiring state.", "SYSTEM", G_AMBER, "#241908", "[✓] Keep"),
        ("TURN 582 · PLANNER_RESPONSE + 3 TOOL CALLS", "Inspected models, retrieval, hooks & MCP delivery paths. Built context inspector helpers.", "AGENT", G_TEAL, G_INK, "[✓] Keep"),
        ("14× GENERIC TOOL OUTPUT LOGS (pytest, ls, rg)", "Collapsed 184.0K verbose stdout & test runner logs from earlier turns.", "NOISE", G_DIM, "#0B0E14", "[ ] Skip −184K"),
        ("TURN 612 · USER_REQUEST", "\"can we look inside and see what context is loaded on the context windows?\"", "USER", G_EMERALD, "#0B2018", "[✓] Keep"),
        ("TURN 628 · extracted -> inside_context_loaded_windows", "Promoted directly to Lake Concept Pool · conf 0.96 · ready for cross-agent inject.", "PALACE", G_VIOLET, "#1A142D", "[✓] Pin"),
    ]
    iy = 82.0
    for head, body, tag, col, bg, chk in items:
        c = n_frame(traj, f"tr-{head[:14]}", 20, iy, 704, 112, fill=bg, line=col if tag != "NOISE" else G_LINE, r=8)
        pill(c, tag, 14, 12, G_INK if tag != "NOISE" else G_MUTED, col if tag != "NOISE" else G_PANEL2, size=9.5, family="Menlo", px=7, py=2)
        n_text(c, head, 82, 13, col if tag == "CHECKPOINT" else G_TXT, bold=True, size=12)
        n_text(c, body, 14, 42, G_MUTED if tag == "NOISE" else G_TXT, size=11.5, w=560)
        pill(c, chk, 588, 12, col if tag != "NOISE" else G_MUTED, G_PANEL2, border=col if tag != "NOISE" else G_LINE2, size=10, family="Menlo", px=8, py=3)
        if tag == "AGENT":
            pill(c, "read_file(3)", 14, 76, G_VIOLET, G_PANEL2, border=G_LINE2, size=9.5, family="Menlo", px=7, py=2)
            pill(c, "edit_file(2)", 118, 76, G_BLUE, G_PANEL2, border=G_LINE2, size=9.5, family="Menlo", px=7, py=2)
            pill(c, "pytest 199 pass", 214, 76, G_EMERALD, G_PANEL2, border=G_LINE2, size=9.5, family="Menlo", px=7, py=2)
        iy += 126.0

    # Right: Surgical Handoff & Cross-Window Transplant Composer
    comp = n_frame(root, "transplant-composer", 788, 78, 628, 758, fill=G_PANEL, line=G_MINT, lw=1.5, r=12)
    n_text(comp, "SURGICAL SESSION TRANSPLANT", 22, 18, G_EMERALD, bold=True, size=12, ls=0.8)
    n_text(comp, "Package clean session state into any sibling window without dragging raw file bloat.", 22, 38, G_MUTED, size=11.5)

    # Source -> Target visual header
    st_box = n_frame(comp, "src-tgt-pair", 22, 72, 584, 76, fill=G_INK, line=G_LINE2, r=8)
    n_text(st_box, "SOURCE WINDOW", 16, 12, G_MUTED, bold=True, size=10)
    n_text(st_box, "agy-50cdbc87 (339.9K)", 16, 30, G_TXT, bold=True, size=13, family="Menlo")
    n_text(st_box, "───►", 252, 26, G_MINT, bold=True, size=16, family="Menlo")
    n_text(st_box, "TARGET WINDOW", 336, 12, G_EMERALD, bold=True, size=10)
    n_text(st_box, "claude_code-a6a3 (clean)", 336, 30, G_EMERALD, bold=True, size=13, family="Menlo")

    # Selected Payload Breakdown
    pay = n_frame(comp, "payload-preview", 22, 166, 584, 344, fill=G_INK, line=G_LINE2, r=8)
    n_text(pay, "GENERATED HANDOFF CAPSULE PREVIEW · 7,920 TOKENS TOTAL", 16, 14, G_TXT, bold=True, size=11.5, family="Menlo")
    rows_p = [
        ("✓ Workspace Rules", "AGENTS.md + GEMINI.md + CP Rule", "1.2K", G_BLUE),
        ("✓ Checkpoint #491", "Core state & remaining Sabina items", "4.1K", G_AMBER),
        ("✓ Pinned Concepts", "21 lake facts + inside_context_loaded_windows", "1.6K", G_EMERALD),
        ("✓ Active File Map", "Paths & roles only (30 files, 0 raw dumps)", "1.0K", G_VIOLET),
        ("× Excluded Bloat", "173 raw tool stdouts + superseded turns", "−332.0K", G_ROSE),
    ]
    ry = 48.0
    for k, d, tk, col in rows_p:
        rbox = n_frame(pay, f"row-{k[:10]}", 16, ry, 552, 48, fill=G_PANEL2 if not tk.startswith("−") else "#190C11", line=G_LINE, r=6)
        n_text(rbox, k, 12, 15, col, bold=True, size=11.5)
        n_text(rbox, d, 164, 15, G_TXT if not tk.startswith("−") else G_MUTED, size=11)
        n_text(rbox, tk, 486, 15, col, bold=True, size=11.5, family="Menlo")
        ry += 56.0

    # Delivery Hook Confirmation
    hk = n_frame(comp, "hook-status", 22, 526, 584, 88, fill="#0B2018", line=G_MINT, r=8)
    n_text(hk, "LIVE HOOK DELIVERY ARMED", 16, 12, G_EMERALD, bold=True, size=11)
    n_text(hk, "• Writes sidecar: ~/.context_palace/capsules/claude_code-a6a3df79-f68.md\n• Queues pending_capsule_inject for next UserPromptSubmit / PreInvocation turn", 16, 32, G_TXT, size=11.5)

    # Big Primary Action
    cta = n_frame(comp, "cta-transplant", 22, 634, 584, 52, fill=G_MINT, r=8)
    n_text(cta, "[->]  Write Handoff Capsule & Queue Hook Injection (7.9K tok)", 58, 16, G_INK, bold=True, size=13.5)
    sec = n_frame(comp, "cta-copy-cli", 22, 698, 584, 42, fill=G_PANEL2, line=G_LINE2, r=8)
    n_text(sec, "CLI: context-palace read-session --agent-id agy-50cdbc87 --export-capsule", 34, 12, G_MUTED, size=11.5, family="Menlo")

    gui_footer(root, [("space", "Toggle Turn/Layer"), ("->", "Transplant Capsule"), ("z", "Fuse Stale Tools"), ("esc", "Return to X-Ray")])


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


def mix(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def safe_char(c: str) -> bool:
    o = ord(c)
    return o < 0x7F or 0x2500 <= o <= 0x25FF or c in "·…◆✦▲■✕✓⏎→←↑↓▸"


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


def tui_chrome(cv: Canvas, active_tab: str = "Blocks", subtitle: str = "LIVE · agy-50cdbc87") -> None:
    t = cv.t
    cv.fill(0, 0, COLS, 2, t["bg"])
    cv.put(1, 0, "08:35", t["ink45"])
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


def draw_tui_lake_bg(cv: Canvas) -> None:
    t = cv.t
    cv.box(1, 3, 120, 44, t["ink45"], "round", "UNIVERSAL CONTEXT · 28 blocks", "newest on top")
    sample = [
        ("belief", "inside_context_loaded_windows", "56t 0.99 ● pin", 38),
        ("fact", "compackt_inject_mocked_because", "31t 0.97 ● pin", 36),
        ("idea", "plug_context_management_system", "68t 0.96 ● pin", 36),
        ("decision", "dark_mode_clickable_manageable", "94t 0.92 ● pin", 38),
        ("belief", "better_way_identifying_context", "78t 0.95 ● pin", 36),
        ("fact", "final_check_before_stop", "88t 0.95 ● pin", 34),
        ("decision", "reasonable_viewing_order_graph", "64t 0.95 ● pin", 38),
        ("conflict", "capsule <= 4K bloat guard", "42t 0.89", 30),
    ]
    rows_y = [7, 11, 15, 19, 23, 27, 31, 35]
    idx = 0
    for ry in rows_y:
        cv.put(3, ry, f"{(ry - 5)*2}m", t["ink45"])
        bx = 8
        for _ in range(3):
            cat, name, meta, bw = sample[idx % len(sample)]
            idx += 1
            if bx + bw >= 119:
                break
            hb, hf, *_ = t["cat"][cat]
            cv.fill(bx, ry, bw, 2, hb)
            cv.put(bx + 1, ry, f"{GLYPH[cat]} {name}"[: bw - 2], hf, hb, True)
            cv.put(bx + 3, ry + 1, meta[: bw - 4], hf, hb)
            bx += bw + 1
    cv.put(3, 45, "↓ press [enter] open block · [space] grab · [v] read target window's session context", t["ink45"])


def draw_strata_wells_panel(cv: Canvas, target_key: str = "1") -> None:
    t = cv.t
    cv.box(123, 3, 76, 44, t["ink"], "round", "CONTEXT WINDOWS · strata & drop targets", "[v] read · [m] refresh")
    wells = [
        ("1", "agy-50cdbc87", "gemini-4-hydrogen", "339.9K", "1M", 0.34),
        ("2", "claude-a6a3df79", "claude-opus-5-5", "168.4K", "200K", 0.84),
        ("3", "codex-main", "gpt-4o", "41.3K", "128K", 0.32),
    ]
    ww = 24
    for wi, (k, name, mdl, used, mx, pct) in enumerate(wells):
        wx = 125 + wi * ww
        is_t = target_key == k
        hot = pct >= 0.80
        cv.put(wx + 1, 5, f"[{k}]", t["bg"] if is_t else t["ink"], t["ink"] if is_t else None, True)
        cv.put(wx + 5, 5, name[: ww - 6], t["ink"], bold=True)
        cv.put(wx + 1, 6, mdl[: ww - 2], t["ink45"])

        wy, wh = 8, 25
        cv.box(wx, wy, ww - 1, wh, t["ink"] if is_t else (t["warn"] if hot else t["ink45"]), "double" if is_t else ("heavy" if hot else "round"))
        inner_w, inner_h = ww - 3, wh - 2
        floor_y = wy + wh - 2

        # Draw named context strata from bottom up instead of grey "session context" slab
        if wi == 0:
            strata_rows = [
                ("belief", "◆ capsule 21f 1.6K", 2),
                ("fact", "■ rules AGENTS+GEM", 2),
                ("decision", "▲ CHECKPOINT #491", 2),
                ("idea", "✦ files/tools 184K", 3),
                ("belief", "■ live turns 82K", 2),
            ]
        elif wi == 1:
            strata_rows = [
                ("belief", "◆ capsule 2.6K", 2),
                ("fact", "■ CLAUDE+hooks 21K", 3),
                ("decision", "▲ away_summary 7K", 2),
                ("conflict", "✕ file bloat 88K", 6),
                ("idea", "✦ chat turns 48K", 4),
                ("conflict", "✕ OVER 80% THRESH", 2),
            ]
        else:
            strata_rows = [
                ("belief", "◆ capsule 21f 1.6K", 2),
                ("fact", "■ AGENTS.md 4.6K", 2),
                ("idea", "✦ files read 19.1K", 3),
                ("belief", "■ event turns 16K", 2),
            ]
        cur_y = floor_y
        for cat, lbl, h_rows in strata_rows:
            hb, hf, cb, cf, _ = t["cat"][cat]
            for r_i in range(h_rows):
                if cur_y <= wy:
                    break
                bgc = hb if r_i == 0 else cb
                fgc = hf if r_i == 0 else cf
                cv.fill(wx + 1, cur_y, inner_w, 1, bgc)
                if r_i == 0:
                    cv.put(wx + 1, cur_y, lbl[:inner_w], fgc, bgc, True)
                cur_y -= 1

        # 80% dashed line
        ly = floor_y - int(inner_h * 0.80)
        cv.rule(wx + 1, ly, inner_w, t["warn"] if hot else t["ink45"], dashed=True)
        cv.put(wx + ww - 6, ly - 1, "80%", t["warn"] if hot else t["ink45"], bold=True)

        fy = wy + wh
        cv.put(wx + 1, fy, f"{used}/{mx}"[:15], t["ink"], bold=True)
        cv.put(wx + ww - 6, fy, f"{round(pct*100)}%".rjust(4), t["warn"] if hot else t["ok"], bold=True)
        if is_t:
            cv.put(wx + 1, fy + 1, " [v] READ X-RAY      ", t["bg"], t["ok"], True)
        elif hot:
            cv.put(wx + 1, fy + 1, " [z] COMPACT  [v] RX ", t["bg"], t["warn"], True)
        else:
            cv.put(wx + 1, fy + 1, " (healthy · [v] read)", t["ink45"])

    cv.rule(124, 38, 74)
    cv.put(125, 39, "TARGET [1] agy-50cdbc87 · click well again or [v] to read context"[:72], t["ink"], bold=True)
    cv.put(125, 41, "Layers [1]: ◆ 21 facts (af766617) · ▲ CP #491 · ■ AGENTS/GEMINI"[:72], t["ink45"])
    cv.put(125, 43, "SUGGESTED: [plug_context_management_system] [inside_context_loaded]"[:72], t["ok"])


def tui_screen_t1() -> Canvas:
    cv = Canvas("light")
    tui_chrome(cv, "Blocks")
    draw_tui_lake_bg(cv)
    draw_strata_wells_panel(cv, target_key="1")
    cv.box(1, 47, 198, 5, cv.t["ink45"], "round", "SELECTED · inside_context_loaded_windows", "⏎ open · v read window")
    cv.put(3, 49, "◆ BELIEF  inside_context_loaded_windows   conf 0.99   src agy-50cdbc87   pinned", cv.t["ink"], bold=True)
    cv.put(3, 50, "\"Replace opaque 'session context' slab with inspectable strata (rules, checkpoints, files, capsule).\"", cv.t["ink45"])
    tui_footer(cv, [("v", "Read Window"), ("space", "Grab"), ("1-3", "Target"), ("⏎", "Open"), ("z", "Compact"), ("k", "Theme"), ("b", "Palace")], status="Ready — press [v] to inspect agy-50cdbc87")
    return cv


def tui_screen_t2() -> Canvas:
    cv = Canvas("dark")
    tui_chrome(cv, "Blocks")
    draw_tui_lake_bg(cv)
    draw_strata_wells_panel(cv, target_key="1")
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh = 6, 3, 188, 46
    ov.box(mx, my, mw, mh, t["ok"], "round", "SESSION CONTEXT X-RAY · agy-50cdbc87 (gemini-4-hydrogen)", "esc close · r refresh", bg=t["bg"])

    # Top Token Budget Gauge inside Modal
    ov.put(mx + 3, my + 2, "WINDOW: Final Integration Check And Handoff @MBP:ttys001 · pid 91820 · 339,906 / 1,000,000 tok (34.0%)", t["ink"], bold=True)
    ov.fill(mx + 3, my + 3, 48, 1, t["cat"]["idea"][0])
    ov.put(mx + 4, my + 3, " Files/Tools 184K (18.4%) ", t["cat"]["idea"][1], t["cat"]["idea"][0], True)
    ov.fill(mx + 52, my + 3, 24, 1, t["cat"]["fact"][0])
    ov.put(mx + 53, my + 3, " Turns 82K (8.2%) ", t["cat"]["fact"][1], t["cat"]["fact"][0], True)
    ov.fill(mx + 77, my + 3, 18, 1, t["cat"]["decision"][0])
    ov.put(mx + 78, my + 3, " CP#491+Rul 21K ", t["cat"]["decision"][1], t["cat"]["decision"][0], True)
    ov.fill(mx + 96, my + 3, 12, 1, t["cat"]["belief"][0])
    ov.put(mx + 97, my + 3, " Cap 1.6K ", t["cat"]["belief"][1], t["cat"]["belief"][0], True)
    ov.fill(mx + 109, my + 3, 74, 1, t["ink16"])
    ov.put(mx + 111, my + 3, " Free Headroom: 660,094 tok (80% compaction line ->)", "#a7bbb1", t["ink16"])
    ov.rule(mx + 1, my + 5, mw - 2)

    # Left Layers Column (w=56)
    div_x = mx + 58
    for yy in range(my + 6, my + mh - 3):
        ov.put(div_x, yy, "│", t["ink16"])
    ov.put(mx + 3, my + 6, "LOADED CONTEXT STRATA (↑↓ choose)", t["ink45"], bold=True)
    nav_rows = [
        ("1  Palace Capsule Sidecar", "1.6K · 21 pinned · af766617", False, "belief"),
        ("2  Checkpoint #491 Summary", "6.8K · ACTIVE COMPACTION", True, "decision"),
        ("3  Rule & Hook Files (3)", "14.2K · AGENTS · GEMINI · CP", False, "fact"),
        ("4  Active Files & Tools (30)", "184K · 173 tool_calls", False, "idea"),
        ("5  Live Trajectory (628 steps)", "82.3K · transcript.jsonl", False, "belief"),
    ]
    ry = my + 8
    for label, sub, sel, cat in nav_rows:
        if sel:
            ov.fill(mx + 2, ry, 54, 3, t["panel"])
            ov.put(mx + 2, ry, "▌", t["ok"], bold=True)
            ov.put(mx + 2, ry + 1, "▌", t["ok"], bold=True)
        ov.put(mx + 4, ry, label, t["ok"] if sel else t["ink"], bold=True)
        ov.put(mx + 4, ry + 1, "   " + sub, t["cat"][cat][4] if sel else t["ink45"])
        ry += 4

    ov.rule(mx + 2, ry + 1, 54)
    ov.put(mx + 3, ry + 2, "TOP FILES REFERENCED IN SESSION", t["ink45"], bold=True)
    for idx, fn in enumerate(["12x transcript_context.py", " 9x tui_app.py", " 6x agy_hook.py", " 5x retrieval.py", " 5x cli.py", " 4x blocks.py"]):
        ov.put(mx + 3, ry + 4 + idx, fn, t["ink"] if idx < 2 else t["ink45"])

    # Right Live Section Reader
    rx = div_x + 3
    ov.put(rx, my + 6, "READING LAYER [2]: CHECKPOINT #491 · # Resuming from a compaction (transcript_full.jsonl)", t["ok"], bold=True)
    ov.rule(rx, my + 7, mw - 64)
    reader_lines = [
        ("1. Task Overview", t["ink"], True),
        ("   Wire up Context Palace compact & inject across TUI, CLI, MCP, Antigravity hooks, and Claude hooks.", t["ink45"], False),
        ("2. Active Workspace Instructions Loaded (14.2K tok)", t["cat"]["fact"][4], True),
        ("   • /Users/alejandrolondono/AGENTS.md (Summary formatting protocol + Z-number preference)", t["ink"], False),
        ("   • /Users/alejandrolondono/GEMINI.md (Matches AGENTS.md high-contrast summary rules)", t["ink"], False),
        ("   • ~/.gemini/config/plugins/context-palace/rules/AGENTS.md (MCP & CLI instructions)", t["ink"], False),
        ("3. Injected Sidecar Capsule (~/.context_palace/capsules/agy-50cdbc87.md · digest af766617)", t["cat"]["belief"][4], True),
        ("   - [PINNED] pasted_content_id_3538 (arch)      - [PINNED] compackt_inject_mocked_because (task)", t["ink"], False),
        ("   - [PINNED] plug_context_management_system     - [PINNED] dark_mode_clickable_manageable (decision)", t["ink"], False),
        ("   - [PINNED] better_way_identifying_context     - [PINNED] final_check_before_stop (task)", t["ink"], False),
        ("   - [PINNED] inside_context_loaded_windows (added live via PostInvocation transcript delta!)", t["ok"], True),
        ("4. Delta Since Checkpoint #491 (+27 steps)", t["cat"]["decision"][4], True),
        ("   • Added inspect_session_context() & format_session_context_markdown() in transcript_context.py", t["ink"], False),
        ("   • API Cache Telemetry: input_tokens=10,763 | cache_read_tokens=163,464 | output_tokens=421", t["ink45"], False),
        ("5. Quick Actions on Loaded Content", t["ink"], True),
        ("   [space] Grab Checkpoint Section as Lake Block   [p] Pin to Capsule   [➔] Transplant to [2]", t["ok"], True),
    ]
    ly = my + 9
    for txt, col, b in reader_lines:
        ov.put(rx, ly, txt[: mw - 65], col, bold=b)
        ly += 2 if not txt.startswith("   ") and not txt.startswith("   -") else 1
        if txt.endswith("mocked_because (task)") or txt.endswith("before_stop (task)"):
            ly += 0
    ov.rule(mx + 1, my + mh - 3, mw - 2)
    ov.put(mx + 3, my + mh - 2, "[1-5] Jump Layer   [space] Grab Selection as Block   [c] Copy Markdown Snapshot   [➔] Transplant   [esc] Close", t["ink45"])
    tui_footer(cv, [("↑↓", "Select Layer"), ("space", "Grab to Lake"), ("c", "Copy .md"), ("esc", "Back")])
    return cv


def tui_screen_t3() -> Canvas:
    cv = Canvas("dark")
    tui_chrome(cv, "Blocks")
    draw_tui_lake_bg(cv)
    draw_strata_wells_panel(cv, target_key="1")
    cv.dim(0.75)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh = 6, 3, 188, 46
    ov.box(mx, my, mw, mh, t["cat"]["fact"][4], "round", "LIVE TRAJECTORY & TOOL X-RAY · agy-50cdbc87 (628 steps · transcript_file)", "esc close", bg=t["bg"])

    # Filter pills
    fx = mx + 3
    for lbl, on in [("1 Context", False), ("2 Capsule", False), ("3 Rules (3)", False), ("4 Files/Tools (30)", False), ("5 Live Turns (628)", True)]:
        s = f" {lbl} "
        ov.put(fx, my + 2, s, t["bg"] if on else t["ink45"], t["ok"] if on else None, on)
        fx += len(s) + 2
    ov.rule(mx + 1, my + 3, mw - 2)

    turns_ui = [
        ("══ CHECKPOINT #491 · COMPACTION BOUNDARY · 259,008 cached/input tok ══", "Summary: Wired compact/inject across TUI/CLI/MCP; 199 tests green.", "decision", False),
        ("TURN 582 · AGENT · +3 TOOL CALLS  [read_file tui_app.py] [run_command pytest]", "Inspected SessionChatScreen & verified full pytest suite passes (199 passed).", "fact", False),
        ("TURN 612 · YOU · asked", "\"can we look inside and see what context is loaded on the context windows?\"   extracted -> ◆ inside_context_loaded_windows", "belief", False),
        ("▸ FOCUSED TURN 628 · YOU · current context reader work", "\"i wish there was a way to read into the session context in context-palace\"  -> opening X-Ray & FigCraft workflow", "belief", True),
    ]
    ty = my + 5
    for hdr, body, cat, focused in turns_ui:
        bh = 8 if focused else 6
        hb, hf, cb, cf, gc = t["cat"][cat]
        ov.box(mx + 3, ty, mw - 6, bh, t["ok"] if focused else t["ink16"], "heavy" if focused else "round", bg=t["panel"] if focused else t["bg"])
        ov.put(mx + 5, ty + 1, hdr[: mw - 12], t["ok"] if focused else gc, bold=True)
        ov.put(mx + 5, ty + 3, body[: mw - 12], t["ink"] if focused else t["ink45"])
        if focused:
            ov.put(mx + 5, ty + 5, "LOADED AT TURN 628:  [AGENTS.md]  [GEMINI.md]  [agy-50cdbc87.md (21 facts)]  [30 active files]", t["ink"], cb, False)
            ov.put(mx + 5, ty + 6, "[space] Grab Turn as Concept Block    [p] Pin to Capsule    [→] Transplant to [2]", t["ok"], bold=True)
        ty += bh + 2

    ov.rule(mx + 1, my + mh - 3, mw - 2)
    ov.put(mx + 3, my + mh - 2, "[↑↓ / j k] Scroll 628 Steps   [/] Search Transcript   [space] Grab Turn   [c] Toggle Tool Output   [esc] Back", t["ink45"])
    tui_footer(cv, [("↑↓", "Scroll"), ("/", "Search"), ("space", "Grab Turn"), ("1-5", "Tabs"), ("esc", "Back")])
    return cv


def tui_screen_t4() -> Canvas:
    cv = Canvas("light")
    tui_chrome(cv, "Blocks")
    draw_tui_lake_bg(cv)
    draw_strata_wells_panel(cv, target_key="2")
    cv.dim(0.74)

    ov = cv.overlay()
    t = ov.t
    mx, my, mw, mh = 10, 4, 180, 44
    ov.box(mx, my, mw, mh, t["ok"], "round", "SURGICAL PRUNE & CROSS-WINDOW TRANSPLANT · claude-a6a3 -> agy-clean", "esc cancel", bg=t["bg"])

    # Left: Source Window Selection
    ov.put(mx + 3, my + 2, "SOURCE: [2] claude_code-a6a3df79 (168.4K / 200K · 84% OVER THRESHOLD)", t["warn"], bold=True)
    ov.rule(mx + 2, my + 3, 84)
    picks = [
        ("[✓]", "CLAUDE.md + User Rules", "2.1K", "belief", True),
        ("[✓]", "Compacted away_summary + State", "4.3K", "decision", True),
        ("[✓]", "Core Architecture Decisions (6 facts)", "1.9K", "belief", True),
        ("[ ]", "PR #13 Huge Test Output Logs", "-68.4K", "conflict", False),
        ("[ ]", "Superseded Early Scratch File Reads", "-79.9K", "conflict", False),
    ]
    py = my + 5
    for chk, name, tok, cat, keep in picks:
        hb, hf, cb, cf, gc = t["cat"][cat]
        ov.fill(mx + 3, py, 82, 3, cb if keep else t["panel"])
        ov.put(mx + 5, py + 1, f"{chk}  {name:<44} {tok:>8}", t["ink"] if keep else t["warn"], cb if keep else t["panel"], bold=keep)
        py += 4

    ov.put(mx + 3, py + 1, "CLI COMMAND EQUIVALENT:", t["ink45"], bold=True)
    ov.fill(mx + 3, py + 2, 82, 3, t["chrome"])
    ov.put(mx + 5, py + 3, "context-palace read-session --agent-id claude_code-a6a3df79 --export-capsule", "#34D399", t["chrome"], True)

    # Vertical separator
    for yy in range(my + 2, my + mh - 3):
        ov.put(mx + 89, yy, "│", t["ink16"])

    # Right: Target Preview & Queue Status
    rx = mx + 92
    ov.put(rx, my + 2, "TARGET PREVIEW: [3] codex-main / fresh agy worker (4.2% -> 8.1%)", t["ok"], bold=True)
    ov.rule(rx, my + 3, 84)
    ov.put(rx, my + 5, "HANDOFF REDUCTION:  168.4K -> 8.3K tokens  (-95.1% bloat dropped)", t["ok"], bold=True)
    ov.box(rx, my + 7, 84, 24, t["ink45"], "round", "CAPSULE PAYLOAD PREVIEW (.md)", bg=t["bg"])
    preview = [
        "<!-- CONTEXT_PALACE_CAPSULE_START -->",
        "### Session Handoff Capsule (from claude_code-a6a3df79 -> target)",
        "- Active Rules: CLAUDE.md + AGENTS.md (2.1K)",
        "- Compaction State: Sabina 38 tickets + integration 99% recall check",
        "- Core Facts: [PINNED] plug_context_management_system, sqlite_wal",
        "- Excluded Noise: 148.3K of raw logs & stale scratch reads omitted",
        "<!-- CONTEXT_PALACE_CAPSULE_END -->",
    ]
    for i, ln in enumerate(preview):
        ov.put(rx + 2, my + 9 + i * 2, ln[:80], t["ink"] if i not in (0, 6) else t["ink45"])

    ov.fill(rx, my + 33, 84, 3, t["ok"])
    ov.put(rx + 12, my + 34, "[ ➔ ]  CONFIRM TRANSPLANT & QUEUE LIVE HOOK INJECTION", t["bg"], t["ok"], True)

    ov.rule(mx + 1, my + mh - 3, mw - 2)
    ov.put(mx + 3, my + mh - 2, "[space] Toggle Section   [←→] Switch Target Well   [enter] Transplant & Queue Hook   [esc] Cancel", t["ink45"])
    tui_footer(cv, [("space", "Toggle"), ("enter", "Transplant"), ("z", "Compact Only"), ("esc", "Cancel")])
    return cv


def build_document() -> None:
    nodes.clear()
    _next[0] = 1

    # Root placeholder IDs allocated in clean order
    page1_id = alloc_id()  # 1
    page2_id = alloc_id()  # 2

    nodes[page1_id] = {
        "id": page1_id,
        "name": "Page 1 · Visual Workflow (GUI)",
        "type": "page",
        "background": rgba("#04060A"),
        "flows": [],
        "prototype": {"device": "None", "background": rgba("#04060A"), "rotation": "portrait"},
        "guides": [],
        "children": [],
        "width": 0.0,
        "height": 0.0,
    }
    nodes[page2_id] = {
        "id": page2_id,
        "name": "Page 2 · Terminal TUI (200x54)",
        "type": "page",
        "background": rgba("#CFD6CD"),
        "flows": [],
        "prototype": {"device": "None", "background": rgba("#1E1E1E"), "rotation": "portrait"},
        "guides": [],
        "children": [],
        "width": 0.0,
        "height": 0.0,
    }

    # Build Page 1 (3 high-res GUI boards spaced neatly horizontally)
    build_g1(page1_id, 0.0, 0.0)
    build_g2(page1_id, 1560.0, 0.0)
    build_g3(page1_id, 3120.0, 0.0)

    # Build Page 2 (4 Textual TUI frames in 2x2 grid)
    tui_screens = [
        ("T1 · Blocks View with Strata Wells (light)", tui_screen_t1(), "Context Palace — context-palace tui · [b] Blocks · [v] Read Window"),
        ("T2 · Session Context X-Ray Modal (dark)", tui_screen_t2(), "Context Palace — [v] Session Context X-Ray · agy-50cdbc87"),
        ("T3 · Live Trajectory & Tool X-Ray (dark)", tui_screen_t3(), "Context Palace — Live Trajectory (628 steps · transcript_file)"),
        ("T4 · Surgical Prune & Transplant (light)", tui_screen_t4(), "Context Palace — Cross-Window Context Transplant"),
    ]
    gw, gh = COLS * CW + 28 + 120, ROWS * CH + 58 + 140
    for idx, (label, cv, chrome_title) in enumerate(tui_screens):
        gx, gy = (idx % 2) * gw, (idx // 2) * gh
        n_text(page2_id, label, gx, gy - 44, color="#1C1C1C", bold=True, size=22, lh=28, family="Inter")
        emit_terminal_window(cv, page2_id, label, gx, gy, chrome_title)

    doc = {
        "format": "figcraft",
        "version": 1,
        "imageIndex": [],
        "name": "Context Palace v4 — Session Context Reader Workflow",
        "pages": [page1_id, page2_id],
        "nodes": {str(k): v for k, v in nodes.items()},
        "next_id": _next[0],
        "styles": [],
        "variables": {"collections": [], "variables": []},
        "current_page": page1_id,
        "document_colors": [],
        "comments": [],
    }
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("document.json", json.dumps(doc))
    print(f"WROTE {OUT} ({len(nodes)} nodes)")


if __name__ == "__main__":
    build_document()
