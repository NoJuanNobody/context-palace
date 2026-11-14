"""Context Palace v3 — terminal (Textual) designs for the block / drag-to-window concept.

Every screen is composed on a character grid (cols x rows) exactly as a terminal would draw it:
one glyph, one fg, one bg per cell. The grid is then emitted as a FigCraft document
(bg runs -> rectangles, box borders -> stroked rects, glyph runs -> Menlo text) so each
mock is something Textual can actually render.

    python designs/v3/gen_v3_tui_blocks.py   # writes designs/v3/context_palace_v3_tui_blocks.figcraft
"""
import json
import math
import os
import zipfile

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "context_palace_v3_tui_blocks.figcraft")

CW, CH = 8.0, 17.0                 # terminal cell in px
FS = CW / 0.6021                   # Menlo advance is 0.6021 em -> exact column alignment
COLS, ROWS = 200, 54

# ------------------------------------------------------------------ themes (from tui_view.py)
THEMES = {
    "light": {
        "bg": "#e8efe6", "ink": "#1c1c1c", "ink45": "#8c908b", "ink16": "#c7cdc6", "panel": "#e8efe6",
        "chrome": "#2b2b2b", "chrome_txt": "#d6d6d6",
        "cat": {  # hot (bg, fg), cold (bg, fg), glyph colour on sage
            "belief":   ("#2f7a57", "#f1f6ef", "#c6dccd", "#2b4a3a", "#2f7a57"),
            "idea":     ("#6a5aa8", "#f3f1fa", "#d5d0ea", "#40366a", "#6a5aa8"),
            "decision": ("#a8741a", "#fbf6ec", "#e6d6b4", "#5a4210", "#a8741a"),
            "fact":     ("#2e6690", "#eef4f9", "#c6d6e3", "#22445e", "#2e6690"),
            "conflict": ("#b0413e", "#fbefee", "#e8c9c7", "#6e2624", "#b0413e"),
        },
        "warn": "#b0413e", "ok": "#2f7a57",
    },
    "dark": {
        "bg": "#0d1210", "ink": "#d8e6df", "ink45": "#687a72", "ink16": "#232e29", "panel": "#0d1210",
        "chrome": "#1b1f1d", "chrome_txt": "#9aa8a1",
        "cat": {
            "belief":   ("#2d7a58", "#eaf6ef", "#173a2b", "#8fc4a8", "#5fbf92"),
            "idea":     ("#5e4fa0", "#efecfb", "#272247", "#b3a8e6", "#a596ec"),
            "decision": ("#94661a", "#fbf3e3", "#3a2d12", "#dcc08a", "#e0aa4a"),
            "fact":     ("#2a5f88", "#e9f2fa", "#15293a", "#93b9d6", "#6aa8d8"),
            "conflict": ("#9c3a37", "#fbeceb", "#3d1a19", "#e0a3a0", "#e07470"),
        },
        "warn": "#e07470", "ok": "#5fbf92",
    },
}
GLYPH = {"belief": "◆", "idea": "✦", "decision": "▲", "fact": "■", "conflict": "✕"}


# ------------------------------------------------------------------ character canvas
class Canvas:
    def __init__(self, theme, cols=COLS, rows=ROWS):
        self.t = THEMES[theme]
        self.cols, self.rows = cols, rows
        self.ch = [[" "] * cols for _ in range(rows)]
        self.fg = [[self.t["ink"]] * cols for _ in range(rows)]
        self.bg = [[None] * cols for _ in range(rows)]
        self.bold = [[False] * cols for _ in range(rows)]
        self.boxes = []      # (x, y, w, h, colour, style)
        self.rules = []      # (x, y, w, colour, dashed)
        self.over = set()    # cells whose bg must paint above borders (box titles)
        self.layers = []     # overlay canvases (modals, floating blocks), drawn in order

    def overlay(self):
        o = Canvas.__new__(Canvas)
        Canvas.__init__(o, [k for k, v in THEMES.items() if v is self.t][0], self.cols, self.rows)
        o.ch = [[" "] * self.cols for _ in range(self.rows)]
        self.layers.append(o)
        return o

    def put(self, x, y, s, fg=None, bg=None, bold=False):
        for i, c in enumerate(s):
            xx = x + i
            if 0 <= xx < self.cols and 0 <= y < self.rows:
                self.ch[y][xx] = c
                self.fg[y][xx] = fg or self.t["ink"]
                if bg is not None:
                    self.bg[y][xx] = bg
                self.bold[y][xx] = bold

    def fill(self, x, y, w, h, bg, char=" ", fg=None):
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                if 0 <= xx < self.cols and 0 <= yy < self.rows:
                    self.bg[yy][xx] = bg
                    self.ch[yy][xx] = char
                    if fg:
                        self.fg[yy][xx] = fg

    def clear(self, x, y, w, h):
        self.fill(x, y, w, h, None)

    def box(self, x, y, w, h, color=None, style="round", title=None, right=None, title_bold=True, bg=None):
        if bg:
            self.fill(x, y, w, h, bg)
        else:
            self.clear(x, y, w, h)
        self.boxes.append((x, y, w, h, color or self.t["ink"], style))
        if title:
            self.put(x + 2, y, f" {title} ", color or self.t["ink"], bg=bg or self.t["bg"], bold=title_bold)
            self.over.update((x + 2 + i, y) for i in range(len(title) + 2))
        if right:
            self.put(x + w - len(right) - 4, y, f" {right} ", self.t["ink45"], bg=bg or self.t["bg"])
            self.over.update((x + w - len(right) - 4 + i, y) for i in range(len(right) + 2))

    def rule(self, x, y, w, color=None, dashed=False):
        self.rules.append((x, y, w, color or self.t["ink16"], dashed))

    def wrap(self, x, y, w, s, fg=None, bold=False):
        words, line, yy = s.split(" "), "", y
        for wd in words:
            if len(line) + len(wd) + (1 if line else 0) > w:
                self.put(x, yy, line, fg, bold=bold)
                yy += 1
                line = wd
            else:
                line = (line + " " + wd) if line else wd
        if line:
            self.put(x, yy, line, fg, bold=bold)
            yy += 1
        return yy

    def dim(self, amount=0.72):
        """Fade everything toward bg (modal backdrop)."""
        bgc = self.t["bg"]
        for y in range(self.rows):
            for x in range(self.cols):
                self.fg[y][x] = mix(self.fg[y][x], bgc, amount)
                if self.bg[y][x]:
                    self.bg[y][x] = mix(self.bg[y][x], bgc, amount)
        self.boxes = [(a, b, c, d, mix(e, bgc, amount), f) for (a, b, c, d, e, f) in self.boxes]
        self.rules = [(a, b, c, mix(d, bgc, amount), e) for (a, b, c, d, e) in self.rules]
        self._dimmed_boxes = len(self.boxes)


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


# ------------------------------------------------------------------ FigCraft emitter
nodes = {}
_next = [2]


def rgba(h, a=1.0):
    h = h.lstrip("#")
    return {"r": int(h[0:2], 16) / 255, "g": int(h[2:4], 16) / 255, "b": int(h[4:6], 16) / 255, "a": a}


def paint(h, a=1.0):
    return {"type": "solid", "color": rgba(h, a), "opacity": 1.0, "visible": True, "blend": "normal"}


def add(parent, node):
    nid = _next[0]
    _next[0] += 1
    node["id"] = nid
    node["parent"] = parent
    nodes[nid] = node
    nodes[parent].setdefault("children", []).append(nid)
    return nid


def n_frame(parent, name, x, y, w, h, fill=None, r=0, clip=False, effects=None, line=None):
    n = {"name": name, "type": "frame", "children": [], "transform": [1.0, 0.0, 0.0, 1.0, float(x), float(y)],
         "width": float(w), "height": float(h), "fills": [paint(fill)] if fill else [], "clip": clip}
    if r:
        n["corners"] = {"radii": [float(r)] * 4 if not isinstance(r, list) else [float(v) for v in r], "smoothing": 0.6}
    if effects:
        n["effects"] = effects
    if line:
        n["strokes"] = [paint(line)]
        n["stroke"] = {"weight": 1.0, "align": "inside", "sides": None, "cap_start": "none", "cap_end": "none",
                       "join": "miter", "miter_limit": 4.0, "dashes": []}
    return add(parent, n)


def n_rect(parent, name, x, y, w, h, fill=None, stroke=None, weight=1.0, r=0, dashes=None):
    n = {"name": name, "type": "rectangle", "blend": "normal", "transform": [1.0, 0.0, 0.0, 1.0, float(x), float(y)],
         "width": float(w), "height": float(h), "fills": [paint(fill)] if fill else []}
    if stroke:
        n["strokes"] = [paint(stroke)]
        n["stroke"] = {"weight": float(weight), "align": "center", "sides": None, "cap_start": "none",
                       "cap_end": "none", "join": "miter", "miter_limit": 4.0, "dashes": dashes or []}
    if r:
        n["corners"] = {"radii": [float(r)] * 4, "smoothing": 0.0}
    return add(parent, n)


def n_text(parent, s, x, y, color, bold=False, size=FS, lh=CH, family="Menlo"):
    n = {"name": s[:40], "type": "text", "characters": s,
         "style": {"font_family": family, "font_style": "Bold" if bold else "Regular", "font_size": float(size),
                   "line_height": {"unit": "pixels", "value": float(lh)},
                   "letter_spacing": {"unit": "pixels", "value": 0.0}, "decoration": "none", "case": "original",
                   "fills": None, "link": None},
         "auto_resize": "widthAndHeight", "blend": "normal", "transform": [1.0, 0.0, 0.0, 1.0, float(x), float(y)],
         "width": float(len(s) * size * 0.6021), "height": float(lh), "fills": [paint(color)],
         "child_layout": {"sizing_h": "hug", "sizing_v": "hug", "absolute": False, "min_w": None, "max_w": None,
                          "min_h": None, "max_h": None, "grid_column": None, "grid_row": None,
                          "grid_column_span": 0, "grid_row_span": 0}}
    return add(parent, n)


def safe(c):
    o = ord(c)
    return o < 0x7F or 0x2500 <= o <= 0x25FF or c in "·…◆✦✕✓⏎"


def emit(cv, parent, name, x, y, title):
    t = cv.t
    W, H = cv.cols * CW, cv.rows * CH
    pad = 14
    win = n_frame(parent, name, x, y, W + pad * 2, H + pad * 2 + 30, fill=t["chrome"], r=12, clip=True,
                  effects=[{"type": "dropShadow", "color": rgba("#000000", 0.35), "offset": [0.0, 18.0],
                            "radius": 40.0, "spread": 0.0, "blend": "normal", "show_behind": False, "visible": True}])
    for i, c in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        n_rect(win, "traffic light", 14 + i * 20, 10, 12, 12, fill=c, r=6)
    n_text(win, title, (W + pad * 2) / 2 - len(title) * 3.6, 7, t["chrome_txt"], True, size=12, lh=16, family="Inter")
    term = n_frame(win, "terminal 200×54", pad, 30 + pad, W, H, fill=t["bg"], clip=True)
    for li, layer in enumerate([cv] + cv.layers):
        tgt = term if li == 0 else n_frame(term, f"overlay layer {li}", 0, 0, W, H)
        emit_layer(layer, tgt)
    return win


def emit_layer(cv, term):
    # 1. backgrounds: horizontal runs, then merge vertically
    runs = {}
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
        n_rect(term, "cell bg", x0 * CW, y0 * CH, w * CW, h * CH, fill=b)

    # 2. box borders & rules (drawn as a terminal draws ╭─╮ │ ╰─╯ — centred in the cells)
    for (bx, by, bw, bh, col, style) in cv.boxes:
        X, Y, Wd, Hd = (bx + 0.5) * CW, (by + 0.5) * CH, (bw - 1) * CW, (bh - 1) * CH
        if style == "double":
            n_rect(term, "border double", X - 1.5, Y - 1.5, Wd + 3, Hd + 3, stroke=col, weight=1, r=0)
            n_rect(term, "border double", X + 1.5, Y + 1.5, Wd - 3, Hd - 3, stroke=col, weight=1, r=0)
        else:
            n_rect(term, f"border {style}", X, Y, Wd, Hd, stroke=col, weight=2 if style == "heavy" else 1,
                   r=CW * 0.75 if style == "round" else 0, dashes=[CW * 0.5, CW * 0.5] if style == "dashed" else None)
    for (rx, ry, rw, col, dashed) in cv.rules:
        if dashed:
            for k in range(rw):
                n_rect(term, "rule ┄", (rx + k) * CW + 1, (ry + 0.5) * CH, CW * 0.55, 1, fill=col)
        else:
            n_rect(term, "rule ─", rx * CW, (ry + 0.5) * CH, rw * CW, 1, fill=col)

    for (x0, y0, w, h, b) in late:
        n_rect(term, "title bg", x0 * CW, y0 * CH, w * CW, h * CH, fill=b)

    # 3. glyph runs
    ty = (CH - CH) / 2
    for yy in range(cv.rows):
        xx = 0
        while xx < cv.cols:
            c = cv.ch[yy][xx]
            if c == " ":
                xx += 1
                continue
            if not safe(c):
                n_text(term, c, xx * CW, yy * CH + ty, cv.fg[yy][xx], cv.bold[yy][xx])
                xx += 1
                continue
            st = (cv.fg[yy][xx], cv.bold[yy][xx])
            x0, buf, spaces = xx, "", 0
            while xx < cv.cols:
                c = cv.ch[yy][xx]
                if c == " ":
                    spaces += 1
                    if spaces > 1:
                        break
                    buf += c
                    xx += 1
                    continue
                if not safe(c) or (cv.fg[yy][xx], cv.bold[yy][xx]) != st:
                    break
                spaces = 0
                buf += c
                xx += 1
            buf = buf.rstrip()
            if buf:
                n_text(term, buf, x0 * CW, yy * CH + ty, st[0], st[1])


# ------------------------------------------------------------------ shared data
LAKE = [  # (label, cat, tokens, conf, prov, pinned, hot)
    ("⌘K command bar", "idea", 1.6, 0.62, "agent_turn", False, True),
    ("Tetris-style blocks", "idea", 2.3, 0.71, "user_explicit", False, True),
    ("exec needs abuse caps", "conflict", 1.8, 0.50, "2 sources", False, True),
    ("ship #13 with next release", "decision", 1.2, 0.95, "operator_crud", False, True),
    ("context = palace rooms", "idea", 1.6, 0.58, "agent_turn", False, False),
    ("gemini-2.5-flash swarm ×4", "fact", 1.6, 0.97, "verified_test", False, True),
    ("Railway deploys are manual", "fact", 1.4, 0.99, "operator_crud", False, True),
    ("S3 for duel history", "idea", 1.5, 0.55, "agent_turn", False, False),
    ("Arena runs on the user's Mac", "decision", 2.5, 0.92, "user_explicit", False, True),
    ("Coin = AI-credit budget", "belief", 2.4, 0.90, "user_explicit", False, True),
    ("Kokoro-82M voice", "idea", 1.2, 0.60, "agent_turn", False, False),
    ("capsule ≤ 4K tok", "conflict", 1.7, 0.50, "2 sources", False, True),
    ("TinCan keys are Ed25519", "fact", 1.7, 0.99, "verified_test", False, False),
    ("trajectories = sessions", "belief", 2.2, 0.84, "agent_turn", False, True),
    ("Celadon UI ships", "decision", 3.0, 0.97, "operator_crud", False, False),
    ("mint/ink theme", "decision", 1.3, 0.93, "operator_crud", False, False),
    ("rotate = compress", "idea", 1.8, 0.66, "agent_turn", False, True),
    ("PIRS data stays local", "belief", 1.6, 0.94, "user_explicit", False, False),
    ("auto-probe 32K–2M windows", "fact", 1.9, 0.91, "verified_test", False, True),
    ("operator > user > test", "belief", 1.8, 0.99, "operator_crud", True, True),
    ("Linear AI-187", "fact", 1.1, 0.88, "agent_turn", False, False),
    ("dedup cosine ≥ 0.78", "fact", 1.9, 0.92, "verified_test", False, False),
    ("pytest 48 passed", "fact", 0.9, 0.99, "verified_test", False, False),
    ("sqlite_wal_bitemporal", "fact", 2.6, 0.98, "verified_test", True, True),
    ("≥90% read-path token cut", "decision", 2.4, 0.99, "operator_crud", True, True),
    ("federated_memory_topology", "belief", 4.1, 0.99, "operator_crud", True, True),
]
LAKE = LAKE[:1] + LAKE[1:]  # keep order: newest first
COLD = [("kokoro say voice", "idea", 1.1), ("Ed25519 contact pins", "fact", 1.6), ("blind relay sealed", "fact", 1.9),
        ("XP L1–L5 readiness", "idea", 1.4), ("watch-party sync", "idea", 1.2), ("OpenRouter pooled", "fact", 2.0),
        ("HITL accessibility gate", "decision", 2.2), ("WAL watermark per session", "fact", 1.8),
        ("belief_revision_schema", "fact", 2.4), ("dual_direction_retriever", "fact", 2.1), ("mcp_server tools", "fact", 1.5),
        ("auth = passkeys", "decision", 1.7), ("ed25519_key_rotation", "fact", 1.3), ("hub-and-spoke lake", "belief", 2.0),
        ("Antigravity hook", "fact", 1.6), ("compaction ≥ 80%", "decision", 1.4), ("time-travel as_of", "fact", 1.9),
        ("conversational REPL", "idea", 1.5), ("list-all, no truncation", "decision", 1.6), ("Rich / Textual", "fact", 1.0)]
LAKE = LAKE[1:-6] + [(a, b, c, 0.9, "agent_turn", False, False) for (a, b, c) in COLD] + LAKE[-6:]
AGES = ["now", "12m", "1h", "3h", "6h", "12h", "1d", "2d", "4d", "1w", "2w", "1mo", "bedrock"]

WINDOWS = [  # key, name, model, used, max, pct
    ("1", "claude-code-dev", "claude-sonnet-4-5", "168.4K", "200K", 0.842),
    ("2", "antigravity-3ad3", "gemini-4-argon", "301K", "1M", 0.30),
    ("3", "flash-swarm ×4", "gemini-2.5-flash", "552K", "1M", 0.55),
    ("4", "codex-main", "gpt-4o", "41.3K", "128K", 0.32),
]
WIN_STACK = ["fact", "belief", "decision", "idea", "fact", "belief", "fact", "decision", "belief", "idea", "fact",
             "belief", "conflict", "fact", "decision", "belief", "idea", "fact", "belief", "fact", "decision",
             "belief", "fact", "idea", "belief", "fact", "decision", "fact", "belief", "idea", "fact", "belief"]
WIN_LABELS = ["sqlite_wal…", "fed_memory…", "≥90% cut", "rotate=…", "auto-probe", "operator>…", "Railway…",
              "ship #13", "coin=credit", "⌘K bar", "pytest 48", "traj=sess", "capsule≤4K", "dedup .78",
              "Celadon", "PIRS local", "palace…", "Ed25519", "mint/ink", "AI-187"]


def brick(cv, x, y, w, item, state="hot", rows=2):
    """A block in the terminal: a coloured span of cells, 1–2 rows tall, glyph + label (+ meta row)."""
    label, cat, tok, conf, prov, pinned, hot = item
    hb, hf, cb, cf, gc = cv.t["cat"][cat]
    if state == "auto":
        state = "hot" if hot else "cold"
    if state == "hot":
        bgc, fgc = hb, hf
    elif state == "cold":
        bgc, fgc = cb, cf
    elif state == "selected":
        bgc, fgc = cv.t["ink"], cv.t["bg"]
    elif state == "hole":
        cv.box(x, y, w, rows, gc, "dashed")
        cv.put(x + 2, y + (rows - 1) // 2 if rows > 1 else y, "lifted", gc)
        return
    elif state == "ghost":
        cv.fill(x, y, w, rows, None, "░", gc)
        return
    cv.fill(x, y, w, rows, bgc)
    g = GLYPH[cat]
    lab = label if len(label) <= w - 4 else label[: max(1, w - 5)] + "…"
    cv.put(x + 1, y, g, gc if state == "selected" else fgc, bgc, True)
    cv.put(x + 3, y, lab, fgc, bgc, state in ("hot", "selected"))
    if rows > 1:
        meta = f"{tok:.1f}K  {conf:.2f}"
        if pinned:
            meta += "  ● pin"
        if w - 3 >= len(meta):
            cv.put(x + 3, y + 1, meta, mix(fgc, bgc, 0.3), bgc)
        elif w - 3 >= 4:
            cv.put(x + 3, y + 1, f"{tok:.1f}K", mix(fgc, bgc, 0.3), bgc)


def brick_width(item):
    return max(12, min(46, round(item[2] * 11)))  # 1 col ≈ 90 tok, clamped for legibility


def layout_wall(width, items):
    """Courses of bricks, left to right, newest course on top."""
    courses, cur, used = [], [], 0
    for it in items:
        bw = brick_width(it)
        if used + bw > width and cur:
            courses.append(cur)
            cur, used = [], 0
        cur.append((used, bw, it))
        used += bw + 1
    if cur:
        courses.append(cur)
    # stretch last brick in each course to close the course edge (masonry look)
    out = []
    for c in courses:
        end = c[-1][0] + c[-1][1]
        slack = width - end
        if slack > 0:
            c[-1] = (c[-1][0], c[-1][1] + slack, c[-1][2])
        out.append(c)
    return out


def chrome_header(cv, crumb, mode=None):
    t = cv.t
    cv.put(1, 0, "18:12", t["ink45"])
    cv.put(1, 1, "Context Palace", t["ink"], bold=True)
    cv.put(16, 1, crumb, t["ink45"])
    right = "LIVE  ·  context-palace tui"
    cv.put(COLS - len(right) - 1, 0, right, t["ink"], bold=False)
    cv.put(COLS - 6 - 1, 0, "", t["ink"])
    tabs = [("Palace", False), ("Blocks", True), ("Graph", False), ("List All", False)]
    x = COLS - 52
    for name, on in tabs:
        s = f" {name} "
        if on:
            cv.put(x, 1, s, t["bg"], t["ink"], True)
        else:
            cv.put(x, 1, s, t["ink45"])
        x += len(s) + 2
    if mode:
        cv.put(36, 1, f" {mode[0]} ", t["bg"], mode[1], True)
        cv.put(36 + len(mode[0]) + 3, 1, mode[2], t["ink"], bold=True)


def footer(cv, keys, path="~/.context_palace/context_lake.db"):
    t = cv.t
    y = ROWS - 1
    cv.put(1, y, "LIVE", t["ink"], bold=True)
    cv.put(7, y, "│", t["ink45"])
    cv.put(9, y, path, t["ink45"])
    x = 46
    for k, d in keys:
        cv.put(x, y, f"[{k}]", t["ink"], bold=True)
        cv.put(x + len(k) + 3, y, d, t["ink"])
        x += len(k) + 3 + len(d) + 2
    tail = "│  textual  │  200×54  │  UTF-8"
    cv.put(COLS - len(tail) - 1, y, tail, t["ink45"])


MAIN_KEYS = [("space", "Grab"), ("1-4", "Drop"), ("⏎", "Open"), ("s", "Summary"), ("i", "Inject"), ("p", "Pin"),
             ("x", "Evict"), ("f", "Filter"), ("t", "Time-Travel"), ("b", "Palace"), ("q", "Quit")]


def lake_panel(cv, sel_label="federated_memory_topology", lifted=None, x0=1, y0=3, w=121, h=44, incoming=True):
    t = cv.t
    cv.box(x0, y0, w, h, t["ink"], "round", "UNIVERSAL CONTEXT · blocks", "577 blocks · 1.18M tok · newest on top")
    # legend / filter row
    lx = x0 + 2
    for cat, n in [("belief", 214), ("idea", 131), ("decision", 88), ("fact", 135), ("conflict", 9)]:
        cv.put(lx, y0 + 1, GLYPH[cat], t["cat"][cat][4], bold=True)
        cv.put(lx + 2, y0 + 1, f"{cat} {n}", t["ink"])
        lx += len(f"{cat} {n}") + 5
    cv.put(x0 + w - 33, y0 + 1, "width = tokens · 1 col ≈ 100 tok", t["ink45"])
    cv.rule(x0 + 1, y0 + 2, w - 2)
    # wall
    wall_x = x0 + 11
    wall_w = w - 13
    courses = layout_wall(wall_w, LAKE)
    floor = y0 + h - 4
    yy = floor - 3 * len(courses) + 1
    top_of_stack = yy
    sel_pos = None
    # incoming block, still falling (newest extraction)
    inc = ("⌘K command bar", "idea", 1.6, 0.62, "agent_turn", False, True)
    fx = wall_x + 40
    if not incoming:
        fx = -100
    brick(cv, fx, y0 + 4, 20, inc, "hot")
    cv.put(fx + 21, y0 + 4, "← ingesting · turn 14 · claude-code-dev", t["ink45"])
    for gy in range(y0 + 6, top_of_stack - 1):
        cv.put(fx + 9, gy, "┊", t["cat"]["idea"][4])
    cv.put(fx + 8, top_of_stack - 2, "▼", t["cat"]["idea"][4], bold=True)
    for ci, course in enumerate(courses):
        age = AGES[min(ci, len(AGES) - 1)] if ci < len(courses) - 1 else "bedrock"
        cv.put(x0 + 2, yy, f"{age:>7}", t["ink45"])
        cv.put(x0 + 10, yy, "┤", t["ink16"])
        for (bx, bw, it) in course:
            st = "auto"
            if it[0] == sel_label:
                st = "selected"
                sel_pos = (wall_x + bx, yy, bw)
            if lifted and it[0] == lifted:
                st = "hole"
            brick(cv, wall_x + bx, yy, bw, it, st)
        yy += 3
    # gutter line
    for gy in range(top_of_stack, yy - 1):
        if cv.ch[gy][x0 + 10] == " ":
            cv.put(x0 + 10, gy, "│", t["ink16"])
    # scrollbar
    for sy in range(y0 + 4, y0 + h - 2):
        cv.put(x0 + w - 2, sy, "▐" if sy < y0 + 18 else "│", t["ink45"] if sy < y0 + 18 else t["ink16"])
    # sinking hint
    cv.put(x0 + 2, y0 + h - 2, "↓ new blocks fall in on top · older ones sink and cool · consensus is the bedrock",
           t["ink45"])
    return sel_pos


WELL_PATTERNS = [[10, 11], [7, 7, 7], [13, 8], [6, 15], [9, 12], [8, 6, 7], [12, 9], [5, 9, 7]]


def window_panel(cv, x0=123, y0=3, w=76, h=44, target=None, compacting=False):
    t = cv.t
    cv.box(x0, y0, w, h, t["ink"], "round", "CONTEXT WINDOWS · drop targets", "[m] refresh models")
    ww = 24
    wells = []
    for wi, (k, name, model, used, mx, pct) in enumerate(WINDOWS[:3]):
        wx = x0 + 2 + wi * (ww + 0)
        hot = pct >= 0.8
        is_t = target == k
        cv.put(wx + 1, y0 + 2, f"[{k}]", t["bg"] if is_t else t["ink"], t["ink"] if is_t else None, True)
        cv.put(wx + 5, y0 + 2, name[:ww - 6], t["ink"], bold=True)
        cv.put(wx + 1, y0 + 3, model[:ww - 2], t["ink45"])
        wy, wh = y0 + 5, h - 18
        style = "double" if is_t else ("heavy" if hot else "round")
        col = t["ink"] if is_t else (t["warn"] if hot else t["ink45"])
        cv.box(wx, wy, ww - 1, wh, col, style)
        inner_w, inner_h = ww - 3, wh - 2
        rows_filled = round(inner_h * pct)
        k_ = wi * 7
        for r_ in range(rows_filled):
            yy = wy + wh - 2 - r_
            xx = wx + 1
            pat = WELL_PATTERNS[(r_ + wi * 3) % len(WELL_PATTERNS)]
            cold = r_ < rows_filled - 7
            for j, bw in enumerate(pat):
                cat = WIN_STACK[k_ % len(WIN_STACK)]
                hb, hf, cb, cf, gc = t["cat"][cat]
                bgc, fgc = (cb, cf) if cold else (hb, hf)
                last = j == len(pat) - 1
                cv.fill(xx, yy, bw if last else bw - 1, 1, bgc)
                if not cold:
                    cv.put(xx, yy, GLYPH[cat], fgc, bgc, True)
                if bw >= 7 and not cold:
                    lab = WIN_LABELS[k_ % len(WIN_LABELS)]
                    lab = lab[: bw - 3]
                    cv.put(xx + 2, yy, lab, fgc, bgc)
                xx += bw
                k_ += 1
        # 80% compaction line (overlay rule) + marker on the frame
        ly = wy + wh - 2 - int(inner_h * 0.8)
        lc = t["warn"] if hot else t["ink45"]
        cv.rule(wx + 1, ly, inner_w, lc, dashed=True)
        if cv.bg[ly - 1][wx + ww - 6] is None:
            cv.put(wx + ww - 6, ly - 1, "80%", lc, bold=True)
        else:
            cv.put(wx + ww - 7, ly - 1, " 80% ", t["bg"], lc, True)
        if compacting and hot:
            top = wy + wh - 1 - rows_filled
            cv.fill(wx + 1, top, inner_w, 2, t["warn"], "▒", mix(t["warn"], t["bg"], 0.45))
            cv.put(wx + 2, top, " FUSING 2 ROWS… ", t["bg"], t["warn"], True)
            cv.put(wx + 2, top + 1, " → 1 capsule −31K ", t["bg"], t["warn"], True)
        fy = wy + wh
        cv.put(wx + 1, fy, f"{used} / {mx}", t["ink"], bold=True)
        cv.put(wx + ww - 6, fy, f"{round(pct * 100)}%".rjust(4), t["warn"] if hot else t["ink"], bold=True)
        bar_w = ww - 3
        filled = round(bar_w * pct)
        cv.put(wx + 1, fy + 1, "━" * filled, t["warn"] if hot else t["ink"])
        cv.put(wx + 1 + filled, fy + 1, "━" * (bar_w - filled), t["ink16"])
        if hot:
            cv.put(wx + 1, fy + 2, " COMPACT NOW ", t["bg"], t["warn"] if compacting else t["ink"], True)
        else:
            cv.put(wx + 1, fy + 2, "( HEALTHY )", t["ink45"])
        wells.append((wx, wy, ww, wh, rows_filled))
    # remaining windows, compact rows
    oy = y0 + h - 9
    cv.rule(x0 + 1, oy - 1, w - 2)
    for i, (k, name, model, used, mx, pct) in enumerate([("4", "codex-main", "gpt-4o", "41.3K", "128K", 0.32),
                                                          ("5", "ollama-qwen-32b", "qwen2.5-coder", "30.5K", "32.8K", 0.93)]):
        yy = oy + i
        hot = pct >= 0.8
        cv.put(x0 + 2, yy, f"[{k}]", t["ink"], bold=True)
        cv.put(x0 + 6, yy, f"{name:<17}{model:<15}", t["ink"])
        bar_w = 18
        filled = round(bar_w * pct)
        cv.put(x0 + 38, yy, "━" * filled, t["warn"] if hot else t["ink"])
        cv.put(x0 + 38 + filled, yy, "━" * (bar_w - filled), t["ink16"])
        cv.put(x0 + 57, yy, f"{round(pct * 100)}%", t["warn"] if hot else t["ink"], bold=True)
        cv.put(x0 + 62, yy, " COMPACT NOW " if hot else "( HEALTHY )", t["bg"] if hot else t["ink45"],
               t["ink"] if hot else None, hot)
    # next queue
    ny = y0 + h - 5
    cv.rule(x0 + 1, ny - 1, w - 2)
    cv.put(x0 + 2, ny, "NEXT", t["ink"], bold=True)
    cv.put(x0 + 7, ny, "suggested for [1] claude-code-dev  ·  [n] cycle  ·  space grab", t["ink45"])
    nx = x0 + 2
    for it, bw in [(LAKE[-4], 26), (LAKE[2], 22), (LAKE[-7], 23)]:
        brick(cv, nx, ny + 2, bw, it, "hot", rows=1)
        nx += bw + 1
    return wells


def inspector(cv, item, y=48, extra=None):
    t = cv.t
    label, cat, tok, conf, prov, pinned, hot = item
    cv.box(1, y, COLS - 2, 5, t["ink45"], "round", "SELECTED", "⏎ open · space grab · s summary · p pin")
    cv.put(3, y + 1, GLYPH[cat], t["cat"][cat][4], bold=True)
    cv.put(5, y + 1, cat.upper(), t["cat"][cat][4], bold=True)
    cv.put(5 + len(cat) + 2, y + 1, label, t["ink"], bold=True)
    cv.put(3, y + 2, f"conf {conf:.2f}   provenance {prov}   footprint {tok:.1f}K full / 0.4K summary   "
                     f"4 trajectories · 31 turns · 3 agents   valid_from Nov 12 14:21   rev #3", t["ink45"])
    cv.put(3, y + 3, extra or "“Each agent gets its own 1M working window, all backed by one shared SQLite WAL "
                              "bitemporal lake.”", t["ink"])


# ================================================================== screens
def screen_board(theme="light", compacting=False):
    cv = Canvas(theme)
    chrome_header(cv, "/  Blocks")
    sel = "federated_memory_topology"
    lake_panel(cv, sel, incoming=not compacting)
    window_panel(cv, compacting=compacting)
    inspector(cv, LAKE[-1])
    if compacting:
        t = cv.t
        ov = cv.overlay()
        tx, ty, tw = 30, 7, 70
        ov.box(tx, ty, tw, 6, t["warn"], "heavy", "COMPACTION · claude-code-dev", "[u] undo", bg=t["bg"])
        ov.put(tx + 2, ty + 1, "crossed 80% → fusing the 2 oldest rows into a capsule", t["ink"], bold=True)
        ov.put(tx + 2, ty + 2, "14 blocks → 1 capsule   −31K tok   84.2% → 68.7%", t["ink"])
        ov.put(tx + 2, ty + 3, "pinned blocks re-enter on top:", t["ink45"])
        ov.put(tx + 33, ty + 3, "◆ operator > user", t["cat"]["belief"][4], bold=True)
        ov.put(tx + 2, ty + 4, "capsule lands back in the lake as  ◆ claude-code-dev · Nov 13", t["ink45"])
    footer(cv, MAIN_KEYS)
    return cv


def screen_grab(theme="light"):
    cv = Canvas(theme)
    t = cv.t
    item = [it for it in LAKE if it[0] == "Tetris-style blocks"][0]
    chrome_header(cv, "/  Blocks", mode=("GRAB", t["cat"]["idea"][0], "Tetris-style blocks → [2] antigravity-3ad3"))
    lake_panel(cv, sel_label=None, lifted=item[0])
    wells = window_panel(cv, target="2")
    idea = t["cat"]["idea"]
    # ghost landing preview + drop column in well 2
    wx, wy, ww, wh, rf = wells[1]
    gy = wy + wh - 2 - rf
    cv.fill(wx + 1, gy, 21, 1, None, "░", idea[4])
    cv.fill(wx + 1, gy - 1, 21, 1, None, "░", idea[4])
    cv.put(wx + 3, gy - 1, " lands here ", t["bg"], idea[0], True)
    for yy in range(wy + 6, gy - 1):
        cv.put(wx + 1, yy, "┊", idea[4])
        cv.put(wx + 21, yy, "┊", idea[4])
    # find the hole to draw the carry trail
    hole = [b for b in cv.boxes if b[5] == "dashed"][0]
    ov = cv.overlay()
    fx, fy, fw = 149, 9, 23
    ty_ = hole[1] - 1
    for xx in range(hole[0] + 4, fx - 1, 2):
        if cv.bg[ty_][xx] is None:
            ov.put(xx, ty_, "·", idea[4], bold=True)
    for yy in range(fy + 2, ty_ + 1):
        ov.put(fx - 2, yy, "·", idea[4], bold=True)
    ov.fill(fx + 1, fy + 1, fw, 2, None, "░", t["ink45"])          # drop shadow
    brick(ov, fx, fy, fw, item, "hot")
    ov.put(fx, fy - 1, " carrying ", t["bg"], t["ink"], True)
    # drop readout panel inside the empty top of the lake
    rx, ry = 80, 9
    ov.box(rx, ry, 36, 8, idea[4], "round", "DROP PREVIEW", bg=t["bg"])
    ov.put(rx + 2, ry + 1, "target   [2] antigravity-3ad3", t["ink"], bold=True)
    ov.put(rx + 2, ry + 2, "full     +2.3K → 30.5%   ✓ fits", t["ink"])
    ov.put(rx + 2, ry + 3, "summary  +0.4K → 30.1%   [s]", t["ink45"])
    ov.put(rx + 2, ry + 4, "+rels    +6.1K → 30.9%   [⇧⏎]", t["ink45"])
    ov.put(rx + 2, ry + 5, "[1] claude-code-dev  ✕ 86.3%", t["warn"])
    ov.put(rx + 2, ry + 6, "mouse: drag, release on a well", t["ink45"])
    inspector(cv, item, extra="“What if every idea in the lake was a block you could pick up and drop into an agent's "
                              "window — like Tetris?”")
    footer(cv, [("1-5", "Target"), ("←→", "Cycle"), ("⏎", "Drop full"), ("s", "Drop summary"),
                ("⇧⏎", "Drop + relations"), ("esc", "Cancel")])
    return cv


def screen_open(theme="light"):
    base = screen_board(theme)
    base.dim(0.74)
    cv = base.overlay()
    t = cv.t
    item = LAKE[-1]
    mx, my, mw, mh = 18, 4, 164, 46
    cv.box(mx, my, mw, mh, t["ink"], "round", "BLOCK · federated_memory_topology", "esc close", bg=t["bg"])
    # ---- left column
    L = mx + 3
    cat = "belief"
    hb, hf, cb, cf, gc = t["cat"][cat]
    cv.put(L, my + 2, "◆ BELIEF", gc, bold=True)
    cv.put(L + 10, my + 2, "· d7db9dbea2 · rev #3 · ● pinned", t["ink45"])
    cv.fill(L, my + 4, 48, 3, hb)
    cv.put(L + 2, my + 5, "◆ federated_memory_topology", hf, hb, True)
    cv.put(L + 2, my + 6, "4.1K tok full  ·  0.4K summary", mix(hf, hb, 0.3), hb)
    yy = cv.wrap(L, my + 8, 50, "Each agent gets its own 1M working window, all backed by one shared SQLite WAL "
                                 "bitemporal lake.", t["ink"], True)
    yy += 1
    rows = [("confidence", "0.99"), ("provenance", "operator_crud"), ("valid_from", "Nov 12 · 14:21"),
            ("supersedes", "rev #2  “90% read-path savings”"), ("trajectories", "4 · 31 turns · 3 agents"),
            ("relations", "4 · 1 contested")]
    for k, v in rows:
        cv.put(L, yy, f"{k:<13}", t["ink45"])
        cv.put(L + 14, yy, v, t["ink"])
        yy += 1
    yy += 1
    cv.put(L, yy, "CONSENSUS", t["ink"], bold=True)
    yy += 1
    seg = [("operator", 22, "belief"), ("user", 12, "fact"), ("test", 9, "idea"), ("agents", 6, "decision")]
    xx = L
    for name, n, c in seg:
        cv.put(xx, yy, "█" * n, t["cat"][c][4])
        cv.put(xx, yy + 1, name, t["ink45"])
        xx += n
    yy += 3
    cv.rule(L, yy, 50)
    yy += 1
    cv.put(L, yy, " i  Inject → [1] claude-code-dev ▾ ", t["bg"], t["ink"], True)
    cv.put(L + 37, yy, "+4.1K", t["warn"], bold=True)
    yy += 1
    cv.put(L, yy, "    84.2% → 86.3% · over the 80% line", t["warn"])
    yy += 2
    for k, d in [("s", "inject summary (0.4K)"), ("p", "unpin"), ("t", "view as_of…"), ("u", "update"),
                 ("space", "grab block")]:
        cv.put(L, yy, f"[{k}]", t["ink"], bold=True)
        cv.put(L + len(k) + 3, yy, d, t["ink"])
        yy += 1
    # divider
    for y_ in range(my + 1, my + mh - 1):
        cv.put(mx + 56, y_, "│", t["ink16"])
    # ---- right column: tabs
    R = mx + 59
    tx = R
    for i, name in enumerate(["1 Context", "2 Trajectories", "3 Revisions", "4 Relations"]):
        s = f" {name} "
        if i == 1:
            cv.put(tx, my + 2, s, t["bg"], t["ink"], True)
        else:
            cv.put(tx, my + 2, s, t["ink45"])
        tx += len(s) + 2
    cv.rule(R, my + 3, mw - 62)
    cv.put(R, my + 4, "4 trajectories led here · ↑↓ select · ⏎ open session · space grab a turn as a block", t["ink45"])
    lanes = [
        ("claude-code-dev", "Nov 12 · S1388", "17 turns", [(4, "idea", "asked"), (16, "idea", "stated"),
                                                            (30, "decision", "decided"), (46, "belief", "stated"),
                                                            (60, "fact", "verified")]),
        ("antigravity-3ad3", "Nov 12 · argon", "14 turns", [(8, "idea", "asked"), (22, "fact", "stated"),
                                                             (38, "conflict", "contested"), (54, "belief", "stated")]),
        ("flash-swarm ×4", "Nov 13 · bench", "11 turns", [(20, "fact", "stated"), (34, "fact", "verified"),
                                                           (48, "fact", "verified")]),
        ("you (operator)", "Nov 13 · TUI [u]", "8 turns", [(44, "decision", "edited"), (62, "belief", "stated")]),
    ]
    ly = my + 6
    track_x = R + 20
    for li, (who, when, turns, evs) in enumerate(lanes):
        sel_lane = li == 0
        if sel_lane:
            cv.fill(R - 1, ly, mw - 62, 3, mix(t["ink16"], t["bg"], 0.4))
            cv.put(R - 1, ly, "▌", t["ink"])
            cv.put(R - 1, ly + 1, "▌", t["ink"])
        cv.put(R + 1, ly, who, t["ink"], bold=True)
        cv.put(R + 1, ly + 1, when, t["ink45"])
        cv.put(R + 1, ly + 2, turns + " ›", t["ink45"])
        cv.put(track_x, ly, "─" * 70 + "▶", t["ink16"])
        for (p, c, lab) in evs:
            hb_, hf_, *_ = t["cat"][c]
            cv.put(track_x + p, ly, f" {GLYPH[c]} ", hf_, hb_, True)
            cv.put(track_x + p, ly + 1, lab, t["ink45"])
        ly += 4
    cv.put(R + 1, ly, " ◆ all four converge → rev #3 · consensus 0.99 · supersedes rev #2 ", hf, hb, True)
    ly += 2
    # excerpt
    cv.box(R, ly, 58, 14, t["ink45"], "round", "TURN 14 · claude-code-dev · stated", bg=t["bg"])
    ey = cv.wrap(R + 2, ly + 2, 54, "“Let's keep one lake. Every agent window is just a view — the 1M budget is per "
                                     "agent, but the beliefs are shared and bitemporal, so we can always ask what was "
                                     "true at 14:21.”", t["ink"])
    ey += 1
    cv.put(R + 2, ey, "extracted → ◆ federated_memory_topology  conf 0.92", t["ink45"])
    cv.put(R + 2, ey + 1, "          → ■ sqlite_wal_bitemporal       fact", t["ink45"])
    cv.put(R + 2, ly + 12, "[⏎]", t["ink"], bold=True)
    cv.put(R + 6, ly + 12, "open session", t["ink"])
    cv.put(R + 21, ly + 12, "[space]", t["ink"], bold=True)
    cv.put(R + 29, ly + 12, "grab turn as block", t["ink"])
    # relations tree (same idiom as the GRAPH pane)
    RX2 = R + 61
    cv.box(RX2, ly, 41, 14, t["ink45"], "round", "RELATIONS · 1-hop", bg=t["bg"])
    tree = [("◆", "belief", "federated_memory_topology/", None),
            ("├─", None, "depends_on", ("■", "fact", "sqlite_wal_bitemp…")),
            ("├─", None, "configures", ("▲", "decision", "≥90% cut")),
            ("├─", None, "verified_by", ("■", "fact", "pytest 48 passed")),
            ("└─", None, "contested_by", ("✕", "conflict", "capsule ≤ 4K"))]
    ty_ = ly + 2
    for (pre, c, lab, tgt) in tree:
        if c:
            cv.put(RX2 + 2, ty_, pre, t["cat"][c][4], bold=True)
            cv.put(RX2 + 4, ty_, lab, t["ink"], bold=True)
        else:
            cv.put(RX2 + 2, ty_, pre, t["ink45"])
            cv.put(RX2 + 5, ty_, lab, t["ink45"])
            g_, c_, l_ = tgt
            cv.put(RX2 + 18, ty_, g_, t["cat"][c_][4], bold=True)
            cv.put(RX2 + 20, ty_, l_, t["ink"])
        ty_ += 2
    cv.fill(0, ROWS - 1, COLS, 1, t["bg"])
    footer(cv, [("i", "Inject"), ("s", "Summary"), ("1-4", "Tabs"), ("↑↓", "Lanes"), ("⏎", "Open session"),
                ("space", "Grab"), ("esc", "Back")])
    return base


# ------------------------------------------------------------------ build document
nodes[1] = {"id": 1, "name": "Context Palace v3 · Terminal blocks", "type": "page", "background": rgba("#cfd6cd"),
            "flows": [], "prototype": {"device": "None", "background": rgba("#1E1E1E"), "rotation": "portrait"},
            "guides": [], "children": [], "width": 0.0, "height": 0.0}

SCREENS = [
    ("T1 · Blocks view (light)", screen_board("light"), "Context Palace — context-palace tui  ·  [b] Blocks"),
    ("T2 · Grab & drop into a window", screen_grab("light"), "Context Palace — context-palace tui  ·  GRAB"),
    ("T3 · Block opened — context + trajectories", screen_open("light"), "Context Palace — context-palace tui  ·  ⏎ open"),
    ("T4 · Compaction (dark · Obsidian Mint)", screen_board("dark", compacting=True), "Context Palace — context-palace tui  ·  [k] dark"),
]
GW, GH = COLS * CW + 28 + 120, ROWS * CH + 58 + 140
for i, (name, cv, title) in enumerate(SCREENS):
    gx, gy = (i % 2) * GW, (i // 2) * GH
    n_text(1, name, gx, gy - 44, "#1c1c1c", True, size=22, lh=28, family="Inter")
    emit(cv, 1, name, gx, gy, title)

doc = {"format": "figcraft", "version": 1, "imageIndex": [], "name": "Context Palace v3 — Terminal blocks",
       "pages": [1], "nodes": {str(k): v for k, v in nodes.items()}, "next_id": _next[0], "styles": [],
       "variables": {"collections": [], "variables": []}, "current_page": 1, "document_colors": [], "comments": []}
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("document.json", json.dumps(doc))
print(OUT, len(nodes), "nodes")
