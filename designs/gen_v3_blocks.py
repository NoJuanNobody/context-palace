"""Generate Context Palace v3 'Tetris blocks' FigCraft design."""
import json, math, zipfile, os, random

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "context_palace_v3_blocks.figcraft")

nodes = {}
_next = [2]


def rgba(h, a=None):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255
    al = int(h[6:8], 16) / 255 if len(h) == 8 else 1.0
    if a is not None:
        al = a
    return {"r": r, "g": g, "b": b, "a": al}


def paint(h, a=None):
    return {"type": "solid", "color": rgba(h, a), "opacity": 1.0, "visible": True, "blend": "normal"}


def grad(c1, c2, vertical=True):
    return {"type": "linearGradient", "stops": [{"position": 0, "color": rgba(c1)}, {"position": 1, "color": rgba(c2)}]}


def stroke(w=1.0, dashes=None, align="inside"):
    return {"weight": w, "align": align, "sides": None, "cap_start": "none", "cap_end": "none",
            "join": "miter", "miter_limit": 4.0, "dashes": dashes or []}


def tf(x, y, rot=0.0):
    if not rot:
        return [1.0, 0.0, 0.0, 1.0, float(x), float(y)]
    r = math.radians(rot)
    return [math.cos(r), math.sin(r), -math.sin(r), math.cos(r), float(x), float(y)]


def add(parent, node):
    nid = _next[0]
    _next[0] += 1
    node["id"] = nid
    node["parent"] = parent
    nodes[nid] = node
    nodes[parent].setdefault("children", []).append(nid)
    return nid


def frame(parent, name, x, y, w, h, fill=None, line=None, lw=1.0, r=0, clip=False, dashes=None,
          shadow=None, opacity=None, rot=0.0, fills=None):
    n = {"name": name, "type": "frame", "children": [], "transform": tf(x, y, rot), "width": float(w),
         "height": float(h), "fills": fills if fills is not None else ([paint(fill)] if fill else []), "clip": clip}
    if line:
        n["strokes"] = [paint(line)]
        n["stroke"] = stroke(lw, dashes)
    if r:
        rr = r if isinstance(r, list) else [r] * 4
        n["corners"] = {"radii": [float(v) for v in rr], "smoothing": 0.6}
    if shadow:
        n["effects"] = shadow
    if opacity is not None:
        n["opacity"] = opacity
    return add(parent, n)


def rect(parent, name, x, y, w, h, fill=None, line=None, lw=1.0, r=0, dashes=None, opacity=None, fills=None,
         shadow=None):
    n = {"name": name, "type": "rectangle", "blend": "normal", "transform": tf(x, y), "width": float(w),
         "height": float(h), "fills": fills if fills is not None else ([paint(fill)] if fill else [])}
    if line:
        n["strokes"] = [paint(line)]
        n["stroke"] = stroke(lw, dashes)
    if r:
        rr = r if isinstance(r, list) else [r] * 4
        n["corners"] = {"radii": [float(v) for v in rr], "smoothing": 0.6}
    if opacity is not None:
        n["opacity"] = opacity
    if shadow:
        n["effects"] = shadow
    return add(parent, n)


def text(parent, s, x, y, size=12, color="#E6EDF3", weight="Regular", w=None, lh=None, ls=0.0, name=None,
         align="left", opacity=None, case="original"):
    lines = s.count("\n") + 1
    lhv = lh or round(size * 1.35)
    est_w = w or max(len(l) for l in s.split("\n")) * size * 0.58 + 2
    if w:
        # crude wrap estimate
        cpl = max(1, int(w / (size * 0.55)))
        lines = sum(max(1, math.ceil(len(l) / cpl)) for l in s.split("\n"))
    n = {"name": name or s[:40], "type": "text", "characters": s,
         "style": {"font_family": "Inter", "font_style": weight, "font_size": float(size),
                   "line_height": {"unit": "pixels", "value": float(lhv)},
                   "letter_spacing": {"unit": "pixels", "value": float(ls)}, "decoration": "none",
                   "case": case, "fills": None, "link": None},
         "auto_resize": "height" if w else "widthAndHeight", "blend": "normal", "transform": tf(x, y),
         "width": float(est_w), "height": float(lines * lhv), "fills": [paint(color)],
         "align_h": align,
         "child_layout": {"sizing_h": "fixed" if w else "hug", "sizing_v": "hug", "absolute": False,
                          "min_w": None, "max_w": None, "min_h": None, "max_h": None, "grid_column": None,
                          "grid_row": None, "grid_column_span": 0, "grid_row_span": 0}}
    if opacity is not None:
        n["opacity"] = opacity
    return add(parent, n)


def shadow(color="#000000", a=0.45, y=12, blur=28, spread=0):
    return [{"type": "dropShadow", "color": rgba(color, a), "offset": [0.0, float(y)], "radius": float(blur),
             "spread": float(spread), "blend": "normal", "show_behind": False, "visible": True}]


def glow(color, a=0.55, blur=18):
    return [{"type": "dropShadow", "color": rgba(color, a), "offset": [0.0, 0.0], "radius": float(blur),
             "spread": 0.0, "blend": "normal", "show_behind": False, "visible": True}]


# ---------------------------------------------------------------- palette
BG = "#070A10"
INK = "#0B0F17"
PANEL = "#0F1520"
PANEL2 = "#131B28"
LINE = "#1E293B"
LINE2 = "#2A3648"
TXT = "#E6EDF3"
MUTED = "#8B98A9"
DIM = "#5B677A"
MINT = "#10B981"
RED = "#F43F5E"

CAT = {
    "belief":   {"c": "#34D399", "hi": "#A7F3D0", "lo": "#047857", "label": "BELIEF"},
    "idea":     {"c": "#A78BFA", "hi": "#DDD6FE", "lo": "#6D28D9", "label": "IDEA"},
    "decision": {"c": "#FBBF24", "hi": "#FEF3C7", "lo": "#B45309", "label": "DECISION"},
    "fact":     {"c": "#38BDF8", "hi": "#BAE6FD", "lo": "#0369A1", "label": "FACT"},
    "conflict": {"c": "#FB7185", "hi": "#FECDD3", "lo": "#BE123C", "label": "CONFLICT"},
}

SHAPES = {
    "I2": [(0, 0), (1, 0)],
    "I3": [(0, 0), (1, 0), (2, 0)],
    "I4": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "I5": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)],
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "T": [(0, 0), (1, 0), (2, 0), (1, 1)],
    "T4": [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1)],
    "L": [(0, 0), (1, 0), (2, 0), (0, 1)],
    "J": [(0, 0), (1, 0), (2, 0), (2, 1)],
    "L4": [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1)],
    "J4": [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)],
    "S": [(1, 0), (2, 0), (0, 1), (1, 1)],
    "Z": [(0, 0), (1, 0), (1, 1), (2, 1)],
    "R6": [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)],
    "R8": [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1)],
    "P5": [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)],
    "U": [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1)],
    "D1": [(0, 0)],
}


def shape_dims(cells):
    return max(c[0] for c in cells) + 1, max(c[1] for c in cells) + 1


def block(parent, x, y, cat, shape, pitch=32, label=None, sub=None, state="default", name=None, rot=0.0,
          label_size=None, pin=False, opacity=None):
    """A tetromino-like context block. Row 0 is the label row."""
    cells = SHAPES[shape] if isinstance(shape, str) else shape
    cw, ch = shape_dims(cells)
    k = CAT[cat]
    gap = max(2, round(pitch * 0.07))
    eff = None
    if state == "dragging":
        eff = shadow("#000000", 0.6, 22, 36) + glow(k["c"], 0.35, 24)
    elif state == "selected":
        eff = glow(k["c"], 0.7, 20)
    g = frame(parent, name or f"Block · {k['label']} · {label or shape}", x, y, cw * pitch, ch * pitch,
              shadow=eff, rot=rot, opacity=0.38 if state == "superseded" else opacity)
    for (cx, cy) in cells:
        px, py = cx * pitch, cy * pitch
        s = pitch - gap
        if state == "ghost":
            rect(g, "ghost cell", px, py, s, s, line=k["hi"], lw=1.5, r=pitch * 0.16, dashes=[3, 2],
                 fills=[paint(k["c"], 0.28)])
            continue
        if state == "hole":
            rect(g, "vacated cell", px, py, s, s, line="#A78BFA", lw=1.2, r=pitch * 0.16, dashes=[4, 4],
                 fills=[paint("#A78BFA", 0.06)])
            continue
        base = k["c"]
        fills = [{"type": "gradient", "kind": "linear", "from": [0.5, 0.0], "to": [0.5, 1.0], "width": [-0.5, 0.0],
                  "opacity": 1.0, "visible": True, "blend": "normal",
                  "stops": [{"position": 0, "color": rgba(k["hi"] if state != "superseded" else base, 1)},
                            {"position": 0.18, "color": rgba(base)},
                            {"position": 1, "color": rgba(k["lo"])}]}]
        if state not in ("superseded",):
            fills[0]["stops"][2]["color"] = rgba(k["c"])
            fills[0]["stops"][2]["position"] = 0.55
            fills[0]["stops"].append({"position": 1, "color": rgba(k["lo"])})
        if state == "superseded":
            fills = [paint("#3B4558")]
        rect(g, "cell", px, py, s, s, fills=fills, line=None,
             lw=1.5, r=pitch * 0.16)
        # fuse with neighbours so the block reads as one piece
        cs = set(map(tuple, cells))
        mid = "#3B4558" if state == "superseded" else k["lo"]
        if (cx + 1, cy) in cs:
            rect(g, "seam h", px + s - 1, py, gap + 2, s, fills=fills)
        if (cx, cy + 1) in cs:
            rect(g, "seam v", px, py + s - 1, s, gap + 2, fill=mid)
        if {(cx + 1, cy), (cx, cy + 1), (cx + 1, cy + 1)} <= cs:
            rect(g, "seam x", px + s - 1, py + s - 1, gap + 2, gap + 2, fill=mid)
        # bevel highlight
        if pitch >= 18 and state != "superseded":
            rect(g, "bevel", px + s * 0.12, py + s * 0.1, s * 0.76, max(2, s * 0.09), fill="#FFFFFF",
                 r=s * 0.05, opacity=0.35)
        if state == "conflict":
            rect(g, "conflict edge", px, py, s, s, fill=None, line=RED, lw=2, r=pitch * 0.16)
    if label:
        row0 = sorted(c[0] for c in cells if c[1] == 0)
        lx = row0[0] * pitch
        fs = label_size or (11 if pitch >= 30 else 8.5 if pitch >= 20 else 7)
        tc = INK if state != "superseded" else "#C7D0DC"
        if state == "ghost":
            tc = k["c"]
        avail = len(row0) * pitch - pitch * 0.3 - gap
        maxc = int(avail / (fs * 0.6))
        lab_ = label if len(label) <= maxc else label[:max(1, maxc - 1)].rstrip() + "…"
        text(g, lab_, lx + pitch * 0.2, pitch * 0.2, size=fs, color=tc, weight="Bold", lh=round(fs * 1.15))
        if sub and pitch >= 34:
            text(g, sub, lx + pitch * 0.22, pitch * 0.2 + fs * 1.25 + 1, size=fs - 2, color=tc, weight="Medium",
                 opacity=0.75)
    if pin:
        px = (max(c[0] for c in cells if c[1] == 0)) * pitch + pitch - gap - 11
        rect(g, "pin dot", px, 4, 7, 7, fill=INK, r=3.5)
    return g


def seg_line(parent, x1, y1, x2, y2, color, w=1.5, opacity=None, name="edge"):
    L = math.hypot(x2 - x1, y2 - y1)
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return add(parent, {"name": name, "type": "rectangle", "blend": "normal", "transform": tf(x1, y1, -ang),
                        "width": float(L), "height": float(w), "fills": [paint(color)],
                        **({"opacity": opacity} if opacity is not None else {})})


def dots(parent, x1, y1, x2, y2, color, step=14, size=5, name="trail"):
    L = math.hypot(x2 - x1, y2 - y1)
    n = int(L / step)
    for i in range(n + 1):
        t = i / max(1, n)
        rect(parent, name, x1 + (x2 - x1) * t - size / 2, y1 + (y2 - y1) * t - size / 2, size, size, fill=color,
             r=size / 2, opacity=0.15 + 0.6 * t)


def grid_bg(parent, x, y, cols, rows, pitch, name="playfield"):
    f = frame(parent, name, x, y, cols * pitch, rows * pitch, fill="#0A0F18", line=LINE, r=8, clip=True)
    for c in range(1, cols):
        rect(f, "gv", c * pitch - 1, 0, 1, rows * pitch, fill="#FFFFFF", opacity=0.035)
    for r_ in range(1, rows):
        rect(f, "gh", 0, r_ * pitch - 1, cols * pitch, 1, fill="#FFFFFF", opacity=0.035)
    return f


def pack(cols, rows, items, fill_rows=None, prefer_bottom=True, seed=3, pre=None):
    """Greedy gravity packing; returns list of (col,row,item) with row 0 = top."""
    occ = [[False] * cols for _ in range(rows)]
    placed = []
    for (c, r_, it) in (pre or []):
        for cx, cy in SHAPES[it[2]]:
            occ[r_ + cy][c + cx] = True
        placed.append((c, r_, it))
    limit_top = rows - (fill_rows or rows)
    for it in items:
        cells = SHAPES[it[2]]
        cw, ch = shape_dims(cells)
        done = False
        for r_ in range(rows - ch, limit_top - 1, -1):
            for c in range(0, cols - cw + 1):
                if all(not occ[r_ + cy][c + cx] for cx, cy in cells):
                    # gravity: ensure it rests (something below or floor)
                    for cx, cy in cells:
                        occ[r_ + cy][c + cx] = True
                    placed.append((c, r_, it))
                    done = True
                    break
            if done:
                break
    return placed, occ


def fill_pack(cols, rows, fixed, fill_rows, fillers, cats_, seed=7, last=None):
    """Pack labeled items interleaved with unlabeled fillers until the zone is full."""
    rnd = random.Random(seed)
    items = list(fixed)
    pool = []
    for i in range(400):
        pool.append(("", cats_[rnd.randrange(len(cats_))], fillers[rnd.randrange(len(fillers))], "", False))
    seq = []
    fi = 0
    for it in items:
        seq.append(it)
        for _ in range(rnd.randint(0, 2)):
            seq.append(pool[fi]); fi += 1
    seq += pool[fi:]
    placed, occ = pack(cols, rows, seq, fill_rows=fill_rows, pre=last)
    return placed, occ


# ---------------------------------------------------------------- document
nodes[1] = {"id": 1, "name": "Context Palace v3 · Blocks", "type": "page", "background": rgba("#05070B"),
            "flows": [], "prototype": {"device": "None", "background": rgba("#1E1E1E"), "rotation": "portrait"},
            "guides": [], "children": [], "width": 0.0, "height": 0.0}

W, H = 1440, 960


def header(f, title, crumb):
    hb = frame(f, "Top bar", 0, 0, W, 64, fill="#0A0E15", line=LINE)
    # logo: mini tetromino
    lg = frame(hb, "Logo", 24, 20, 26, 26)
    for (cx, cy, c) in [(0, 0, "#34D399"), (1, 0, "#38BDF8"), (1, 1, "#A78BFA"), (0, 1, "#FBBF24")]:
        rect(lg, "logo cell", cx * 13, cy * 13, 11.5, 11.5, fill=c, r=2.5)
    text(hb, "Context Palace", 60, 20, 16, TXT, "Bold", ls=-0.2)
    text(hb, crumb, 196, 23, 12, DIM, "Medium")
    # search
    sb = frame(hb, "Search", 470, 14, 420, 36, fill=PANEL2, line=LINE2, r=10)
    text(sb, "⌕", 14, 8, 15, DIM)
    text(sb, "Search universal context — beliefs, ideas, decisions…", 36, 10, 12.5, DIM)
    kb = frame(sb, "kbd", 372, 8, 34, 20, fill="#1B2433", r=5)
    text(kb, "⌘K", 7, 3, 10.5, MUTED, "Semi Bold")
    # right: agent avatars + time travel
    tt = frame(hb, "Time travel", 1150, 14, 128, 36, fill=PANEL2, line=LINE2, r=10)
    rect(tt, "live dot", 14, 15, 7, 7, fill=MINT, r=3.5)
    text(tt, "LIVE · as_of now", 28, 10, 11.5, TXT, "Semi Bold")
    for i, c in enumerate(["#34D399", "#38BDF8", "#A78BFA"]):
        a = frame(hb, "agent avatar", 1296 + i * 26, 16, 32, 32, fill="#0A0E15", r=16)
        rect(a, "ring", 2, 2, 28, 28, fill=PANEL2, line=c, lw=2, r=14)
        text(a, ["C", "A", "F"][i], 11, 8, 12, c, "Bold")
    text(hb, "", 0, 0, 1)
    return hb


# ================================================================ FRAME 1 · BOARD
F1 = frame(1, "01 · Palace Board — drag blocks into context windows", 0, 0, W, H, fill=BG, clip=True)
header(F1, "Palace Board", "/  Board")

# filter chips + legend
chips_y = 80
cx = 24
for lab, cat, n in [("All", None, 577), ("Beliefs", "belief", 214), ("Ideas", "idea", 131), ("Decisions", "decision", 88),
                    ("Facts", "fact", 135), ("Conflicts", "conflict", 9)]:
    wch = (28 if cat else 13) + len(lab) * 7.4 + 6 + len(str(n)) * 6.6 + 14
    on = cat is None
    ch_ = frame(F1, f"Chip · {lab}", cx, chips_y, wch, 28, fill="#18212F" if on else PANEL, line=LINE2 if not on else "#3B4A60", r=14)
    if cat:
        rect(ch_, "swatch", 11, 9, 10, 10, fill=CAT[cat]["c"], r=2.5)
    text(ch_, lab, 28 if cat else 13, 6, 12, TXT if on else MUTED, "Semi Bold")
    text(ch_, str(n), (28 if cat else 13) + len(lab) * 7.4 + 6, 7, 10.5, DIM, "Medium")
    cx += wch + 8
lg_x = 760
for cat in ["belief", "idea", "decision", "fact", "conflict"]:
    rect(F1, "legend swatch", lg_x, chips_y + 9, 10, 10, fill=CAT[cat]["c"], r=2.5)
    text(F1, CAT[cat]["label"].title(), lg_x + 15, chips_y + 6, 11.5, MUTED, "Medium")
    lg_x += 15 + len(CAT[cat]["label"]) * 7 + 18
text(F1, "Block area = token footprint · 1 cell ≈ 512 tok", 1416 - 300, chips_y + 6, 11.5, DIM, "Medium", w=300, align="right")

# ---- Universal context lake (left)
LX, LY = 24, 124
lake = frame(F1, "Universal Context — the lake", LX, LY, 704, 760, fill=PANEL, line=LINE, r=14)
text(lake, "UNIVERSAL CONTEXT", 20, 18, 11, MUTED, "Bold", ls=1.4)
text(lake, "577 blocks · 1.18M tok · 5 agents feeding", 20, 36, 13, TXT, "Semi Bold")
seg = frame(lake, "View toggle", 494, 18, 190, 30, fill=PANEL2, line=LINE2, r=8)
rect(seg, "seg on", 3, 3, 62, 24, fill="#1F2A3B", r=6)
for i, l in enumerate(["Stack", "Graph", "Time"]):
    text(seg, l, 16 + i * 62, 7, 11.5, TXT if i == 0 else DIM, "Semi Bold")

LP = 40
LCOLS, LROWS = 16, 16
pf = grid_bg(lake, 32, 72, LCOLS, LROWS, LP, "Lake playfield")

lake_items = [
    ("federated_memory_topology", "belief", "R8", "4.1K", True),
    ("≥90% read-path token cut", "decision", "I5", "2.4K", True),
    ("sqlite_wal_bitemporal", "fact", "J4", "2.6K", False),
    ("dedup cos ≥ 0.78", "fact", "I4", "1.9K", False),
    ("Arena runs on user's Mac", "decision", "P5", "2.5K", False),
    ("Coin = AI-credit budget", "belief", "T4", "2.4K", False),
    ("Blocks feel like Tetris", "idea", "L4", "2.3K", False),
    ("operator > user > test", "belief", "I4", "1.8K", False),
    ("capsule ≤ 4K", "conflict", "T", "1.7K", False),
    ("Railway = manual up", "fact", "I3", "1.4K", False),
    ("auto-probe 32K–2M", "fact", "L", "1.9K", False),
    ("Celadon UI ships", "decision", "R6", "3.0K", False),
    ("rotate = compress", "idea", "I4", "1.8K", False),
    ("PIRS data local-only", "belief", "J", "1.6K", False),
    ("Kokoro voice", "idea", "I3", "1.2K", False),
    ("S3 for duel history", "idea", "S", "1.5K", False),
    ("pytest 48 pass", "fact", "I2", "0.9K", False),
    ("TinCan keys Ed25519", "fact", "I4", "1.7K", False),
    ("1M ctx argon", "fact", "O", "2.0K", False),
    ("exec needs abuse caps", "conflict", "I4", "1.8K", False),
    ("mint/ink theme", "decision", "Z", "1.3K", False),
    ("trajectories = sessions", "belief", "U", "2.2K", False),
    ("Linear AI-187", "fact", "I3", "1.1K", False),
    ("context = palace rooms", "idea", "T", "1.6K", False),
    ("gemini-2.5-flash swarm", "fact", "I4", "1.6K", False),
    ("ship w/ next release", "decision", "I3", "1.2K", False),
    ("dark default", "belief", "I2", "0.8K", False),
    ("WAL watermark", "fact", "D1", "", False),
    ("x", "idea", "D1", "", False),
    ("x", "belief", "I2", "", False),
]
lake_items = [it for it in lake_items if it[0] != "x"]
tet = [it for it in lake_items if it[0] == "Blocks feel like Tetris"]
lake_fixed = [it for it in lake_items if it not in tet]
placed, occ = fill_pack(LCOLS, LROWS, lake_fixed, 12, ["I2", "D1", "O", "I3", "T", "S", "Z", "L", "J"],
                        ["belief", "fact", "idea", "decision", "fact", "belief"], seed=11, last=[(10, 4, tet[0])])
drag_src = None
for (c, r_, it) in placed:
    lab, cat, shp, tok, pin = it
    cw, _ = shape_dims(SHAPES[shp])
    show = lab if (cw >= 3 and lab) else None
    if lab == "Blocks feel like Tetris":
        drag_src = (c, r_, shp)
        block(pf, c * LP, r_ * LP, cat, shp, LP, state="hole", name="Vacated slot (block being dragged)")
        continue
    st = "default"
    if cat == "conflict":
        st = "conflict"
    if lab == "dark default":
        st = "superseded"
    if lab == "federated_memory_topology":
        st = "selected"
    block(pf, c * LP, r_ * LP, cat, shp, LP, label=show, sub=(tok + " tok") if show and tok else None, state=st, pin=pin,
          opacity=None if lab else 0.42, name=None if lab else "Block · cold tier")

# falling newly ingested block at top
block(pf, 6 * LP, 1 * LP, "idea", "T", LP, label="⌘K command bar", sub="ingesting…", name="Incoming block (just extracted)")
rect(pf, "fall trail", 7 * LP + 16, 0, 6, LP * 0.9, fill="#A78BFA", opacity=0.3, r=3)
text(lake, "↓ new turns settle as blocks — recency floats up, consensus sinks to the bedrock", 32, 728, 11, DIM, "Medium")

# ---- Context windows (right)
RX = 760
text(F1, "CONTEXT WINDOWS", RX, 136, 11, MUTED, "Bold", ls=1.4)
text(F1, "Drop a block into a window to inject it into that agent's next turn", RX, 154, 13, TXT, "Semi Bold")

WP = 18
WCOLS, WROWS = 10, 30
wins = [
    ("claude-code-dev", "claude-sonnet-4-5 · 200K", 0.842, "168.4K / 200K", RED, "COMPACT NOW"),
    ("antigravity-3ad3", "gemini-4-argon · 1M", 0.30, "301K / 1M", MINT, "HEALTHY"),
    ("flash-swarm ×4", "gemini-2.5-flash · 1M", 0.55, "552K / 1M", "#38BDF8", "4 WORKERS"),
]
win_mix = ["I4", "T", "L", "R6", "I3", "J", "O", "S", "I5", "Z", "T4", "P5", "I2", "L4", "U", "J4", "R8", "I3", "T", "O",
           "I4", "L", "S", "I2", "J", "Z", "T", "I3", "O", "L4", "I4", "T", "R6", "J", "I2"]
cats = ["belief", "fact", "decision", "idea", "fact", "belief", "fact", "idea", "decision", "belief"]
win_ids = []
win_occ = []
for wi, (nm, model, pct, cap, col, badge) in enumerate(wins):
    wx = RX + wi * 222
    wy = 184
    card = frame(F1, f"Window · {nm}", wx, wy, 206, 700, fill=PANEL, line=col if wi == 1 else LINE,
                 lw=1.5 if wi == 1 else 1, r=14, shadow=glow(col, 0.25, 22) if wi == 1 else None)
    win_ids.append(card)
    rect(card, "agent dot", 16, 20, 8, 8, fill=col, r=4)
    text(card, nm, 30, 15, 13, TXT, "Bold")
    text(card, model, 16, 36, 11, MUTED, "Medium")
    bd = frame(card, "badge", 16, 58, len(badge) * 7 + 18, 20, fill=PANEL2, line=col, r=10)
    text(bd, badge, 9, 3.5, 9.5, col, "Bold", ls=0.6)
    well = grid_bg(card, 13, 90, WCOLS, WROWS, WP, "Window playfield")
    rows_fill = round(WROWS * pct)
    pl, wocc = fill_pack(WCOLS, WROWS, [], rows_fill, win_mix, cats, seed=5 + wi)
    win_occ.append(wocc)
    for (c, r_, it) in pl:
        block(well, c * WP, r_ * WP, it[1], it[2], WP)
    # compaction threshold at 80%
    ty = WROWS * WP * (1 - 0.8)
    rect(well, "80% compaction line", 0, ty, WCOLS * WP, 1.5, fill=RED if wi == 0 else "#F59E0B", opacity=0.9)
    lf_ = frame(well, "80% tag", WCOLS * WP - 78, ty - 16, 76, 15, fill="#0A0F18", r=4)
    text(lf_, "80% · compact", 4, 2, 9, RED if wi == 0 else "#F59E0B", "Bold")
    if wi == 0:
        # line clear flash on overflow rows
        top_row = WROWS - rows_fill
        rect(well, "Line-clear flash", 0, top_row * WP, WCOLS * WP, WP * 2, fill=RED, opacity=0.22)
        rect(well, "danger zone", 0, 0, WCOLS * WP, ty, fill=RED, opacity=0.06)
    # footer gauge
    text(card, cap, 16, 640, 13, TXT, "Bold")
    text(card, f"{round(pct * 100)}%", 160, 640, 13, col, "Bold", align="right")
    rect(card, "gauge track", 16, 664, 174, 6, fill="#1B2433", r=3)
    rect(card, "gauge fill", 16, 664, 174 * pct, 6, fill=col, r=3)
    if wi == 0:
        text(card, "⟳ compact 2 rows → capsule −31K", 16, 678, 10.5, RED, "Semi Bold")
    elif wi == 1:
        text(card, "drop here: +2.3K → 30.5%", 16, 678, 10.5, MINT, "Semi Bold")
    else:
        text(card, "drop: +2.3K → 55.2%", 16, 678, 10.5, MUTED, "Semi Bold")

# ghost landing preview in window 2
well2 = nodes[win_ids[1]]["children"]
well2_id = [c for c in well2 if nodes[c]["name"] == "Window playfield"][0]
occ2 = win_occ[1]
gc = 3
ghost_cells = SHAPES["L4"]
land = 0
for r_ in range(0, WROWS - 1):
    if all(not occ2[r_ + cy][gc + cx] for cx, cy in ghost_cells):
        land = r_
    else:
        break
gy = land * WP
block(well2_id, gc * WP, gy, "idea", "L4", WP, state="ghost", name="Ghost · landing preview")
rect(well2_id, "drop column highlight", gc * WP, 0, 4 * WP, gy, fill="#A78BFA", opacity=0.09)

# dragged block, tilted, crossing from lake to window
DX, DY = 1004, 300
if drag_src:
    hx_, hy_ = 56 + drag_src[0] * LP + 80, 196 + drag_src[1] * LP + 20
    dots(F1, hx_, hy_, DX + 20, DY + 30, "#A78BFA", step=16, size=5, name="drag trail")
block(F1, DX, DY, "idea", "L4", 40, label="Tetris-style blocks", sub="IDEA · 2.3K tok · 6 turns", state="dragging",
      rot=3, name="Dragging · Blocks feel like Tetris")
tip = frame(F1, "Drag tooltip", DX - 6, DY + 100, 252, 54, fill="#111827", line="#A78BFA", r=10, shadow=shadow(a=0.5, y=8, blur=18))
text(tip, "Inject into antigravity-3ad3", 12, 9, 12, TXT, "Bold")
text(tip, "full · 2.3K tok   ·   R rotate → summary 410 tok", 12, 29, 10.5, MUTED, "Medium")

# bottom hint bar
hb2 = frame(F1, "Hotkey bar", 24, 900, 1392, 40, fill="#0A0E15", line=LINE, r=10)
hx = 18
for k_, d_ in [("drag", "inject"), ("⏎", "open block"), ("R", "rotate = compress"), ("space", "pin"), ("⌫", "evict from window"),
               ("⇧ drag", "inject + relations"), ("T", "time-travel"), ("⌘K", "search")]:
    kw = len(k_) * 7 + 14
    kf = frame(hb2, f"key {k_}", hx, 9, kw, 22, fill="#1B2433", line=LINE2, r=5)
    text(kf, k_, 7, 4, 11, TXT, "Semi Bold")
    text(hb2, d_, hx + kw + 7, 12, 11.5, MUTED, "Medium")
    hx += kw + 7 + len(d_) * 6.6 + 22

# ================================================================ FRAME 2 · BLOCK OPENED
OX = W + 120
F2 = frame(1, "02 · Block opened — full context + trajectories", OX, 0, W, H, fill=BG, clip=True)
header(F2, "Block", "/  Board  /  federated_memory_topology")
# dimmed board behind
bgw = frame(F2, "Board (dimmed)", 24, 84, 1392, 856, fill=PANEL, r=14, opacity=0.25)
bgp = grid_bg(bgw, 20, 20, 30, 18, 40, "dim playfield")
pl, _ = pack(30, 18, [(a, b, c, d, e) for (a, b, c, d, e) in lake_items] * 2, fill_rows=13)
for (c, r_, it) in pl:
    block(bgp, c * 40, r_ * 40, it[1], it[2], 40)
rect(F2, "scrim", 0, 64, W, H - 64, fill="#05070B", opacity=0.55)

# sheet
S = frame(F2, "Block sheet", 120, 100, 1200, 820, fill="#0D131D", line="#24324A", r=18, shadow=shadow(a=0.7, y=30, blur=60))
# left column: the block hero
hero = frame(S, "Hero", 0, 0, 400, 820, fill="#0B1018", r=[18, 0, 0, 18])
text(hero, "BELIEF  ·  d7db9dbea2", 32, 32, 11, CAT["belief"]["c"], "Bold", ls=1.4)
block(hero, 32, 64, "belief", "R8", 84, label="federated_memory_topology", sub="", state="selected", label_size=15,
      name="Hero block", pin=True)
text(hero, "Each agent gets its own 1M working window, all backed by one shared SQLite WAL bitemporal lake.",
     32, 252, 17, TXT, "Semi Bold", w=336, lh=25)
# stat grid
stats = [("Confidence", "0.99"), ("Provenance", "operator_crud"), ("Footprint", "4.1K tok  (8 cells)"),
         ("Summary", "380 tok  (1 cell)"), ("Valid from", "Nov 12 · 14:21"), ("Revision", "#3 of 3")]
for i, (k_, v_) in enumerate(stats):
    sx = 32 + (i % 2) * 172
    sy = 370 + (i // 2) * 62
    sf = frame(hero, f"stat {k_}", sx, sy, 160, 52, fill=PANEL2, line=LINE, r=10)
    text(sf, k_.upper(), 12, 9, 9, DIM, "Bold", ls=1)
    text(sf, v_, 12, 26, 12.5, TXT, "Semi Bold")
# consensus bar
text(hero, "CONSENSUS", 32, 568, 9.5, DIM, "Bold", ls=1.2)
segs = [("operator", 0.45, "#34D399"), ("user", 0.25, "#38BDF8"), ("test", 0.18, "#A78BFA"), ("agents", 0.12, "#FBBF24")]
sx = 32
for lab, frac, c in segs:
    rect(hero, f"consensus {lab}", sx, 588, 336 * frac - 3, 8, fill=c, r=4)
    text(hero, lab, sx, 602, 10, MUTED, "Medium")
    sx += 336 * frac
# actions
btn = frame(hero, "Inject button", 32, 660, 336, 48, fill=MINT, r=12, shadow=glow(MINT, 0.4, 18))
text(btn, "Inject into  claude-code-dev  ▾", 20, 14, 14, "#04130D", "Bold")
text(btn, "+4.1K", 276, 15, 12.5, "#04130D", "Semi Bold", opacity=0.7)
b2 = frame(hero, "Inject summary", 32, 718, 164, 40, fill=PANEL2, line=LINE2, r=10)
text(b2, "↻ Inject summary", 14, 11, 12.5, TXT, "Semi Bold")
b3 = frame(hero, "Pin", 204, 718, 76, 40, fill=PANEL2, line=LINE2, r=10)
text(b3, "● Pinned", 12, 11, 12.5, CAT["belief"]["c"], "Semi Bold")
b4 = frame(hero, "Time travel", 288, 718, 80, 40, fill=PANEL2, line=LINE2, r=10)
text(b4, "◷ as_of", 14, 11, 12.5, TXT, "Semi Bold")
text(hero, "Window would go 84.2% → 86.3% — over compaction line", 32, 772, 11, "#F59E0B", "Medium")

# right column: tabs
RXs = 432
tabs = ["Full context", "Trajectories", "Revisions", "Relations"]
tx = RXs
for i, t_ in enumerate(tabs):
    tw = len(t_) * 7.6 + 24
    text(S, t_, tx + 12, 34, 13.5, TXT if i == 1 else MUTED, "Semi Bold")
    if i == 1:
        rect(S, "tab underline", tx + 8, 60, tw - 16, 2.5, fill=CAT["belief"]["c"], r=1.25)
    tx += tw + 6
rect(S, "tab rule", RXs, 63, 736, 1, fill=LINE)
text(S, "×", 1160, 26, 22, DIM, "Medium")

# trajectories: swimlanes
text(S, "4 trajectories led here · 31 turns · 3 agents", RXs, 84, 12.5, MUTED, "Medium")
lanes = [
    ("claude-code-dev", "Nov 12 · S1388", "#34D399", [(0.05, "q", "idea"), (0.22, "s", "idea"), (0.4, "d", "decision"), (0.62, "s", "belief"), (0.84, "v", "fact")]),
    ("antigravity-3ad3", "Nov 12 · gemini-4-argon", "#38BDF8", [(0.12, "q", "idea"), (0.34, "s", "fact"), (0.58, "r", "conflict"), (0.78, "s", "belief")]),
    ("flash-swarm ×4", "Nov 13 · bench", "#A78BFA", [(0.3, "s", "fact"), (0.5, "v", "fact"), (0.72, "v", "fact")]),
    ("you (operator)", "Nov 13 · TUI [u]", "#FBBF24", [(0.66, "u", "decision"), (0.9, "s", "belief")]),
]
LW_ = 736
for li, (who, when, col, evs) in enumerate(lanes):
    ly = 116 + li * 92
    lf = frame(S, f"Lane · {who}", RXs, ly, LW_, 80, fill="#0B1018", line=LINE, r=12)
    rect(lf, "lane accent", 0, 0, 3, 80, fill=col, r=[12, 0, 0, 12])
    text(lf, who, 18, 14, 12.5, TXT, "Bold")
    text(lf, when, 18, 34, 10.5, DIM, "Medium")
    text(lf, f"{len(evs) * 3 + 2} turns  ›", 18, 54, 10.5, col, "Semi Bold")
    track_x, track_w = 170, 540
    rect(lf, "track", track_x, 37, track_w, 2, fill=LINE2, r=1)
    for (p, kind, cat) in evs:
        ex = track_x + p * track_w
        block(lf, ex - 8, 30, cat, "I2" if kind in "sdu" else "D1", 16, name=f"turn block · {kind}")
        lab = {"q": "asked", "s": "stated", "d": "decided", "v": "verified", "r": "contested", "u": "edited"}[kind]
        text(lf, lab, ex - 8, 52, 9.5, MUTED, "Medium")
# merge flow into the block
mf = frame(S, "Converges into", RXs, 488, LW_, 56, fill="#0F1A16", line="#1F5141", r=12)
block(mf, 16, 16, "belief", "I3", 12)
text(mf, "All four converge → belief rev #3 · consensus 0.99 · supersedes rev #2 (\"90% read-path savings\")", 76, 19, 12, "#A7F3D0", "Semi Bold")

# selected turn excerpt (full context)
ex_ = frame(S, "Turn excerpt", RXs, 560, 456, 236, fill=PANEL2, line=LINE, r=12)
text(ex_, "TURN 14 · claude-code-dev · stated", 16, 14, 9.5, DIM, "Bold", ls=1)
text(ex_, "“Let's keep one lake. Every agent window is just a view —\nthe 1M budget is per agent, but the beliefs are shared and\nbitemporal, so we can always ask what was true at 14:21.”",
     16, 38, 13, TXT, "Medium", lh=21)
text(ex_, "extracted → federated_memory_topology (conf 0.92)\n          → sqlite_wal_bitemporal (fact)", 16, 120, 11, MUTED, "Medium", lh=17)
o2 = frame(ex_, "open trajectory", 16, 180, 168, 36, fill="#1B2433", line=LINE2, r=9)
text(o2, "Open full trajectory ↗", 14, 10, 12, TXT, "Semi Bold")
o3 = frame(ex_, "drag turn", 192, 180, 164, 36, fill="#1B2433", line=LINE2, r=9)
text(o3, "⠿ Drag turn as block", 14, 10, 12, TXT, "Semi Bold")

# relations mini-graph
rg = frame(S, "Relations", RXs + 472, 560, 264, 236, fill=PANEL2, line=LINE, r=12)
text(rg, "RELATIONS · 1-hop", 16, 14, 9.5, DIM, "Bold", ls=1)
CXc, CYc = 132, 122
nodes_ = [(24, 52, "fact", "I3", "depends_on"), (180, 52, "decision", "I2", "configures"),
          (24, 176, "fact", "I2", "verified_by"), (160, 176, "conflict", "I3", "contests")]
for (bx, by, cat, shp, lab) in nodes_:
    cw_, _ = shape_dims(SHAPES[shp])
    seg_line(rg, CXc, CYc, bx + cw_ * 10, by + 10, LINE2 if cat != "conflict" else "#7F1D2D", 1.5)
block(rg, CXc - 20, CYc - 20, "belief", "O", 20, state="selected", name="center")
for (bx, by, cat, shp, lab) in nodes_:
    block(rg, bx, by, cat, shp, 20)
    text(rg, lab, bx, by + 24, 9.5, MUTED, "Medium")

# ================================================================ FRAME 3 · BLOCK SYSTEM
F3 = frame(1, "03 · Block system — anatomy, states, mechanics", 0, H + 120, W, H, fill=BG, clip=True)
header(F3, "Block system", "/  Design system  /  Blocks")
text(F3, "Every idea or belief is a block.", 40, 96, 30, TXT, "Bold", ls=-0.6)
text(F3, "Color = what kind of thought it is. Area = how many tokens it costs. Shape = how it packs.",
     40, 138, 15, MUTED, "Medium")

# categories row
cy0 = 190
for i, (cat, shp, lab, desc) in enumerate([
        ("belief", "T4", "Belief", "Held true; has confidence + revisions"),
        ("idea", "L4", "Idea", "Proposed, not yet committed"),
        ("decision", "J4", "Decision", "Committed choice with an owner"),
        ("fact", "I4", "Fact", "Verified constraint or measurement"),
        ("conflict", "S", "Conflict", "Two sources disagree — needs consensus")]):
    cxx = 40 + i * 276
    card = frame(F3, f"Category · {lab}", cxx, cy0, 260, 190, fill=PANEL, line=LINE, r=14)
    block(card, 20, 22, cat, shp, 34, label=lab if shp != "S" else None)
    if shp == "S":
        text(card, "Conflict", 20 + 34 + 8, 30, 11, INK, "Bold")
    text(card, lab, 20, 112, 15, CAT[cat]["c"], "Bold")
    text(card, desc, 20, 136, 12, MUTED, "Medium", w=220, lh=17)

# size scale
sy0 = 410
ss = frame(F3, "Size scale", 40, sy0, 676, 230, fill=PANEL, line=LINE, r=14)
text(ss, "SIZE = TOKEN FOOTPRINT", 20, 18, 11, MUTED, "Bold", ls=1.4)
sx = 20
for shp, tok in [("D1", "≤ 512"), ("I2", "1K"), ("T", "2K"), ("P5", "2.5K"), ("R6", "3K"), ("R8", "4K+")]:
    cw, chh = shape_dims(SHAPES[shp])
    block(ss, sx, 60 + (2 - chh) * 26, "fact", shp, 26)
    text(ss, tok, sx, 128, 12, TXT, "Semi Bold")
    text(ss, f"{len(SHAPES[shp])} cell{'s' if len(SHAPES[shp]) > 1 else ''}", sx, 146, 10.5, DIM, "Medium")
    sx += cw * 26 + 26
text(ss, "Fidelity toggles footprint: full context ↔ summary. A 4K belief rotates down to a 1-cell summary capsule.",
     20, 180, 12, MUTED, "Medium", w=636, lh=17)

# states
st0 = frame(F3, "States", 732, sy0, 668, 230, fill=PANEL, line=LINE, r=14)
text(st0, "STATES", 20, 18, 11, MUTED, "Bold", ls=1.4)
for i, (st, lab) in enumerate([("default", "Default"), ("selected", "Selected"), ("dragging", "Dragging"),
                               ("ghost", "Drop preview"), ("superseded", "Superseded"), ("conflict", "Contested")]):
    bx = 20 + (i % 6) * 106
    block(st0, bx, 66, "belief" if st != "conflict" else "conflict", "T", 26, state=st,
          rot=-5 if st == "dragging" else 0)
    text(st0, lab, bx, 136, 12, TXT, "Semi Bold")
block(st0, 20, 166, "belief", "I2", 26, pin=True, label=None, name="Pinned")
text(st0, "Pinned — always re-injected after compaction", 84, 172, 12, MUTED, "Medium")

# mechanics
my0 = 660
text(F3, "MECHANICS — Tetris verbs, context meanings", 40, my0, 11, MUTED, "Bold", ls=1.4)
mech = [
    ("Drop", "Inject", "Release a block over a window; it lands at the top of that agent's next turn.", "drop"),
    ("Rotate  R", "Compress", "Rotate swaps full context for the summary capsule — the block shrinks.", "rotate"),
    ("Line clear", "Compaction", "When rows cross 80%, full rows fuse into one capsule block and free space.", "clear"),
    ("Hold  space", "Pin", "Pinned blocks survive every clear and re-enter after compaction.", "pin"),
    ("Next queue", "Suggested", "The palace pre-queues blocks relevant to what each agent is doing now.", "next"),
]
for i, (verb, mean, desc, kind) in enumerate(mech):
    mx = 40 + i * 276
    mc = frame(F3, f"Mechanic · {mean}", mx, my0 + 26, 260, 230, fill=PANEL, line=LINE, r=14)
    demo = frame(mc, "demo", 16, 16, 228, 96, fill="#0A0F18", line=LINE, r=10, clip=True)
    if kind == "drop":
        block(demo, 92, 10, "idea", "T", 16, state="dragging")
        rect(demo, "trail", 107, 0, 3, 10, fill="#A78BFA", opacity=0.4)
        block(demo, 92, 48, "idea", "T", 16, state="ghost")
        for c in range(14):
            if c not in (5, 6, 7):
                block(demo, 2 + c * 16, 78, cats[c % 10], "D1", 16)
        for c in (5, 7):
            block(demo, 2 + c * 16, 78, "fact", "D1", 16)
    elif kind == "rotate":
        block(demo, 20, 30, "belief", "R8", 16)
        text(demo, "→", 100, 34, 20, MUTED, "Bold")
        block(demo, 140, 38, "belief", "D1", 16)
        text(demo, "4.1K", 20, 70, 10, MUTED, "Semi Bold")
        text(demo, "380 tok", 140, 70, 10, MINT, "Semi Bold")
    elif kind == "clear":
        for r_ in range(3):
            for c in range(14):
                block(demo, 2 + c * 16, 46 + r_ * 16, cats[(c + r_) % 10], "D1", 16)
        rect(demo, "flash", 0, 46, 228, 32, fill="#FFFFFF", opacity=0.35)
        block(demo, 80, 14, "belief", "I4", 16, state="selected")
        text(demo, "capsule", 150, 16, 10, MINT, "Semi Bold")
    elif kind == "pin":
        block(demo, 30, 30, "belief", "O", 18, pin=True)
        text(demo, "survives clear ✓", 86, 40, 11, MINT, "Semi Bold")
    elif kind == "next":
        for j, (cat, shp) in enumerate([("fact", "I3"), ("decision", "T"), ("belief", "L")]):
            nf = frame(demo, "next slot", 12 + j * 72, 18, 64, 60, fill=PANEL2, line=LINE2, r=8)
            block(nf, 8, 18, cat, shp, 14)
    text(mc, verb, 16, 126, 12, MUTED, "Semi Bold")
    text(mc, mean, 16, 146, 17, TXT, "Bold")
    text(mc, desc, 16, 174, 12, MUTED, "Medium", w=228, lh=17)

# ---------------------------------------------------------------- write
doc = {"format": "figcraft", "version": 1, "imageIndex": [], "name": "Context Palace v3 — Blocks",
       "pages": [1], "nodes": {str(k): v for k, v in nodes.items()}, "next_id": _next[0], "styles": [],
       "variables": {"collections": [], "variables": []}, "current_page": 1, "document_colors": [], "comments": []}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("document.json", json.dumps(doc))
print(OUT, len(nodes), "nodes")
