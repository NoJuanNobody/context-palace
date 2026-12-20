"""
Disconnected spatial pill wall renderer for Session Context X-Ray.

Pure `CellGrid` layout, navigation, and Rich `Text` rendering (no Textual imports) so it can be
unit-tested directly and embedded inside `SessionXRayScreen`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text

from context_palace.block_detail import _wrap_lines
from context_palace.blocks import GLYPH, KIND_COLORS, CellGrid, _blend, _click_meta, _st, fmt_tokens


@dataclass
class PlacedPill:
    """One KnowledgePill placed at concrete wall coordinates."""

    pill: Any
    group_title: str
    x: int
    y: int
    w: int
    h: int
    row_idx: int
    col_idx: int


@dataclass
class PillWallLayout:
    """Spatial layout of grouped, disconnected KnowledgePills on a fixed-width wall."""

    placed: List[PlacedPill]
    groups: List[Tuple[str, int]]
    total_height: int
    width: int


def _pill_id(pill: Any) -> str:
    pid = getattr(pill, "pill_id", None)
    if pid:
        return str(pid)
    return str(getattr(pill, "title", "") or id(pill))


def _is_pill_tracked(pill: Any) -> bool:
    tracked_attr = getattr(pill, "tracked", None)
    if tracked_attr is not None:
        return bool(tracked_attr)
    return bool(getattr(pill, "tracked_node_id", None) or getattr(pill, "tracked_name", None))


def _pill_title(pill: Any) -> str:
    return str(getattr(pill, "tracked_name", None) or getattr(pill, "title", None) or _pill_id(pill)).strip()


def _pill_summary(pill: Any) -> str:
    summary = str(getattr(pill, "summary", None) or "").strip()
    if summary:
        return summary
    kind = str(getattr(pill, "kind", None) or "fact")
    tokens = int(getattr(pill, "tokens", 1) or 1)
    return f"{kind} · {fmt_tokens(tokens)}t"


def _pill_width(pill: Any, wall_width: int) -> int:
    """Adapt pill width (`min_w=26` up to `wall_width`) for 1-3 columns depending on wall width."""
    min_w = min(26, wall_width)
    title = _pill_title(pill)
    summary = _pill_summary(pill)
    desired = max(min_w, len(title) + 6, len(summary) + 6)

    w_3col = (wall_width - 2) // 3
    w_2col = (wall_width - 1) // 2

    if w_3col >= min_w and desired <= w_3col:
        return w_3col
    if w_2col >= min_w:
        if desired <= w_2col:
            return w_2col
        # Keep 2 columns on ~90-col walls when ~10-word titles fit cleanly across 2 wrapped lines.
        if len(title) <= 2 * max(1, w_2col - 6):
            return w_2col
    return max(min_w, min(wall_width, desired))


def layout_pill_wall(
    pills: Sequence[Any],
    width: int,
    *,
    filter_mode: str = "all",
) -> PillWallLayout:
    """Group pills by `pill.group` and pack left-to-right into 2- or 3-row spatial tiles."""
    wall_w = max(12, int(width))
    fmode = (filter_mode or "all").strip().lower()

    grouped: "OrderedDict[str, List[Any]]" = OrderedDict()
    for p in pills:
        tracked = _is_pill_tracked(p)
        if fmode == "tracked" and not tracked:
            continue
        if fmode == "ephemeral" and tracked:
            continue
        gtitle = str(getattr(p, "group", None) or "PILLS")
        grouped.setdefault(gtitle, []).append(p)

    placed: List[PlacedPill] = []
    groups: List[Tuple[str, int]] = []
    y = 0
    global_row = 0

    for gtitle, gpills in grouped.items():
        groups.append((gtitle, y))
        y += 2  # 1 header row + 1 blank/rule spacing row

        rows_of_pills: List[List[Tuple[Any, int]]] = []
        cur_row: List[Tuple[Any, int]] = []
        used = 0
        for p in gpills:
            pw = min(_pill_width(p, wall_w), wall_w)
            if cur_row and used + pw > wall_w:
                rows_of_pills.append(cur_row)
                cur_row = []
                used = 0
            cur_row.append((p, pw))
            used += pw + 1
        if cur_row:
            rows_of_pills.append(cur_row)

        for r_pills in rows_of_pills:
            row_h = 3 if any(len(_pill_title(p)) > max(1, pw - 6) for p, pw in r_pills) else 2
            x = 0
            for col_idx, (p, pw) in enumerate(r_pills):
                placed.append(
                    PlacedPill(
                        pill=p,
                        group_title=gtitle,
                        x=x,
                        y=y,
                        w=pw,
                        h=row_h,
                        row_idx=global_row,
                        col_idx=col_idx,
                    )
                )
                x += pw + 1
            global_row += 1
            y += row_h + 1  # 1-row vertical gap between pill rows

    total_height = max(0, y - 1) if placed else 0
    return PillWallLayout(placed=placed, groups=groups, total_height=total_height, width=wall_w)


def navigate_pill_wall(
    layout: PillWallLayout,
    current_pill_id: Optional[str],
    direction: str,
) -> Optional[str]:
    """Spatial arrow navigation over `PillWallLayout` (`left`, `right`, `up`, `down`, `first`, `last`)."""
    if not layout.placed:
        return None
    d = (direction or "").strip().lower()
    if d == "first":
        return _pill_id(layout.placed[0].pill)
    if d == "last":
        return _pill_id(layout.placed[-1].pill)

    cur: Optional[PlacedPill] = None
    if current_pill_id is not None:
        for pp in layout.placed:
            if _pill_id(pp.pill) == current_pill_id:
                cur = pp
                break
    if cur is None:
        return _pill_id(layout.placed[-1].pill if d in ("left", "up") else layout.placed[0].pill)

    rows: List[List[PlacedPill]] = []
    by_row: Dict[int, List[PlacedPill]] = {}
    for pp in layout.placed:
        if pp.row_idx not in by_row:
            bucket: List[PlacedPill] = []
            by_row[pp.row_idx] = bucket
            rows.append(bucket)
        by_row[pp.row_idx].append(pp)

    r_pos = next(i for i, r in enumerate(rows) if r[0].row_idx == cur.row_idx)
    row_pills = rows[r_pos]
    c_pos = next(i for i, pp in enumerate(row_pills) if _pill_id(pp.pill) == _pill_id(cur.pill))

    if d == "left":
        return _pill_id(row_pills[max(0, c_pos - 1)].pill)
    if d == "right":
        return _pill_id(row_pills[min(len(row_pills) - 1, c_pos + 1)].pill)
    if d in ("up", "down"):
        nr = r_pos - 1 if d == "up" else r_pos + 1
        if not 0 <= nr < len(rows):
            return _pill_id(cur.pill)
        mid = cur.x + cur.w / 2
        target_row = rows[nr]
        best = min(target_row, key=lambda pp: abs((pp.x + pp.w / 2) - mid))
        return _pill_id(best.pill)
    return _pill_id(cur.pill)


def _crop(s: str, max_w: int) -> str:
    if max_w <= 0:
        return ""
    return s if len(s) <= max_w else s[: max(0, max_w - 1)] + "…"


def render_pill_wall(
    layout: PillWallLayout,
    *,
    selected_pill_id: Optional[str],
    width: int,
    height: int,
    scroll: int = 0,
    mode: str = "dark",
    bg: str = "#0d1210",
    ink: str = "#d8e6df",
    ink45: str = "#7a9086",
    ink16: str = "#232e29",
    header_title: str = "",
) -> Tuple[Text, int]:
    """Render grouped, clickable KnowledgePills onto `CellGrid` with auto-scroll on selection."""
    w = max(12, int(width))
    h = max(3, int(height))
    g = CellGrid(w, h, Style(color=ink, bgcolor=bg))
    g.fill(0, 0, w, h, _st(ink, bg))

    body_top = 0
    if header_title:
        g.put(0, 0, _crop(header_title, w), _st(ink, bg, True))
        if h >= 5:
            g.put(0, 1, "─" * w, _st(ink16, bg))
            body_top = 2
        else:
            body_top = 1

    view_h = max(1, h - body_top)

    if not layout.placed:
        msg = "(no pills match this filter — press [f] filter or [w] raw)"
        g.put(1, min(h - 1, body_top + (1 if view_h > 2 else 0)), _crop(msg, max(1, w - 2)), _st(ink45, bg))
        return g.to_text(), 0

    max_scroll = max(0, layout.total_height - view_h)
    eff_scroll = max(0, min(int(scroll), max_scroll))

    if selected_pill_id is not None:
        sel = next((pp for pp in layout.placed if _pill_id(pp.pill) == selected_pill_id), None)
        if sel is not None:
            if sel.y < eff_scroll:
                eff_scroll = sel.y
            elif sel.y + sel.h > eff_scroll + view_h:
                eff_scroll = sel.y + sel.h - view_h
            eff_scroll = max(0, min(eff_scroll, max_scroll))

    has_visible_group_hdr = any(body_top <= body_top + (gy - eff_scroll) < h for _, gy in layout.groups)
    group_counts: Dict[str, Tuple[int, int]] = {}
    if has_visible_group_hdr:
        for pp in layout.placed:
            tot, trk = group_counts.get(pp.group_title, (0, 0))
            group_counts[pp.group_title] = (tot + 1, trk + (1 if _is_pill_tracked(pp.pill) else 0))

    for gtitle, gy in layout.groups:
        vy = body_top + (gy - eff_scroll)
        if body_top <= vy < h:
            tot, trk = group_counts.get(gtitle, (0, 0))
            cnt_txt = f"  {trk}/{tot} ●"
            if len(gtitle) + len(cnt_txt) <= w:
                g.put(0, vy, gtitle, _st(ink45, bg, True))
                g.put(len(gtitle), vy, cnt_txt, _st(ink45, bg))
            else:
                g.put(0, vy, _crop(gtitle, w), _st(ink45, bg, True))
        if body_top <= vy + 1 < h:
            g.put(0, vy + 1, "─" * w, _st(ink16, bg))

    palette_map = KIND_COLORS.get(mode, KIND_COLORS["dark"])

    for pp in layout.placed:
        if pp.y + pp.h <= eff_scroll or pp.y >= eff_scroll + view_h:
            continue
        pill = pp.pill
        pid = _pill_id(pill)
        raw_kind = str(getattr(pill, "kind", None) or "fact")
        kind = raw_kind if raw_kind in palette_map else "fact"
        hb, hf, cb, cf, gc = palette_map[kind]

        is_selected = selected_pill_id is not None and pid == selected_pill_id
        is_tracked = _is_pill_tracked(pill)
        dot = "●" if is_tracked else "○"

        if is_selected:
            bgc, fgc, glc = ink, bg, gc
        elif is_tracked:
            bgc, fgc, glc = hb, hf, hf
        else:
            bgc, fgc, glc = cb, cf, cf

        meta = _click_meta("select_pill", pid)
        for dy in range(pp.h):
            vy = body_top + (pp.y + dy - eff_scroll)
            if body_top <= vy < h:
                g.fill(pp.x, vy, pp.w, 1, _st(fgc, bgc, meta=meta))

        title = _pill_title(pill)
        summary = _pill_summary(pill)
        inner_tw = max(1, pp.w - 6)
        meta_w = max(1, pp.w - 4)
        bold_title = is_selected or is_tracked
        tlines = _wrap_lines(title, inner_tw, 2) if pp.h >= 3 else []

        vy0 = body_top + (pp.y - eff_scroll)
        if body_top <= vy0 < h:
            g.put(pp.x + 1, vy0, GLYPH.get(kind, "■"), _st(glc, bgc, True, meta))
            if pp.w >= 4:
                g.put(pp.x + pp.w - 2, vy0, dot, _st(fgc, bgc, True, meta))
            if pp.h >= 3:
                g.put(pp.x + 3, vy0, _crop(tlines[0], inner_tw), _st(fgc, bgc, bold_title, meta))
            else:
                g.put(pp.x + 3, vy0, _crop(title, inner_tw), _st(fgc, bgc, bold_title, meta))

        if pp.h >= 3:
            vy1 = body_top + (pp.y + 1 - eff_scroll)
            if body_top <= vy1 < h and len(tlines) > 1:
                g.put(pp.x + 3, vy1, _crop(tlines[1], inner_tw), _st(fgc, bgc, bold_title, meta))
            vy2 = body_top + (pp.y + 2 - eff_scroll)
            if body_top <= vy2 < h:
                dim = _blend(fgc, bgc, 0.28)
                g.put(pp.x + 3, vy2, _crop(summary, meta_w), _st(dim, bgc, meta=meta))
        else:
            vy1 = body_top + (pp.y + 1 - eff_scroll)
            if body_top <= vy1 < h:
                dim = _blend(fgc, bgc, 0.28)
                g.put(pp.x + 3, vy1, _crop(summary, meta_w), _st(dim, bgc, meta=meta))

    return g.to_text(), eff_scroll
