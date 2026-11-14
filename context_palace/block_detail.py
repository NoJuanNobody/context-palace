"""
Block Detail view model + pure CellGrid renderer for `BlockDetailScreen`.

Implements the v3 2-column, 4-tab modal inspector (`BLOCK · <name>`):
  - Left column: kind badge, header block card, scrubbed active belief/secret summary,
    bitemporal metadata (`valid_from`, `supersedes`, trajectory & relation counts),
    stacked `CONSENSUS` provenance bar (`operator`, `user`, `test`, `agents`),
    and clickable target-window injection + actions menu.
  - Right column: 4 switchable tabs (`1 Context`, `2 Trajectories`, `3 Revisions`,
    `4 Relations`), with interactive trajectory lanes, convergence banner, selected
    `TURN <n>` quote card, and `RELATIONS · 1-hop` tree.

Pure functions only (no Textual imports) so the model & layout are unit testable.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text

from context_palace.blocks import (
    COMPACT_AT,
    GLYPH,
    KIND_COLORS,
    WARN,
    CellGrid,
    Well,
    _blend,
    _click_meta,
    _st,
    estimate_tokens,
    fmt_tokens,
    kind_for,
)
from context_palace.secrets import format_secret_block_line, parse_secret_block_value, scrub_text
from context_palace.summarizer import summarize_concept
from context_palace.transcript_context import ChatTurnContext, resolve_surrounding_chat

OK_COLOR: Dict[str, str] = {"light": "#2f7a57", "dark": "#5fbf92"}
DETAIL_TABS: Tuple[str, ...] = ("1 Context", "2 Trajectories", "3 Revisions", "4 Relations")

PROVENANCE_BUCKETS: Tuple[Tuple[str, str], ...] = (
    ("operator", "belief"),
    ("user", "fact"),
    ("test", "idea"),
    ("agents", "decision"),
)

_PROVENANCE_WEIGHT: Dict[str, float] = {
    "operator_crud": 1.0,
    "manual": 1.0,
    "user_explicit": 0.9,
    "verified_test": 0.85,
    "agent_turn": 0.55,
    "model_inference": 0.45,
}


# --------------------------------------------------------------------------- data model
@dataclass
class DetailEvent:
    revision_id: str
    rev_num: int
    turn_id: int
    agent_id: str
    kind: str
    verb: str
    value: str
    confidence: float
    provenance_type: str
    timestamp: float
    valid_to: Optional[float] = None
    superseded_by: Optional[str] = None
    extracted: List[Tuple[str, str, str]] = field(default_factory=list)
    chat_context: List[ChatTurnContext] = field(default_factory=list)
    chat_source: str = "none"


@dataclass
class TrajectoryLane:
    agent_id: str
    display_name: str
    subtitle: str
    turns_label: str
    events: List[DetailEvent] = field(default_factory=list)


@dataclass
class DetailRelation:
    edge_id: str
    relation_type: str
    direction: str  # "out" | "in"
    other_id: str
    other_name: str
    other_kind: str
    weight: float
    source_agent_id: str
    valid_from: float
    active: bool = True


@dataclass
class ConsensusSegment:
    label: str
    kind: str
    count: int
    weight: float
    pct: float


@dataclass
class BlockDetailModel:
    node_id: str
    short_id: str
    canonical_name: str
    category: str
    kind: str
    pinned: bool
    confidence: float
    tombstoned: bool
    full_value: str
    raw_secret_meta: Optional[Dict[str, Any]]
    short_topic: str
    plain_english: str
    full_tokens: int
    summary_tokens: int
    neighborhood_tokens: int
    rev_count: int
    active_rev_num: int
    provenance: str
    valid_from: float
    supersedes_label: str
    revisions: List[DetailEvent]
    lanes: List[TrajectoryLane]
    total_turns: int
    agent_count: int
    convergence_banner: str
    contested: bool
    contested_count: int
    conflicts: List[Any]
    relations: List[DetailRelation]
    historical_relations: List[DetailRelation]
    consensus_segments: List[ConsensusSegment]
    active_windows: List[Tuple[Well, str]]
    wells: List[Well]
    target_well: Optional[Well]
    db_path: str = ""
    mode_label: str = "LIVE"
    as_of: Optional[float] = None
    capsule_preview: str = ""
    active_chat_context: List[ChatTurnContext] = field(default_factory=list)
    active_chat_source: str = "none"


# --------------------------------------------------------------------------- helpers
def fmt_dt(ts: float) -> str:
    """Format unix timestamp as compact v3 date/time (`Nov 12 · 14:21`)."""
    if not ts or ts <= 0:
        return "—"
    try:
        return datetime.datetime.fromtimestamp(float(ts)).strftime("%b %d · %H:%M")
    except Exception:
        return "—"


def _count_word(n: int) -> str:
    return {0: "no", 1: "one", 2: "both", 3: "all three", 4: "all four"}.get(n, f"all {n}")


def _wrap_lines(text: str, width: int, max_lines: Optional[int] = None) -> List[str]:
    """Word-wrap `text` into `<= width` columns, breaking long unbroken tokens safely."""
    w = max(8, width)
    out: List[str] = []
    for para in (text or "").splitlines() or [""]:
        words = para.split(" ")
        line = ""
        for wd in words:
            if not wd:
                continue
            while len(wd) > w:
                if line:
                    out.append(line)
                    line = ""
                out.append(wd[:w])
                wd = wd[w:]
            if not wd:
                continue
            cand = f"{line} {wd}" if line else wd
            if len(cand) <= w:
                line = cand
            else:
                out.append(line)
                line = wd
        if line or not out:
            out.append(line)
    if max_lines is not None and max_lines > 0 and len(out) > max_lines:
        trimmed = out[:max_lines]
        last = trimmed[-1]
        trimmed[-1] = (last[: w - 1] + "…") if len(last) >= w else (last + "…")
        return trimmed
    return out or [""]


def _provenance_bucket(provenance_type: str) -> str:
    p = (provenance_type or "").strip().lower()
    if p in ("operator_crud", "manual", "operator", "ui"):
        return "operator"
    if p in ("user_explicit", "user"):
        return "user"
    if p in ("verified_test", "test", "pytest"):
        return "test"
    return "agents"


def _event_kind_and_verb(
    rev: Any,
    is_losing: bool,
    category: str,
    prior_same_agent: int,
) -> Tuple[str, str]:
    if is_losing:
        return "conflict", "contested"
    prov = (getattr(rev, "provenance_type", "") or "").strip().lower()
    if prov == "verified_test":
        return "fact", "verified"
    if prov == "operator_crud":
        return ("decision", "edited") if prior_same_agent > 0 else ("belief", "stated")
    if prov == "user_explicit":
        return ("decision", "decided") if category == "decision" else ("belief", "stated")
    val = getattr(rev, "value", "") or ""
    if "?" in val:
        return "idea", "asked"
    if category == "decision":
        return "decision", "decided"
    if category == "task":
        return "idea", "stated"
    if float(getattr(rev, "confidence", 0.0) or 0.0) >= 0.92 and prior_same_agent > 0:
        return "fact", "verified"
    return kind_for(category), "stated"


def _short_model_or_tag(agent_id: str, session_by_id: Dict[str, Any], rev_ts: float, revs: Sequence[Any]) -> str:
    date_part = datetime.datetime.fromtimestamp(float(rev_ts)).strftime("%b %d") if rev_ts > 0 else "recent"
    sess = session_by_id.get(agent_id)
    if sess is not None:
        mdl = (getattr(sess, "model_label", "") or getattr(sess, "model_id", "") or "").strip()
        if mdl.startswith("claude-") and len(mdl) > 10:
            mdl = mdl[len("claude-"):]
        if mdl:
            return f"{date_part} · {mdl}"[:20]
    prov = getattr(revs[-1], "provenance_type", "") if revs else ""
    tag = {
        "operator_crud": "TUI [u]",
        "user_explicit": "user",
        "verified_test": "pytest",
        "agent_turn": "session",
        "model_inference": "model",
    }.get(prov, prov or "lake")
    return f"{date_part} · {tag}"[:20]


def _layout_event_positions(count: int, track_w: int) -> List[int]:
    """Place `count` badges monotonically inside `[0, max(0, track_w - 6)]` without overlap."""
    if count <= 0:
        return []
    usable = max(1, track_w - 6)
    if count == 1:
        return [min(usable, max(2, usable // 3))]
    step = max(6, usable // max(1, count))
    # If tight, pack at regular stride inside usable range
    if (count - 1) * 5 > usable:
        stride = max(1, usable // max(1, count - 1))
        return [min(usable, i * stride) for i in range(count)]
    margin = max(2, min(6, usable // (count + 2)))
    span = max(1, usable - margin * 2)
    positions: List[int] = []
    for i in range(count):
        p = margin + round(i * span / max(1, count - 1))
        if positions and p < positions[-1] + 5:
            p = min(usable, positions[-1] + 5)
        positions.append(p)
    # Shift backward if trailing elements collided at usable cap
    for i in range(len(positions) - 2, -1, -1):
        if positions[i] > positions[i + 1] - 4 and positions[i + 1] >= 4:
            positions[i] = max(0, positions[i + 1] - 4)
    return positions


# --------------------------------------------------------------------------- model builder
def build_detail_model(
    lake: Any,
    node_id_or_name: str,
    wells: Sequence[Well] = (),
    target_well: Optional[Well] = None,
    db_path: str = "",
    as_of: Optional[float] = None,
    mode_label: str = "LIVE",
    capsule_preview: str = "",
) -> Optional[BlockDetailModel]:
    """Assemble a complete `BlockDetailModel` from `ContextLake` state."""
    node = lake.get_concept(node_id_or_name, include_tombstoned=True)
    if node is None:
        return None

    conflicts = list(lake.list_conflict_events(node.node_id)) if hasattr(lake, "list_conflict_events") else []
    history = list(lake.get_belief_history(node.node_id)) if hasattr(lake, "get_belief_history") else []
    edges = list(lake.list_edges(node.node_id, active_only=False)) if hasattr(lake, "list_edges") else []
    all_nodes = list(lake.list_concepts(include_tombstoned=True)) if hasattr(lake, "list_concepts") else [node]
    by_id: Dict[str, Any] = {n.node_id: n for n in all_nodes}

    losing_rev_ids = {getattr(c, "losing_revision_id", "") for c in conflicts}
    active_conflicts = any(getattr(e, "relation_type", "") == "conflicts_with" and getattr(e, "valid_to", None) is None for e in edges)
    contested = bool(conflicts) or active_conflicts
    node_kind = kind_for(node.category, conflicted=bool(conflicts))

    # Synthesize initial revision when test fixtures create bare ConceptNodes directly
    if not history:
        class _SyntheticRev:
            def __init__(self, n: Any) -> None:
                self.revision_id = f"rev_{n.node_id[:8]}"
                self.node_id = n.node_id
                self.value = n.active_value
                self.confidence = n.confidence
                self.source_agent_id = n.source_agent_id or "system"
                self.provenance_type = "operator_crud"
                self.turn_id = 1
                self.valid_from = float(n.updated_at or n.created_at or 0.0)
                self.valid_to = None
                self.superseded_by = None

        history = [_SyntheticRev(node)]

    # Build relations first so TURN cards can show 1 linked extracted concept
    active_rels: List[DetailRelation] = []
    hist_rels: List[DetailRelation] = []
    neighbor_tokens = 0
    for e in edges:
        out_dir = e.source_id == node.node_id
        other_id = e.target_id if out_dir else e.source_id
        other = by_id.get(other_id)
        if other is not None:
            o_name = other.canonical_name
            o_conf = getattr(e, "relation_type", "") == "conflicts_with"
            o_kind = kind_for(other.category, conflicted=o_conf)
            if e.valid_to is None:
                o_txt = " ".join(x for x in (other.canonical_name, other.active_value, getattr(other, "summary", "")) if x)
                neighbor_tokens += estimate_tokens(o_txt)
        else:
            o_name = other_id[:12]
            o_kind = "fact"
        rel_obj = DetailRelation(
            edge_id=e.edge_id,
            relation_type=e.relation_type,
            direction="out" if out_dir else "in",
            other_id=other_id,
            other_name=o_name,
            other_kind=o_kind,
            weight=float(getattr(e, "weight", 1.0) or 1.0),
            source_agent_id=getattr(e, "source_agent_id", "system"),
            valid_from=float(getattr(e, "valid_from", 0.0) or 0.0),
            active=(getattr(e, "valid_to", None) is None),
        )
        if rel_obj.active:
            active_rels.append(rel_obj)
        else:
            hist_rels.append(rel_obj)

    # Convert BeliefRevisions into DetailEvents (chronological)
    revisions: List[DetailEvent] = []
    seen_per_agent: Dict[str, int] = {}
    for idx, r in enumerate(history, start=1):
        aid = getattr(r, "source_agent_id", "") or "system"
        prior_cnt = seen_per_agent.get(aid, 0)
        seen_per_agent[aid] = prior_cnt + 1
        is_losing = getattr(r, "revision_id", "") in losing_rev_ids
        ev_kind, verb = _event_kind_and_verb(r, is_losing, node.category, prior_cnt)
        safe_val = scrub_text(getattr(r, "value", "") or "")
        extracted: List[Tuple[str, str, str]] = [
            (node_kind, node.canonical_name, f"conf {float(getattr(r, 'confidence', 0.0)):.2f}")
        ]
        # Attach up to 1 relevant related concept from the same agent or active graph
        peer_rel = next((rel for rel in active_rels if rel.source_agent_id == aid), active_rels[0] if active_rels else None)
        if peer_rel is not None:
            extracted.append((peer_rel.other_kind, peer_rel.other_name, peer_rel.relation_type))
        revisions.append(
            DetailEvent(
                revision_id=str(getattr(r, "revision_id", f"rev_{idx}")),
                rev_num=idx,
                turn_id=int(getattr(r, "turn_id", 0) or idx),
                agent_id=aid,
                kind=ev_kind,
                verb=verb,
                value=safe_val,
                confidence=float(getattr(r, "confidence", node.confidence) or 0.0),
                provenance_type=str(getattr(r, "provenance_type", "agent_turn") or "agent_turn"),
                timestamp=float(getattr(r, "valid_from", 0.0) or 0.0),
                valid_to=getattr(r, "valid_to", None),
                superseded_by=getattr(r, "superseded_by", None),
                extracted=extracted,
            )
        )

    active_rev = next((ev for ev in reversed(revisions) if ev.valid_to is None), revisions[-1])
    active_idx = revisions.index(active_rev)

    # Resolve +/-2 turns of surrounding conversational chat context (cached per agent+turn)
    chat_cache: Dict[Tuple[str, int, str], Tuple[List[ChatTurnContext], str]] = {}
    for ev in revisions:
        ckey = (ev.agent_id, ev.turn_id, ev.value[:80])
        if ckey not in chat_cache:
            chat_cache[ckey] = resolve_surrounding_chat(
                lake=lake,
                agent_id=ev.agent_id,
                turn_id=ev.turn_id,
                value_hint=ev.value,
                window=2,
            )
        ev.chat_context, ev.chat_source = chat_cache[ckey]
    if active_idx > 0:
        prev = revisions[active_idx - 1]
        prev_sn = prev.value.replace("\n", " ").strip()
        if len(prev_sn) > 22:
            prev_sn = prev_sn[:21] + "…"
        supersedes_label = f'rev #{prev.rev_num}  “{prev_sn}”'
    else:
        supersedes_label = "— (initial rev)"

    # Build TrajectoryLanes grouped by source_agent_id
    wells_list = list(wells)
    session_by_id: Dict[str, Any] = {w.agent_id: w for w in wells_list}
    grouped: Dict[str, List[DetailEvent]] = {}
    for ev in revisions:
        grouped.setdefault(ev.agent_id, []).append(ev)

    # Order lanes cleanly: most recently active or matching target window first
    target_aid = target_well.agent_id if target_well is not None else None

    def _lane_sort_key(item: Tuple[str, List[DetailEvent]]) -> Tuple[int, float, str]:
        aid, evs = item
        is_tgt = 0 if aid == target_aid else 1
        return (is_tgt, -max(e.timestamp for e in evs), aid)

    lanes: List[TrajectoryLane] = []
    for aid, evs in sorted(grouped.items(), key=_lane_sort_key):
        disp = f"you ({aid})" if aid in ("operator", "operator_cli", "tui", "cli", "user") and not aid.startswith("you") else aid
        sub = _short_model_or_tag(aid, session_by_id, evs[0].timestamp, [history[e.rev_num - 1] for e in evs])
        distinct_turns = sorted({e.turn_id for e in evs if e.turn_id > 0})
        max_t = max(distinct_turns) if distinct_turns else len(evs)
        if len(evs) == 1 and max_t <= 1:
            tlbl = "1 turn"
        elif len(distinct_turns) > 1:
            tlbl = f"{len(evs)} turns (t{distinct_turns[-1]})"
        elif max_t > len(evs):
            tlbl = f"{max_t} turns"
        else:
            tlbl = f"{len(evs)} turns"
        lanes.append(TrajectoryLane(agent_id=aid, display_name=disp, subtitle=sub, turns_label=tlbl, events=evs))

    total_turns = sum(len({e.turn_id for e in ln.events if e.turn_id > 0}) or len(ln.events) for ln in lanes)

    # Consensus stacked bar across the 4 design buckets
    bucket_counts = {b: 0 for b, _ in PROVENANCE_BUCKETS}
    bucket_weights = {b: 0.0 for b, _ in PROVENANCE_BUCKETS}
    for ev in revisions:
        b = _provenance_bucket(ev.provenance_type)
        bucket_counts[b] += 1
        w_base = _PROVENANCE_WEIGHT.get(ev.provenance_type.lower(), 0.5)
        bucket_weights[b] += max(0.1, ev.confidence) * w_base
    total_w = sum(bucket_weights.values()) or 1.0
    consensus_segments = [
        ConsensusSegment(
            label=b_name,
            kind=b_kind,
            count=bucket_counts[b_name],
            weight=bucket_weights[b_name],
            pct=(bucket_weights[b_name] / total_w) * 100.0,
        )
        for b_name, b_kind in PROVENANCE_BUCKETS
    ]

    # Token calculations + secret safety
    secret_meta = parse_secret_block_value(node.active_value or "")
    if secret_meta is not None:
        safe_val = scrub_text(format_secret_block_line(node.canonical_name, node.active_value))
    else:
        safe_val = scrub_text(node.active_value or "")

    c_info = summarize_concept(node.canonical_name, node.active_value or "", getattr(node, "summary", "") or "", node.category)
    raw_txt = " ".join(x for x in (node.canonical_name, node.active_value, getattr(node, "summary", "")) if x)
    full_tok = estimate_tokens(raw_txt)
    sum_tok = estimate_tokens(f"{c_info['short_topic']} {c_info['plain_english']}")

    sup_tail = f" · supersedes rev #{revisions[active_idx - 1].rev_num}" if active_idx > 0 else ""
    if contested and any(ev.verb == "contested" for ev in revisions):
        conv_banner = (
            f" {GLYPH['conflict']} {len(conflicts)} conflict vote(s) across {_count_word(len(lanes))} "
            f"→ rev #{active_rev.rev_num} · conf {float(node.confidence):.2f}{sup_tail} "
        )
    else:
        conv_banner = (
            f" {GLYPH['belief']} {_count_word(len(lanes))} converge → rev #{active_rev.rev_num} "
            f"· consensus {float(node.confidence):.2f}{sup_tail} "
        )

    active_windows = [
        (w, w.fidelity.get(node.canonical_name, "full"))
        for w in wells_list
        if node.canonical_name in w.injected
    ]
    chosen_target = target_well if (target_well and any(w.key == target_well.key for w in wells_list)) else (
        wells_list[0] if wells_list else target_well
    )

    return BlockDetailModel(
        node_id=node.node_id,
        short_id=node.node_id[:10],
        canonical_name=node.canonical_name,
        category=node.category,
        kind=node_kind,
        pinned=bool(node.pinned),
        confidence=float(node.confidence),
        tombstoned=bool(getattr(node, "tombstoned", False)),
        full_value=safe_val,
        raw_secret_meta=secret_meta,
        short_topic=str(c_info.get("short_topic", "")),
        plain_english=str(c_info.get("plain_english", "")),
        full_tokens=full_tok,
        summary_tokens=sum_tok,
        neighborhood_tokens=full_tok + neighbor_tokens,
        rev_count=len(revisions),
        active_rev_num=active_rev.rev_num,
        provenance=active_rev.provenance_type,
        valid_from=active_rev.timestamp or float(node.updated_at or node.created_at or 0.0),
        supersedes_label=supersedes_label,
        revisions=revisions,
        lanes=lanes,
        total_turns=total_turns,
        agent_count=len(lanes),
        convergence_banner=conv_banner,
        contested=contested,
        contested_count=len(conflicts) + sum(1 for r in active_rels if r.relation_type == "conflicts_with"),
        conflicts=conflicts,
        relations=active_rels,
        historical_relations=hist_rels,
        consensus_segments=consensus_segments,
        active_windows=active_windows,
        wells=wells_list,
        target_well=chosen_target,
        db_path=db_path,
        mode_label=mode_label,
        as_of=as_of,
        capsule_preview=scrub_text(capsule_preview or ""),
        active_chat_context=list(active_rev.chat_context),
        active_chat_source=active_rev.chat_source,
    )


# --------------------------------------------------------------------------- pure CellGrid renderer
def _draw_box(
    g: CellGrid,
    x: int,
    y: int,
    w: int,
    h: int,
    border_col: str,
    bg: str,
    title: Optional[str] = None,
    right: Optional[str] = None,
    title_col: Optional[str] = None,
    right_col: Optional[str] = None,
    right_meta: Optional[Dict[str, Any]] = None,
    fill_bg: bool = True,
) -> None:
    if w < 4 or h < 3:
        return
    bst = _st(border_col, bg)
    if fill_bg:
        g.fill(x, y, w, h, _st(title_col or border_col, bg))
    g.put(x, y, "╭" + "─" * (w - 2) + "╮", bst)
    g.put(x, y + h - 1, "╰" + "─" * (w - 2) + "╯", bst)
    for yy in range(y + 1, y + h - 1):
        g.put(x, yy, "│", bst)
        g.put(x + w - 1, yy, "│", bst)
    if title:
        reserve = (len(right) + 8) if right else 6
        tt = f" {title[:max(4, w - reserve)]} "
        g.put(x + 2, y, tt, _st(title_col or border_col, bg, True))
    if right:
        rt = f" {right} "
        rx = x + w - 2 - len(rt)
        if rx > x + (len(title) + 5 if title else 3):
            g.put(rx, y, rt, _st(right_col or border_col, bg, False, right_meta))


def _allocate_consensus_widths(segments: Sequence[ConsensusSegment], total_w: int) -> List[int]:
    """Allocate `total_w` columns proportionally across non-empty segments."""
    active_idx = [i for i, s in enumerate(segments) if s.count > 0]
    if not active_idx:
        return [0] * len(segments)
    widths = [0] * len(segments)
    total_pct = sum(segments[i].pct for i in active_idx) or 100.0
    remain = total_w
    for k, i in enumerate(active_idx):
        if k == len(active_idx) - 1:
            widths[i] = max(1, remain)
        else:
            w = max(1, round(total_w * (segments[i].pct / total_pct)))
            w = min(w, max(1, remain - (len(active_idx) - 1 - k)))
            widths[i] = w
            remain -= w
    return widths


def _draw_left_column(
    g: CellGrid,
    m: BlockDetailModel,
    lx: int,
    lw: int,
    top_y: int,
    bot_y: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
) -> None:
    colors = KIND_COLORS[mode]
    hb, hf, _, _, gc = colors[m.kind]
    ok_col = OK_COLOR[mode]
    warn_col = WARN[mode]

    # Row 0: ◆ BELIEF · short_id · rev #N · ● pinned
    pin_txt = "● pinned" if m.pinned else "○ unpinned"
    head_prefix = f"{GLYPH[m.kind]} {m.kind.upper()}"
    g.put(lx, top_y, head_prefix, _st(gc, bg, True))
    meta_str = f" · {m.short_id} · rev #{m.active_rev_num} · {pin_txt}"
    g.put(lx + len(head_prefix), top_y, meta_str[: max(0, lw - len(head_prefix))], _st(ink45, bg))

    # Colored block header card (3 rows)
    card_y = top_y + 2
    g.fill(lx, card_y, lw, 3, _st(hf, hb))
    g.put(lx + 2, card_y + 1, f"{GLYPH[m.kind]} {m.canonical_name}"[: max(1, lw - 4)], _st(hf, hb, True))
    sub_tok = f"{fmt_tokens(m.full_tokens)} full  ·  {fmt_tokens(m.summary_tokens)} summary"
    g.put(lx + 2, card_y + 2, sub_tok[: max(1, lw - 4)], _st(_blend(hf, hb, 0.25), hb))

    # Calculate bottom-up reserved rows so metadata + CONSENSUS + action list always fit
    # Action menu: rule (1) + inject pill (1) + pct impact (1) + blank (1) + 5 action rows = 9 rows
    tight = (bot_y - top_y) < 38
    action_rows = 8 if tight else 9
    consensus_rows = 0 if (bot_y - top_y) < 31 else (3 if tight else 4)
    meta_rows = 6
    avail_for_desc = max(2, (bot_y - card_y - 4) - (meta_rows + consensus_rows + action_rows + (2 if tight else 3)))

    yy = card_y + 4
    if m.raw_secret_meta is not None:
        secret_lines: List[str] = []
        for label, key in (
            ("env var", "env_var"),
            ("service", "service"),
            ("account", "account"),
            ("secret ref", "ref"),
            ("fingerprint", "fingerprint"),
        ):
            val = m.raw_secret_meta.get(key)
            if val:
                sval = str(val)
                row_txt = f"{label:<11} {sval}"
                if len(row_txt) <= lw:
                    secret_lines.append(row_txt)
                else:
                    secret_lines.extend(_wrap_lines(sval, lw))
        for sl in secret_lines[: max(avail_for_desc, len(secret_lines))]:
            if yy >= bot_y - (meta_rows + action_rows):
                break
            g.put(lx, yy, sl[:lw], _st(ink, bg, True if "fingerprint" in sl or "env var" in sl else False))
            yy += 1
    else:
        desc_lines = _wrap_lines(m.full_value or "(no value)", lw, max_lines=avail_for_desc)
        for dl in desc_lines:
            g.put(lx, yy, dl[:lw], _st(ink, bg, True))
            yy += 1

    if not tight:
        yy += 1

    meta_items = [
        ("confidence", f"{m.confidence:.2f}"),
        ("provenance", m.provenance),
        ("valid_from", fmt_dt(m.valid_from)),
        ("supersedes", m.supersedes_label),
        ("trajectories", f"{len(m.lanes)} · {m.total_turns} turns · {m.agent_count} agents"),
        ("relations", f"{len(m.relations)}" + (f" · {m.contested_count} contested" if m.contested_count else "")),
    ]
    for mk, mv in meta_items:
        if yy >= bot_y - (consensus_rows + action_rows):
            break
        g.put(lx, yy, f"{mk:<13}", _st(ink45, bg))
        g.put(lx + 14, yy, mv[: max(1, lw - 14)], _st(ink, bg))
        yy += 1

    if consensus_rows > 0 and yy + 3 < bot_y - action_rows:
        if not tight:
            yy += 1
        g.put(lx, yy, "CONSENSUS", _st(ink, bg, True))
        yy += 1
        bar_w = min(46, lw)
        widths = _allocate_consensus_widths(m.consensus_segments, bar_w)
        xx = lx
        next_label_min_x = lx
        for seg, sw in zip(m.consensus_segments, widths):
            if sw <= 0:
                continue
            seg_col = colors[seg.kind][4]
            g.put(xx, yy, "█" * sw, _st(seg_col, bg))
            lbl = seg.label
            if xx >= next_label_min_x and xx + len(lbl) <= lx + lw:
                g.put(xx, yy + 1, lbl, _st(ink45, bg))
                next_label_min_x = xx + len(lbl) + 2
            xx += sw
        yy += 2

    # Position actions cleanly near bottom of left pane (at least after yy + 1)
    act_top = max(yy + (0 if tight else 1), bot_y - action_rows)
    if act_top < bot_y:
        g.put(lx, act_top, "─" * lw, _st(ink16, bg))
        ay = act_top + 1
        tw = m.target_well
        if tw is not None:
            who = tw.label or tw.agent_id
            pill_head = f" i  Inject → [{tw.key}] {who[:max(8, lw - 26)]} "
            g.put(lx, ay, pill_head, _st(bg, ink, True, _click_meta("inject_full")))
            drop_arrow_x = lx + len(pill_head)
            g.put(drop_arrow_x, ay, "▾ ", _st(bg, ink, True, _click_meta("cycle_target")))
            after_pct = ((tw.used + m.full_tokens) / tw.max_tokens * 100.0) if tw.max_tokens else 0.0
            fits = after_pct < COMPACT_AT * 100.0
            delta_txt = f"+{fmt_tokens(m.full_tokens)}"
            g.put(drop_arrow_x + 3, ay, delta_txt[: max(0, lw - (drop_arrow_x - lx + 3))],
                  _st(ok_col if fits else warn_col, bg, True, _click_meta("inject_full")))
            ay += 1
            impact = (
                f"    {tw.pct * 100:.1f}% → {after_pct:.1f}% · "
                + ("fits under 80%" if fits else "over the 80% line")
            )
            g.put(lx, ay, impact[:lw], _st(ok_col if fits else warn_col, bg))
            ay += 1 if tight else 2
        else:
            g.put(lx, ay, " i  Inject (no open window) ", _st(ink45, _blend(ink16, bg, 0.3)))
            ay += 1 if tight else 2

        pin_act = "unpin" if m.pinned else "pin"
        actions = [
            ("s", f"inject summary ({fmt_tokens(m.summary_tokens)})", "inject_summary"),
            ("p", pin_act, "pin"),
            ("t", "view as_of…", "time_travel"),
            ("u", "update", "update_concept"),
            ("space", "grab block", "grab"),
        ]
        for key, desc, act_name in actions:
            if ay >= bot_y:
                break
            cm = _click_meta(act_name)
            g.put(lx, ay, f"[{key}]", _st(ink, bg, True, cm))
            g.put(lx + len(key) + 3, ay, desc[: max(0, lw - len(key) - 3)], _st(ink, bg, False, cm))
            ay += 1


def _draw_tab_trajectories(
    g: CellGrid,
    m: BlockDetailModel,
    rx: int,
    rw: int,
    top_y: int,
    bot_y: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    sel_lane: int,
    sel_event: int,
) -> None:
    colors = KIND_COLORS[mode]
    hb, hf, _, _, gc = colors[m.kind]
    warn_bg, warn_fg, *_ = colors["conflict"]

    sub = f"TRAJECTORIES · {len(m.lanes)} led here · ↑↓ select · ⏎ open session · space grab a turn"
    g.put(rx, top_y, sub[:rw], _st(ink45, bg))

    lanes = m.lanes
    avail_h = max(8, bot_y - top_y - 1)
    # Split vertically between lanes + convergence banner + bottom TURN/RELATIONS cards
    stacked = rw < 82
    min_bottom = 10 if stacked else 8
    if avail_h >= 28:
        needed_lanes_h = max(4, min(len(lanes), 3) * 4)
        max_bottom_h = max(min_bottom, avail_h - needed_lanes_h - 3)
        bottom_h = min(18 if not stacked else 19, max_bottom_h)
    else:
        bottom_h = max(min_bottom, min(14, (avail_h - 6) // 2 + (3 if stacked else 2)))
    lanes_h = max(4, avail_h - bottom_h - 3)
    max_lanes = max(1, lanes_h // 4)

    clamped_lane = max(0, min(sel_lane, max(0, len(lanes) - 1)))
    scroll_start = 0
    if len(lanes) > max_lanes and clamped_lane >= max_lanes:
        scroll_start = min(len(lanes) - max_lanes, clamped_lane - max_lanes + 1)

    ly = top_y + 2
    if not lanes:
        g.put(rx, ly, "(no belief revisions recorded yet)", _st(ink45, bg))
        ly += 2
    else:
        info_w = 22 if rw >= 96 else min(20, max(14, rw // 4))
        track_x = rx + info_w + 1
        track_w = max(12, rw - info_w - 2)
        visible_lanes = lanes[scroll_start : scroll_start + max_lanes]
        for offset, ln in enumerate(visible_lanes):
            li = scroll_start + offset
            is_sel = li == clamped_lane
            row_bg = _blend(ink16, bg, 0.45) if is_sel else bg
            lane_meta = _click_meta("select_lane", li)
            if is_sel:
                g.fill(rx - 1, ly, rw + 1, 3, _st(ink, row_bg, meta=lane_meta))
                g.put(rx - 1, ly, "▌", _st(ink, row_bg, True, lane_meta))
                g.put(rx - 1, ly + 1, "▌", _st(ink, row_bg, True, lane_meta))
            g.put(rx + 1, ly, ln.display_name[: info_w - 2], _st(ink, row_bg, True, lane_meta))
            g.put(rx + 1, ly + 1, ln.subtitle[: info_w - 2], _st(ink45, row_bg, False, lane_meta))
            g.put(rx + 1, ly + 2, (ln.turns_label + " ›")[: info_w - 2], _st(ink45, row_bg, False, lane_meta))

            g.put(track_x, ly, "─" * max(1, track_w - 1) + "▶", _st(ink16, row_bg, False, lane_meta))
            positions = _layout_event_positions(len(ln.events), track_w)
            active_ev_idx = (
                max(0, min(sel_event, len(ln.events) - 1))
                if (is_sel and sel_event >= 0)
                else max(0, len(ln.events) - 1)
            )
            for ei, (ev, px) in enumerate(zip(ln.events, positions)):
                ev_hb, ev_hf, *_ = colors[ev.kind]
                ev_meta = _click_meta("select_event", li, ei)
                badge_x = track_x + px
                if is_sel and ei == active_ev_idx:
                    badge = f"▸{GLYPH[ev.kind]}◂"
                else:
                    badge = f" {GLYPH[ev.kind]} "
                g.put(badge_x, ly, badge, _st(ev_hf, ev_hb, True, ev_meta))
                verb_st = _st(ink if (is_sel and ei == active_ev_idx) else ink45, row_bg, is_sel and ei == active_ev_idx, ev_meta)
                g.put(badge_x, ly + 1, ev.verb[: max(1, min(10, rx + rw - badge_x))], verb_st)
            ly += 4
        if len(lanes) > max_lanes:
            more = f"lanes {scroll_start + 1}–{scroll_start + len(visible_lanes)} of {len(lanes)} (↑↓)"
            g.put(rx + max(0, rw - len(more)), top_y + 1, more[:rw], _st(ink45, bg))

    # Convergence strip
    conv_y = min(max(ly, top_y + 4), bot_y - bottom_h - 1)
    is_warn_conv = m.contested and any(ev.verb == "contested" for ev in m.revisions)
    cb_bg, cb_fg = (warn_bg, warn_fg) if is_warn_conv else (hb, hf)
    g.put(rx + 1, conv_y, m.convergence_banner[: max(1, rw - 2)], _st(cb_fg, cb_bg, True))

    # Bottom split: TURN card + RELATIONS · 1-hop card
    cards_y = conv_y + 2
    cards_h = max(6, bot_y - cards_y)
    cur_lane = lanes[clamped_lane] if lanes else None
    cur_ev: Optional[DetailEvent] = None
    if cur_lane and cur_lane.events:
        eidx = sel_event if 0 <= sel_event < len(cur_lane.events) else len(cur_lane.events) - 1
        cur_ev = cur_lane.events[eidx]

    if rw >= 82:
        turn_w = max(38, int(rw * 0.57))
        rel_w = max(26, rw - turn_w - 2)
        turn_box = (rx, cards_y, turn_w, cards_h)
        rel_box = (rx + turn_w + 2, cards_y, rel_w, cards_h)
    else:
        half_h = max(4, cards_h // 2)
        turn_box = (rx, cards_y, rw, half_h)
        rel_box = (rx, cards_y + half_h, rw, max(4, cards_h - half_h))

    # Render TURN excerpt box
    tx0, ty0, tw0, th0 = turn_box
    turn_src = (
        f" · {len(cur_ev.chat_context)} chat turns"
        if cur_ev and cur_ev.chat_context
        else ""
    )
    turn_title = (
        f"TURN {cur_ev.turn_id} · {cur_lane.display_name} · {cur_ev.verb}{turn_src}"
        if cur_ev and cur_lane
        else "TURN · (none)"
    )
    _draw_box(g, tx0, ty0, tw0, th0, ink45, bg, title=turn_title, title_col=ink)
    if cur_ev is not None:
        _draw_turn_chat_excerpt(g, tx0, ty0, tw0, th0, cur_ev, m, mode, bg, ink, ink45, ink16)

    act_y = ty0 + th0 - 2
    if act_y > ty0 + 1:
        open_meta = _click_meta("open_session")
        grab_meta = _click_meta("grab_turn")
        g.put(tx0 + 2, act_y, "[⏎]", _st(ink, bg, True, open_meta))
        g.put(tx0 + 6, act_y, "open chat log", _st(ink, bg, False, open_meta))
        if tw0 >= 38:
            g.put(tx0 + 22, act_y, "[space]", _st(ink, bg, True, grab_meta))
            g.put(tx0 + 30, act_y, "grab turn as block"[: max(0, tw0 - 32)], _st(ink, bg, False, grab_meta))

    # Render RELATIONS · 1-hop box
    rx0, ry0, rw0, rh0 = rel_box
    _draw_box(g, rx0, ry0, rw0, rh0, ink45, bg, title="RELATIONS · 1-hop", title_col=ink)
    if rh0 >= 3:
        r_inner = max(8, rw0 - 4)
        compact_rel = rh0 <= 7
        ry = ry0 + (1 if compact_rel else 2)
        if not compact_rel or rh0 >= 5:
            g.put(rx0 + 2, ry, GLYPH[m.kind], _st(gc, bg, True))
            g.put(rx0 + 4, ry, f"{m.canonical_name}/"[: max(1, r_inner - 2)], _st(ink, bg, True))
            ry += 2 if rh0 >= 11 else 1
        if not m.relations and ry < ry0 + rh0 - 1:
            g.put(rx0 + 2, ry, "(no active 1-hop edges · [4] add)", _st(ink45, bg))
        else:
            step = 2 if (rh0 - 4 >= len(m.relations) * 2) else 1
            max_items = max(1, (ry0 + rh0 - 1 - ry) // step)
            shown_rels = m.relations[:max_items]
            rel_col_w = min(16, max(9, r_inner // 3)) if r_inner >= 34 else min(13, max(9, r_inner // 3))
            for idx, rel in enumerate(shown_rels):
                if ry >= ry0 + rh0 - 1:
                    break
                branch = "└─" if idx == len(shown_rels) - 1 and len(shown_rels) == len(m.relations) else "├─"
                rm = _click_meta("open_relation", rel.other_id)
                rel_lbl = (f"← {rel.relation_type}" if rel.direction == "in" else rel.relation_type)[:rel_col_w]
                g.put(rx0 + 2, ry, branch, _st(ink45, bg, False, rm))
                g.put(rx0 + 5, ry, rel_lbl, _st(ink45, bg, False, rm))
                tgt_x = rx0 + 6 + rel_col_w
                g.put(tgt_x, ry, GLYPH.get(rel.other_kind, "◆"), _st(colors[rel.other_kind][4], bg, True, rm))
                g.put(tgt_x + 2, ry, rel.other_name[: max(1, rx0 + rw0 - tgt_x - 3)], _st(ink, bg, False, rm))
                ry += step


def _turn_role_badge(role: str) -> str:
    r = (role or "").strip().lower()
    if r in ("user", "human", "operator"):
        return "YOU"
    if r == "memory":
        return "MEM"
    return "AGT"


def _select_visible_chat_turns(
    turns: Sequence[ChatTurnContext],
    max_items: int,
) -> List[ChatTurnContext]:
    if not turns or max_items <= 0:
        return []
    if len(turns) <= max_items:
        return list(turns)
    tidx = next((i for i, c in enumerate(turns) if c.is_target), len(turns) - 1)
    half = max_items // 2
    lo = max(0, min(len(turns) - max_items, tidx - half))
    return list(turns[lo : lo + max_items])


def _draw_turn_chat_excerpt(
    g: CellGrid,
    tx0: int,
    ty0: int,
    tw0: int,
    th0: int,
    cur_ev: DetailEvent,
    m: BlockDetailModel,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
) -> None:
    colors = KIND_COLORS[mode]
    inner_tw = max(10, tw0 - 4)
    compact_card = th0 <= 7
    act_y = ty0 + th0 - 2
    ext_rows = 0 if compact_card else (2 if len(cur_ev.extracted) > 1 else (1 if cur_ev.extracted else 0))
    quote_bot = act_y - ext_rows - (0 if compact_card else 1)
    qy = ty0 + (1 if compact_card else 2)
    avail_rows = max(1, quote_bot - qy)
    target_bg = _blend(ink16, bg, 0.40)

    if cur_ev.chat_context:
        max_turns = 1 if avail_rows <= 2 else (3 if avail_rows <= 6 else 5)
        shown = _select_visible_chat_turns(cur_ev.chat_context, max_turns)
        non_target_cap = 1 if avail_rows <= (len(shown) * 2) else 2
        other_rows_est = sum(1 for c in shown if not c.is_target)
        target_cap = max(2, avail_rows - other_rows_est * non_target_cap)

        for ctx_turn in shown:
            if qy >= quote_bot:
                break
            rb = _turn_role_badge(ctx_turn.role)
            mark = "▸" if ctx_turn.is_target else " "
            prefix = f"{mark} {rb} t{ctx_turn.turn_id}: "
            body_txt = " ".join(ctx_turn.content.splitlines()).strip()
            line_limit = target_cap if ctx_turn.is_target else non_target_cap
            wrapped = _wrap_lines(
                body_txt,
                max(8, inner_tw - len(prefix)),
                max_lines=max(1, min(line_limit, quote_bot - qy)),
            )
            row_bg = target_bg if ctx_turn.is_target else bg
            accent = colors.get(cur_ev.kind, colors["belief"])[4]
            for li_w, wl_txt in enumerate(wrapped):
                if qy >= quote_bot:
                    break
                if ctx_turn.is_target:
                    g.fill(tx0 + 1, qy, tw0 - 2, 1, _st(ink, row_bg))
                lbl = prefix if li_w == 0 else (" " * len(prefix))
                g.put(
                    tx0 + 2,
                    qy,
                    lbl[:inner_tw],
                    _st(accent if ctx_turn.is_target else ink45, row_bg, ctx_turn.is_target),
                )
                g.put(
                    tx0 + 2 + len(lbl),
                    qy,
                    wl_txt[: max(0, inner_tw - len(lbl))],
                    _st(ink if ctx_turn.is_target else ink45, row_bg, ctx_turn.is_target),
                )
                qy += 1
    else:
        quote_max = max(1, avail_rows - (1 if len(m.revisions) > 1 and avail_rows >= 3 else 0))
        quote = f"“{cur_ev.value}”" if cur_ev.value else "(empty revision value)"
        for ql in _wrap_lines(quote, inner_tw, max_lines=quote_max):
            if qy >= quote_bot:
                break
            g.put(tx0 + 2, qy, ql[:inner_tw], _st(ink, bg))
            qy += 1
        if qy < quote_bot and cur_ev.rev_num > 1 and len(m.revisions) > 1:
            prev_ev = next((r for r in reversed(m.revisions) if r.rev_num < cur_ev.rev_num), None)
            if prev_ev is not None:
                prev_txt = f"prev t{prev_ev.turn_id} ({prev_ev.agent_id}): “{' '.join(prev_ev.value.split())}”"
                g.put(tx0 + 2, qy, prev_txt[:inner_tw], _st(ink45, bg))
                qy += 1

    ext_y = act_y - ext_rows
    if not compact_card and cur_ev.extracted and ext_y > ty0 + 1:
        k0, name0, tag0 = cur_ev.extracted[0]
        g.put(tx0 + 2, ext_y, "extracted → ", _st(ink45, bg))
        g.put(tx0 + 14, ext_y, GLYPH.get(k0, "◆"), _st(colors.get(k0, colors["belief"])[4], bg, True))
        rest0 = f" {name0}  {tag0}"
        g.put(tx0 + 15, ext_y, rest0[: max(0, inner_tw - 13)], _st(ink45, bg))
        if len(cur_ev.extracted) > 1 and ext_y + 1 < act_y:
            k1, name1, tag1 = cur_ev.extracted[1]
            g.put(tx0 + 12, ext_y + 1, "→ ", _st(ink45, bg))
            g.put(tx0 + 14, ext_y + 1, GLYPH.get(k1, "◆"), _st(colors.get(k1, colors["belief"])[4], bg, True))
            rest1 = f" {name1}  {tag1}"
            g.put(tx0 + 15, ext_y + 1, rest1[: max(0, inner_tw - 13)], _st(ink45, bg))


def _draw_tab_context(
    g: CellGrid,
    m: BlockDetailModel,
    rx: int,
    rw: int,
    top_y: int,
    bot_y: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
) -> None:
    colors = KIND_COLORS[mode]
    ok_col = OK_COLOR[mode]
    compact_tab = (bot_y - top_y) <= 22
    reserve_caps = (3 if compact_tab else 4) if m.capsule_preview else 0
    safe_bot = max(top_y + 4, bot_y - reserve_caps)
    yy = top_y

    g.put(rx, yy, "CONTEXT & TOKEN FOOTPRINT", _st(ink, bg, True))
    yy += 1
    pct_cut = round((1.0 - m.summary_tokens / max(1, m.full_tokens)) * 100)
    g.put(
        rx,
        yy,
        f"full {fmt_tokens(m.full_tokens)} tok   ·   summary {fmt_tokens(m.summary_tokens)} tok (−{pct_cut}%)   "
        f"·   1-hop subgraph {fmt_tokens(m.neighborhood_tokens)} tok"[:rw],
        _st(ink45, bg),
    )
    yy += 2

    if yy + 1 < safe_bot:
        g.put(rx, yy, "PLAIN-ENGLISH SUMMARY", _st(ink, bg, True))
        yy += 1
        for sl in _wrap_lines(f"{m.short_topic}: {m.plain_english}", rw, max_lines=2 if compact_tab else 3):
            if yy >= safe_bot:
                break
            g.put(rx, yy, sl[:rw], _st(ink, bg))
            yy += 1
        yy += 1

    if yy + 1 < safe_bot:
        g.put(rx, yy, "ACTIVE BELIEF (UNTRUNCATED, SECRET-SCRUBBED)", _st(ink, bg, True))
        yy += 1
        val_lines = _wrap_lines(m.full_value or "(no value)", rw, max_lines=2 if compact_tab else 5)
        for vl in val_lines:
            if yy >= safe_bot:
                break
            g.put(rx, yy, vl[:rw], _st(ink, bg))
            yy += 1
        if m.raw_secret_meta is not None:
            for k in ("provider", "project", "environment", "ref", "fingerprint"):
                v = m.raw_secret_meta.get(k)
                if v and yy < safe_bot:
                    g.put(rx, yy, f"  {k:<12} {v}"[:rw], _st(ink45, bg))
                    yy += 1
        yy += 1

    if m.active_chat_context and yy + 2 < safe_bot:
        chat_hdr = f"SURROUNDING CHAT LOG ({m.active_chat_source})"
        g.put(rx, yy, chat_hdr[: max(1, rw - 20)], _st(ink, bg, True))
        open_btn = "[⏎ full chat log]"
        if rw > len(chat_hdr) + len(open_btn) + 2:
            g.put(rx + rw - len(open_btn), yy, open_btn, _st(colors[m.kind][4], bg, True, _click_meta("open_session")))
        yy += 1
        shown_ctx = _select_visible_chat_turns(m.active_chat_context, 3 if compact_tab else 5)
        tbg = _blend(ink16, bg, 0.38)
        for ctx_t in shown_ctx:
            if yy >= safe_bot:
                break
            rb = _turn_role_badge(ctx_t.role)
            mark = "▸" if ctx_t.is_target else " "
            pfx = f"{mark} {rb} t{ctx_t.turn_id}: "
            body = " ".join(ctx_t.content.splitlines()).strip()
            line_cap = 1 if compact_tab else (2 if ctx_t.is_target else 1)
            for li_w, wl_txt in enumerate(
                _wrap_lines(body, max(8, rw - len(pfx)), max_lines=min(line_cap, safe_bot - yy))
            ):
                if yy >= safe_bot:
                    break
                rbg = tbg if ctx_t.is_target else bg
                if ctx_t.is_target:
                    g.fill(rx, yy, rw, 1, _st(ink, rbg))
                lbl = pfx if li_w == 0 else (" " * len(pfx))
                g.put(rx, yy, lbl[:rw], _st(colors[m.kind][4] if ctx_t.is_target else ink45, rbg, ctx_t.is_target))
                g.put(rx + len(lbl), yy, wl_txt[: max(0, rw - len(lbl))], _st(ink if ctx_t.is_target else ink45, rbg, ctx_t.is_target))
                yy += 1
        yy += 1

    if yy + 1 < safe_bot:
        g.put(rx, yy, f"LOADED IN OPEN WINDOWS ({len(m.active_windows)})", _st(ink, bg, True))
        yy += 1
        if not m.active_windows:
            if yy < safe_bot:
                g.put(rx, yy, "  (not currently injected in any open window — press [i] or [s] to inject)", _st(ink45, bg))
                yy += 1
        else:
            for wl, fid in m.active_windows[: (2 if compact_tab else 4)]:
                if yy >= safe_bot:
                    break
                wmeta = _click_meta("cycle_target")
                tag = "[≈ summary]" if fid == "summary" else "[full]"
                line = f"  [{wl.key}] {wl.label or wl.agent_id}  ({wl.pct * 100:.1f}%)   {tag}"
                g.put(rx, yy, line[:rw], _st(ok_col, bg, False, wmeta))
                yy += 1
        yy += 1

    if m.capsule_preview and yy + 1 < bot_y:
        g.put(rx, yy, "CAPSULE INJECTION PREVIEW", _st(ink, bg, True))
        yy += 1
        for cl in _wrap_lines(m.capsule_preview, rw, max_lines=max(1, bot_y - yy)):
            if yy >= bot_y:
                break
            g.put(rx, yy, cl[:rw], _st(ink45, bg))
            yy += 1


def _draw_tab_revisions(
    g: CellGrid,
    m: BlockDetailModel,
    rx: int,
    rw: int,
    top_y: int,
    bot_y: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    focus_rev: int,
) -> None:
    colors = KIND_COLORS[mode]
    warn_col = WARN[mode]
    ok_col = OK_COLOR[mode]
    g.put(rx, top_y, f"BITEMPORAL REVISIONS · {m.rev_count} total · ↑↓ select · [t] view as_of"[:rw], _st(ink45, bg))

    revs = list(reversed(m.revisions))
    sel = max(0, min(focus_rev, max(0, len(revs) - 1)))
    yy = top_y + 2
    list_h = max(4, (bot_y - top_y - 10))
    max_revs = max(1, list_h // 2)
    start = max(0, min(len(revs) - max_revs, sel - max_revs + 1)) if len(revs) > max_revs else 0
    for offset, ev in enumerate(revs[start : start + max_revs]):
        i = start + offset
        is_sel = i == sel
        r_bg = _blend(ink16, bg, 0.45) if is_sel else bg
        rm = _click_meta("select_revision", i)
        if is_sel:
            g.fill(rx - 1, yy, rw + 1, 2, _st(ink, r_bg, meta=rm))
            g.put(rx - 1, yy, "▌", _st(ink, r_bg, True, rm))
        state = "ACTIVE" if ev.valid_to is None else "superseded"
        state_col = ok_col if ev.valid_to is None else (warn_col if ev.verb == "contested" else ink45)
        g.put(rx + 1, yy, f"rev #{ev.rev_num:<3}", _st(ink, r_bg, True, rm))
        g.put(rx + 9, yy, f"{state:<11}", _st(state_col, r_bg, ev.valid_to is None, rm))
        g.put(rx + 21, yy, f"{ev.provenance_type:<14}", _st(colors[ev.kind][4], r_bg, False, rm))
        g.put(rx + 36, yy, f"conf {ev.confidence:.2f}  {fmt_dt(ev.timestamp)}  {ev.agent_id}"[: max(0, rw - 37)],
              _st(ink45, r_bg, False, rm))
        g.put(rx + 9, yy + 1, f"“{ev.value}”"[: max(1, rw - 10)], _st(ink if is_sel else ink45, r_bg, False, rm))
        yy += 2

    if revs and yy + 5 < bot_y:
        ev = revs[sel]
        bx_y = max(yy + 1, bot_y - (8 if ev.chat_context else 6))
        _draw_box(
            g, rx, bx_y, rw, bot_y - bx_y, ink45, bg,
            title=f"rev #{ev.rev_num} · {ev.revision_id[:12]} · {ev.provenance_type}",
            right=" [⏎] Chat log  [t] View lake as_of ",
            title_col=ink,
            right_col=ink,
            right_meta=_click_meta("open_session"),
        )
        max_b_rows = max(1, bot_y - bx_y - 3)
        by_cur = bx_y + 2
        if ev.chat_context and max_b_rows >= 3:
            for ctx_t in _select_visible_chat_turns(ev.chat_context, min(3, max_b_rows)):
                if by_cur >= bot_y - 1:
                    break
                rb = _turn_role_badge(ctx_t.role)
                mark = "▸" if ctx_t.is_target else " "
                line = f"{mark} {rb} t{ctx_t.turn_id}: {' '.join(ctx_t.content.split())}"
                g.put(rx + 2, by_cur, line[: max(8, rw - 4)], _st(ink if ctx_t.is_target else ink45, bg, ctx_t.is_target))
                by_cur += 1
        else:
            for line in _wrap_lines(ev.value, max(8, rw - 4), max_lines=max_b_rows):
                if by_cur >= bot_y - 1:
                    break
                g.put(rx + 2, by_cur, line, _st(ink, bg))
                by_cur += 1


def _draw_tab_relations(
    g: CellGrid,
    m: BlockDetailModel,
    rx: int,
    rw: int,
    top_y: int,
    bot_y: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    focus_rel: int,
) -> None:
    colors = KIND_COLORS[mode]
    g.put(rx, top_y, f"GRAPH RELATIONS · {len(m.relations)} active, {len(m.historical_relations)} historical · ↑↓/click open"[:rw],
          _st(ink45, bg))
    add_lbl = " + Add Relation "
    if rw > 58:
        g.put(rx + rw - len(add_lbl), top_y, add_lbl, _st(bg, ink, True, _click_meta("add_relation")))

    yy = top_y + 2
    all_rels = m.relations + m.historical_relations
    if not all_rels:
        g.put(rx, yy, "(no edges touching this concept yet — click '+ Add Relation' or press [a] in Graph)", _st(ink45, bg))
        return

    sel = max(0, min(focus_rel, len(all_rels) - 1))
    max_rows = max(1, bot_y - 1 - yy)
    start = max(0, min(len(all_rels) - max_rows, sel - max_rows + 1)) if len(all_rels) > max_rows else 0
    for offset, rel in enumerate(all_rels[start : start + max_rows]):
        i = start + offset
        is_sel = i == sel
        r_bg = _blend(ink16, bg, 0.45) if is_sel else bg
        rm = _click_meta("open_relation", rel.other_id)
        if is_sel:
            g.fill(rx - 1, yy, rw + 1, 1, _st(ink, r_bg, meta=rm))
            g.put(rx - 1, yy, "▌", _st(ink, r_bg, True, rm))
        arrow = "──" + rel.relation_type + "──▶" if rel.direction == "out" else "◀──" + rel.relation_type + "──"
        g.put(rx + 1, yy, arrow[:22].ljust(23), _st(ink45 if rel.active else ink16, r_bg, False, rm))
        g.put(rx + 25, yy, GLYPH.get(rel.other_kind, "◆"), _st(colors[rel.other_kind][4], r_bg, True, rm))
        tail = f"{rel.other_name}   w={rel.weight:.2f}  ·  {rel.source_agent_id}" + ("" if rel.active else "  (historical)")
        g.put(rx + 27, yy, tail[: max(1, rw - 28)], _st(ink if rel.active else ink45, r_bg, is_sel, rm))
        yy += 1


def render_block_detail(
    m: BlockDetailModel,
    width: int,
    height: int,
    mode: str,
    bg: str,
    ink: str,
    ink45: str,
    ink16: str,
    active_tab: int = 1,
    sel_lane: int = 0,
    sel_event: int = -1,
    focus_rev: int = 0,
    focus_rel: int = 0,
    status_note: str = "",
) -> Text:
    """Render the full v3 2-column 4-tab `BlockDetailScreen` into a `Text` renderable."""
    w = max(84, width)
    h = max(24, height)
    g = CellGrid(w, h, Style(color=ink, bgcolor=bg))

    box_h = h - 1
    _draw_box(
        g, 0, 0, w, box_h, ink, bg,
        title=f"BLOCK · {m.canonical_name}",
        right="esc close",
        title_col=ink,
        right_col=ink45,
        right_meta=_click_meta("close"),
    )

    left_w = 50 if w >= 132 else (40 if w >= 106 else max(28, w // 3))
    div_x = 3 + left_w + 2
    for yy in range(1, box_h - 1):
        g.put(div_x, yy, "│", _st(ink16, bg))

    _draw_left_column(g, m, 3, left_w, 2, box_h - 1, mode, bg, ink, ink45, ink16)

    rx = div_x + 3
    rw = max(20, w - 2 - rx)
    tx = rx
    full_tab_w = sum(len(t) + 2 for t in DETAIL_TABS) + (len(DETAIL_TABS) - 1) * 2
    compact_pad = full_tab_w > rw
    tab_gap = 2 if not compact_pad else 1
    for ti, tname in enumerate(DETAIL_TABS):
        pill = f" {tname} " if not compact_pad else f" {tname} "
        if compact_pad and sum(len(t) + 2 for t in DETAIL_TABS) + 3 > rw:
            pill = tname
        if tx + len(pill) > rx + rw:
            pill = f" {tname[:5]} "
        tmeta = _click_meta("switch_tab", ti)
        if ti == active_tab:
            g.put(tx, 2, pill, _st(bg, ink, True, tmeta))
        else:
            g.put(tx, 2, pill, _st(ink45, bg, False, tmeta))
        tx += len(pill) + tab_gap
    g.put(rx, 3, "─" * rw, _st(ink16, bg))

    body_top, body_bot = 4, box_h - 1
    if active_tab == 0:
        _draw_tab_context(g, m, rx, rw, body_top, body_bot, mode, bg, ink, ink45, ink16)
    elif active_tab == 1:
        _draw_tab_trajectories(
            g, m, rx, rw, body_top, body_bot, mode, bg, ink, ink45, ink16, sel_lane, sel_event
        )
    elif active_tab == 2:
        _draw_tab_revisions(g, m, rx, rw, body_top, body_bot, mode, bg, ink, ink45, ink16, focus_rev)
    else:
        _draw_tab_relations(g, m, rx, rw, body_top, body_bot, mode, bg, ink, ink45, ink16, focus_rel)

    # Bottom status bar inside modal
    fy = h - 1
    g.put(1, fy, m.mode_label, _st(ink, bg, True))
    g.put(1 + len(m.mode_label) + 1, fy, "│", _st(ink45, bg))
    db_lbl = m.db_path or "~/.context_palace/context_lake.db"
    if len(db_lbl) > 28:
        db_lbl = "…" + db_lbl[-27:]
    g.put(1 + len(m.mode_label) + 3, fy, db_lbl, _st(ink45, bg))
    tail = f"│  textual  │  {w}×{h}  │  UTF-8"
    tail_x = max(0, w - len(tail) - 1)
    g.put(tail_x, fy, tail, _st(ink45, bg))

    keys: List[Tuple[str, str, str]] = [
        ("i", "Inject", "inject_full"),
        ("s", "Summary", "inject_summary"),
        ("1-4", "Tabs", "switch_tab_next"),
        ("↑↓", "Lanes", "next_lane"),
        ("⏎", "Chat log", "open_session"),
        ("space", "Grab", "grab"),
        ("esc", "Back", "close"),
    ]
    kx = 1 + len(m.mode_label) + 3 + len(db_lbl) + 3
    if status_note:
        note = status_note[: max(10, tail_x - kx - 2)]
        g.put(kx, fy, note, _st(KIND_COLORS[mode][m.kind][4], bg, True))
    else:
        for k, d, act in keys:
            seg_len = len(k) + 3 + len(d) + 2
            if kx + seg_len >= tail_x:
                break
            cm = _click_meta(act)
            g.put(kx, fy, f"[{k}]", _st(ink, bg, True, cm))
            g.put(kx + len(k) + 3, fy, d, _st(ink, bg, False, cm))
            kx += seg_len
    return g.to_text()
