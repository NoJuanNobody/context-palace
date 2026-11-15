"""
Pure helpers for the Session X-ray: split one window's context into named strata.

`transcript_context.inspect_session_context` returns a (large) report dict. This module turns it into an
ordered list of `Layer`s (capsule / checkpoint / rules / files / turns) with token estimates that add up to
the window's real utilisation, plus per-layer text for the inspector. Nothing here touches Textual or I/O
(except the lazy, scrubbed read of a rule file in `layer_text`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from context_palace.secrets import scrub_text

LAYER_ORDER: Tuple[str, ...] = ("capsule", "checkpoint", "rules", "files", "turns")
LAYER_LABELS: Dict[str, str] = {
    "capsule": "Capsule",
    "checkpoint": "Checkpoint",
    "rules": "Rules",
    "files": "Files",
    "turns": "Turns",
}
LAYER_BLURB: Dict[str, str] = {
    "capsule": "Context Palace blocks injected into this window + sidecar capsule",
    "checkpoint": "Compaction checkpoint summaries the harness kept",
    "rules": "Instruction files and hook attachments loaded at start",
    "files": "Files and tools touched during the session",
    "turns": "Live conversation turns (everything else in the window)",
}
_RULE_READ_CHARS = 4000


def estimate_tokens(s: str) -> int:
    return max(1, len(s or "") // 4)


@dataclass
class Layer:
    key: str
    label: str
    tokens: int = 0
    count: int = 0
    present: bool = False
    summary: str = ""


def _pc(report: Dict[str, Any]) -> Dict[str, Any]:
    return report.get("palace_context") or {}


def _tc(report: Dict[str, Any]) -> Dict[str, Any]:
    return report.get("transcript_context") or {}


def _sess(report: Dict[str, Any]) -> Dict[str, Any]:
    return report.get("session") or {}


def _raw_estimates(report: Dict[str, Any]) -> Dict[str, Tuple[int, int, str]]:
    """key -> (estimated tokens, item count, one-line summary) before rescaling to real utilisation."""
    pc, tc = _pc(report), _tc(report)
    out: Dict[str, Tuple[int, int, str]] = {}

    inj = pc.get("injected_concepts") or []
    side = pc.get("sidecar_markdown") or ""
    cap_tok = estimate_tokens(side) if side else 0
    cap_tok += sum(estimate_tokens(f"{i.get('name', '')} {i.get('summary', '')}") for i in inj)
    out["capsule"] = (cap_tok, len(inj), f"{len(inj)} injected block(s), {pc.get('sidecar_facts_count', 0)} sidecar facts")

    cps = tc.get("compaction_summaries") or []
    cp_tok = sum(estimate_tokens(c.get("summary", "")) for c in cps[-1:])
    out["checkpoint"] = (cp_tok, len(cps), f"{len(cps)} checkpoint(s) recorded")

    inst = report.get("instruction_files") or []
    atts = tc.get("attachments") or []
    rules_tok = sum(int(f.get("est_tokens") or 0) for f in inst) + sum(estimate_tokens(a.get("preview", "")) for a in atts)
    out["rules"] = (rules_tok, len(inst) + len(atts), f"{len(inst)} rule file(s), {len(atts)} attachment(s)")

    files = tc.get("files_touched") or []
    tools = tc.get("tools_used") or {}
    files_tok = sum(estimate_tokens(str(f.get("path", ""))) for f in files) + estimate_tokens(" ".join(tools)) * (1 if tools else 0)
    out["files"] = (files_tok if (files or tools) else 0, len(files), f"{len(files)} file(s), {len(tools)} tool(s)")
    return out


def split_utilisation(report: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """
    Allocate the window's real `used_tokens` across layers.

    Non-turn layers use size estimates (rescaled down if together they exceed `used_tokens`); turns take the
    remainder. Returns key -> {"tokens", "fraction"}; fractions are of `max_context_tokens`, so they sum to at
    most `utilization_pct / 100`.
    """
    s = _sess(report)
    used = int(s.get("used_tokens") or 0)
    mx = int(s.get("max_context_tokens") or 0)
    est = {k: v[0] for k, v in _raw_estimates(report).items()}
    base = sum(est.values())
    if used > 0 and base > used:
        scale = used / base
        est = {k: int(v * scale) for k, v in est.items()}
        base = sum(est.values())
    turns_tok = max(0, used - base)
    if used == 0:  # unregistered / empty window: show estimates so the modal is still readable
        turns_tok = sum(estimate_tokens(str(t.get("content", ""))) for t in (report.get("turns") or []))
    toks = {**est, "turns": turns_tok}
    denom = mx if mx > 0 else max(1, sum(toks.values()))
    return {k: {"tokens": float(toks.get(k, 0)), "fraction": toks.get(k, 0) / denom} for k in LAYER_ORDER}


def build_layers(report: Dict[str, Any]) -> List[Layer]:
    """All five layers in `LAYER_ORDER` (bottom-up); `present` marks the ones with real content."""
    raw = _raw_estimates(report)
    split = split_utilisation(report)
    turns = report.get("turns") or []
    layers: List[Layer] = []
    for key in LAYER_ORDER:
        tok = int(split[key]["tokens"])
        if key == "turns":
            count, summary = len(turns), f"{len(turns)} turn(s) · source {report.get('turns_source', 'none')}"
            present = bool(turns) or tok > 0
        else:
            _, count, summary = raw[key]
            present = count > 0 or tok > 0
        layers.append(Layer(key, LAYER_LABELS[key], tok, count, present, summary))
    return layers


def read_rule_excerpt(path: str, max_chars: int = _RULE_READ_CHARS) -> str:
    """Read and scrub up to `max_chars` characters from a rule/instruction file."""
    try:
        raw = Path(path).expanduser().read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "(unreadable)"
    return scrub_text(raw[:max_chars]) + ("\n…" if len(raw) > max_chars else "")


def _read_rule(path: str) -> str:
    return read_rule_excerpt(path, _RULE_READ_CHARS)


def layer_text(report: Dict[str, Any], key: str) -> str:
    """Scrubbed plain text for one layer's detail pane."""
    pc, tc = _pc(report), _tc(report)
    lines: List[str] = []
    if key == "capsule":
        inj = pc.get("injected_concepts") or []
        if inj:
            lines.append("Injected blocks:")
            for i in inj:
                lines.append(f"- {i.get('name')} ({i.get('fidelity', 'full')}, {i.get('category', '?')}) {i.get('summary', '')}".rstrip())
        else:
            lines.append("No manually injected blocks (proactive lake pins only).")
        lines.append("")
        if pc.get("sidecar_exists"):
            lines.append(f"Sidecar capsule ({pc.get('sidecar_facts_count', 0)} facts, digest {pc.get('sidecar_digest')}):")
            lines.append(pc.get("sidecar_markdown") or "")
        else:
            lines.append("Sidecar capsule not written yet.")
    elif key == "checkpoint":
        cps = tc.get("compaction_summaries") or []
        if not cps:
            lines.append("No compaction checkpoint recorded in this transcript.")
        for c in cps[-3:]:
            lines.append(f"[{c.get('kind')}] step {c.get('step_index')}")
            lines.append(scrub_text(str(c.get("summary", ""))[:2400]))
            lines.append("")
    elif key == "rules":
        for f in report.get("instruction_files") or []:
            lines.append(f"[{f.get('scope')}] {f.get('path')} (~{int(f.get('est_tokens') or 0):,} tok)")
            lines.append(_read_rule(str(f.get("path", ""))))
            lines.append("")
        for a in tc.get("attachments") or []:
            lines.append(f"[{a.get('kind')}] {a.get('label')}: {scrub_text(str(a.get('preview', ''))[:240])}")
        if not lines:
            lines.append("No rule files or hook attachments found.")
    elif key == "files":
        tools = tc.get("tools_used") or {}
        if tools:
            lines.append("Tools: " + ", ".join(f"{k}×{v}" for k, v in list(tools.items())[:12]))
            lines.append("")
        for f in (tc.get("files_touched") or [])[:30]:
            lines.append(f"- {f.get('path')} ({f.get('references')}×)")
        if not lines:
            lines.append("No files or tools recorded.")
    elif key == "turns":
        for t in (report.get("turns") or [])[-40:]:
            snippet = scrub_text(str(t.get("content", "")).replace("\n", " ")[:400])
            lines.append(f"T{t.get('turn_id')} [{str(t.get('role', '')).upper()}] {snippet}")
        if not lines:
            lines.append("No live turns ingested yet.")
    return "\n".join(lines).strip()


def stale_key(report: Optional[Dict[str, Any]]) -> Tuple[Any, ...]:
    """Cheap fingerprint: changes only when the strata could look different."""
    if not report:
        return ()
    tc, pc, s = _tc(report), _pc(report), _sess(report)
    return (
        tc.get("size_bytes"),
        tc.get("step_count"),
        pc.get("sidecar_digest"),
        pc.get("last_injected_at"),
        s.get("used_tokens"),
    )


def stratum_pills(
    report: Optional[Dict[str, Any]],
    stratum: str,
    lake: Any = None,
    well: Any = None,
) -> List[Any]:
    """Decompose one session X-Ray stratum into `KnowledgePill` items."""
    from context_palace.xray_pills import build_stratum_pills

    return build_stratum_pills(report, stratum, lake=lake, well=well)


def all_stratum_pills(
    report: Optional[Dict[str, Any]],
    lake: Any = None,
    well: Any = None,
) -> Dict[str, List[Any]]:
    """Decompose all five session X-Ray strata into `KnowledgePill` items."""
    from context_palace.xray_pills import build_all_xray_pills

    return build_all_xray_pills(report, lake=lake, well=well)
