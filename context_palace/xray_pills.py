"""
Deterministic decomposition of Session Context X-Ray strata into Knowledge Pills.

Splits each of the 5 X-Ray strata (`capsule`, `checkpoint`, `rules`, `files`, `turns`)
from a `transcript_context.inspect_session_context` report into discrete, clickable,
Lake-trackable `KnowledgePill` objects, with full support for descriptive ~10-word
block names (up to 12 words / 120 chars) and `scrub_text` secret redaction.

Pure module: no Textual imports.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from context_palace.blocks import estimate_tokens, kind_for
from context_palace.secrets import scrub_text
from context_palace.summarizer import (
    FILLER_PHRASES,
    STOPWORDS,
    _format_word,
    _strip_prompt_wrappers,
)

MAX_BLOCK_NAME_WORDS = 10
PILL_FILTER_MODES: Tuple[str, ...] = ("all", "tracked", "ephemeral")
STRATUM_ORDER: Tuple[str, ...] = ("capsule", "checkpoint", "rules", "files", "turns")
KIND_TO_DEFAULT_CATEGORY: Dict[str, str] = {
    "belief": "constraint",
    "idea": "task",
    "decision": "decision",
    "fact": "architecture",
    "conflict": "constraint",
}

_RULE_BLOAT_THRESHOLD_TOKENS = 10_000
_RULE_DISK_READ_LIMIT = 32_768

_CHECKPOINT_GROUP_REQUESTS = "RESUMPTION FRAME & USER REQUESTS"
_CHECKPOINT_GROUP_OVERVIEW = "TASK OVERVIEW & COMPLETED FIXES"
_CHECKPOINT_GROUP_FINDINGS = "KEY FINDINGS, CONFLICTS & CONSTRAINTS"
_CHECKPOINT_GROUP_NEXT = "NEXT STEPS & CODE MAP SNAPSHOTS"

_MUTATING_TOOLS = {
    "edit",
    "write",
    "multiedit",
    "notebookedit",
    "bash",
    "run_command",
    "write_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
    "delete_file",
}

_FRAMING_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"you are continuing work on the task(?:\s+described above)?", re.IGNORECASE),
    re.compile(r"lost access to the full conversation history", re.IGNORECASE),
    re.compile(r"resuming my own task in progress", re.IGNORECASE),
    re.compile(r"this session is being continued from a previous conversation", re.IGNORECASE),
    re.compile(r"summary below covers the earlier portion", re.IGNORECASE),
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BULLET_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+(.+)$")
_SIDECAR_BULLET_RE = re.compile(r"^[-*•]\s*(?:\[([^\]]+)\]\s*)?(.+)$")


@dataclass
class KnowledgePill:
    """One discrete, clickable, Lake-trackable knowledge unit inside an X-Ray stratum."""

    pill_id: str
    stratum: str
    group: str
    kind: str
    title: str
    summary: str
    content: str
    what_it_is: str
    tokens: int
    origin: str
    suggested_slug: str
    tracked_node_id: Optional[str] = None
    tracked_name: Optional[str] = None
    pinned: bool = False
    turn_id: Optional[int] = None
    fidelity: str = "full"
    source_meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.title = scrub_text(str(self.title or ""))
        self.summary = scrub_text(str(self.summary or ""))
        self.content = scrub_text(str(self.content or ""))
        self.what_it_is = scrub_text(str(self.what_it_is or ""))
        self.origin = scrub_text(str(self.origin or ""))
        self.suggested_slug = scrub_text(str(self.suggested_slug or ""))
        self.tokens = max(1, int(self.tokens or 1))
        if self.kind not in KIND_TO_DEFAULT_CATEGORY:
            self.kind = "fact"

    @property
    def tracked(self) -> bool:
        return bool(self.tracked_node_id or self.tracked_name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pill_id": self.pill_id,
            "stratum": self.stratum,
            "group": self.group,
            "kind": self.kind,
            "title": self.title,
            "summary": self.summary,
            "content": self.content,
            "what_it_is": self.what_it_is,
            "tokens": self.tokens,
            "origin": self.origin,
            "suggested_slug": self.suggested_slug,
            "tracked": self.tracked,
            "tracked_node_id": self.tracked_node_id,
            "tracked_name": self.tracked_name,
            "pinned": self.pinned,
            "turn_id": self.turn_id,
            "fidelity": self.fidelity,
            "source_meta": dict(self.source_meta),
        }


@dataclass
class PillGroup:
    """Ordered group of pills under one section heading on the Spatial Pill Wall."""

    title: str
    pills: List[KnowledgePill]


# --------------------------------------------------------------------------- naming helpers


def normalize_block_name(
    raw_name: str,
    max_words: int = 12,
    max_chars: int = 120,
    allow_spaces: bool = True,
) -> str:
    """
    Scrub and normalize a ConceptNode block name, preserving descriptive ~10-word names.

    When `allow_spaces=True`, returns a clean space-separated phrase capped at `max_words`
    (default 12) and `max_chars` (default 120). When `allow_spaces=False`, returns a lowercase
    underscore-separated slug within the same limits.
    """
    cleaned = scrub_text(str(raw_name or ""))
    cleaned = _strip_prompt_wrappers(cleaned)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = cleaned.strip().strip("`\"'")
    if not cleaned:
        return ""

    max_words = max(1, int(max_words))
    max_chars = max(1, int(max_chars))

    if allow_spaces:
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        words = cleaned.split(" ")[:max_words]
        out_words: List[str] = []
        total_len = 0
        for w in words:
            if not w:
                continue
            extra = len(w) + (1 if out_words else 0)
            if total_len + extra > max_chars:
                if not out_words:
                    out_words.append(w[:max_chars])
                break
            out_words.append(w)
            total_len += extra
        return " ".join(out_words).strip()

    tokens = re.findall(r"[A-Za-z0-9]+", cleaned)
    if not tokens:
        return ""
    slug_parts: List[str] = []
    total_len = 0
    for tok in tokens[:max_words]:
        low = tok.lower()
        extra = len(low) + (1 if slug_parts else 0)
        if total_len + extra > max_chars:
            if not slug_parts:
                slug_parts.append(low[:max_chars])
            break
        slug_parts.append(low)
        total_len += extra
    return "_".join(slug_parts).strip("_")


def suggest_block_name(
    text: str,
    fallback: str = "knowledge_pill",
    max_words: int = MAX_BLOCK_NAME_WORDS,
    as_slug: bool = False,
) -> str:
    """
    Extract up to `max_words` (default 10) salient words from `text` after scrubbing secrets
    and stripping markdown/paths/UUIDs/filler, formatting as a phrase or underscore slug.
    """
    raw = scrub_text(str(text or "")).strip()
    if not raw:
        return normalize_block_name(fallback, max_words=max_words, allow_spaces=not as_slug) if as_slug else fallback

    m_req = re.search(r"<USER_REQUEST>(.*?)</USER_REQUEST>", raw, flags=re.DOTALL | re.IGNORECASE)
    if m_req and m_req.group(1).strip():
        raw = m_req.group(1).strip()

    raw = _strip_prompt_wrappers(raw)
    raw = re.sub(r"<REDACTED_[^>]+>", " ", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    raw = re.sub(r"https?://\S+", " ", raw)

    # Preserve basename hint in case the input is primarily a filesystem path.
    path_matches = re.findall(r"(?:/Users/\S+|~/\S+|(?:/[A-Za-z0-9._-]+){2,})", raw)
    cleaned = re.sub(r"(?:/Users/\S+|~/\S+)", " ", raw)
    cleaned = re.sub(r"\b[0-9a-f]{7,40}(?:-[0-9a-f]{4,12})*\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[*_`#~>\[\]()\"']", " ", cleaned)
    cleaned = re.sub(r"[_/\-]+", " ", cleaned)
    cleaned_low = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned).lower()
    cleaned_low = re.sub(r"\s+", " ", cleaned_low).strip()

    for phrase in FILLER_PHRASES:
        cleaned_low = cleaned_low.replace(phrase, " ")

    tokens = [t for t in cleaned_low.split() if len(t) > 1 or t.isdigit()]
    salient: List[str] = []
    seen = set()
    for tok in tokens:
        if tok in STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        salient.append(tok)

    if not salient and path_matches:
        stem = Path(path_matches[0].rstrip(".,;:)")).name
        path_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", stem) if len(t) > 1]
        for tok in path_tokens:
            if tok not in seen:
                seen.add(tok)
                salient.append(tok)

    if not salient:
        salient = [t for t in tokens if t not in set()][:max_words]
        deduped: List[str] = []
        s2 = set()
        for t in salient:
            if t not in s2:
                s2.add(t)
                deduped.append(t)
        salient = deduped

    if not salient:
        return normalize_block_name(fallback, max_words=max_words, allow_spaces=not as_slug) if as_slug else fallback

    chosen = salient[: max(1, int(max_words))]
    if as_slug:
        return normalize_block_name(" ".join(chosen), max_words=max_words, max_chars=120, allow_spaces=False)
    phrase = " ".join(_format_word(w) for w in chosen)
    return normalize_block_name(phrase, max_words=max_words, max_chars=120, allow_spaces=True)


# --------------------------------------------------------------------------- internal helpers


def _make_pill_id(stratum: str, key: str, occ: int = 0) -> str:
    digest = hashlib.sha256(f"{stratum}|{key}|{occ}".encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{stratum}:{digest}"


def _norm_key(name: Optional[str]) -> str:
    if not name:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", scrub_text(name).lower()).strip()


def _shorten_path(path_str: str) -> str:
    if not path_str:
        return ""
    home = str(Path.home())
    if home and path_str.startswith(home):
        return "~" + path_str[len(home) :]
    return path_str


def _concise_title(text: str, fallback: str = "Knowledge Pill", max_words: int = MAX_BLOCK_NAME_WORDS) -> str:
    """Build a crisp readable title (up to ~10 words) keeping natural phrasing."""
    scrubbed = scrub_text(str(text or "")).strip()
    if not scrubbed:
        return fallback
    first_line = scrubbed.splitlines()[0].strip()
    first_line = re.sub(r"^#{1,6}\s+", "", first_line)
    first_line = re.sub(r"^[-*•]\s+", "", first_line)
    first_line = re.sub(r"^\d+[.)]\s+", "", first_line)
    first_line = re.sub(r"[`*_]+", "", first_line).strip()
    norm = normalize_block_name(first_line, max_words=max_words, max_chars=100, allow_spaces=True)
    return norm or fallback


def _infer_kind(text: str, default: str = "fact") -> str:
    low = (text or "").lower()
    if any(w in low for w in ("conflict", "contradict", "bloat", "mismatch", "broken", "regression", "error:", "failed")):
        return "conflict"
    if any(w in low for w in ("must ", "never ", "always ", "do not ", "don't ", "constraint", "commitment", "invariant", "required")):
        return "belief"
    if any(w in low for w in ("decided", "decision", "chose ", "choose ", "adopted ", "switched to", "use passkeys")):
        return "decision"
    if any(w in low for w in ("next step", "todo", "plan ", "want ", "request", "implement ", "add ", "goal")):
        return "idea"
    return default


def _split_markdown_sections(text: str) -> List[Tuple[str, str]]:
    """Split markdown into ordered `(heading, body)` pairs, preserving any preamble."""
    sections: List[Tuple[str, str]] = []
    cur_head = ""
    cur_lines: List[str] = []

    def _flush() -> None:
        nonlocal cur_lines
        body = "\n".join(cur_lines).strip()
        cur_lines = []
        if cur_head or body:
            sections.append((cur_head, body))

    for ln in (text or "").splitlines():
        m = _HEADING_RE.match(ln.strip())
        if m:
            _flush()
            cur_head = m.group(2).strip()
        else:
            cur_lines.append(ln)
    _flush()
    return sections


def _split_body_into_items(body: str) -> List[str]:
    """Split a markdown section body into discrete bullet or paragraph items."""
    lines = (body or "").splitlines()
    if not any(ln.strip() for ln in lines):
        return []

    items: List[str] = []
    cur: List[str] = []
    in_bullets = False

    def _flush() -> None:
        nonlocal cur
        txt = "\n".join(cur).strip()
        cur = []
        if txt:
            items.append(txt)

    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            if not in_bullets:
                _flush()
            elif cur:
                cur.append("")
            continue
        # Top-level bullet (not deeply indented sub-bullet)
        is_indented = ln.startswith(("  ", "\t"))
        m_bul = _BULLET_RE.match(stripped)
        if m_bul and not is_indented:
            _flush()
            in_bullets = True
            cur.append(stripped)
        elif in_bullets and is_indented:
            cur.append(ln.rstrip())
        else:
            if in_bullets and m_bul:
                _flush()
            in_bullets = bool(m_bul) if not cur else in_bullets
            cur.append(ln.rstrip())
    _flush()
    return items


def _has_framing_boilerplate(text: str) -> bool:
    return any(rx.search(text or "") for rx in _FRAMING_PATTERNS)


def _extract_framing_and_remainder(summary_text: str) -> Tuple[Optional[str], str]:
    """Separate leading/embedded compaction resumption boilerplate from structured sections."""
    text = (summary_text or "").strip()
    if not text:
        return None, ""

    lines = text.splitlines()
    first_heading_idx = next((i for i, ln in enumerate(lines) if _HEADING_RE.match(ln.strip())), len(lines))
    preamble = "\n".join(lines[:first_heading_idx]).strip()
    rest = "\n".join(lines[first_heading_idx:]).strip()

    if preamble and _has_framing_boilerplate(preamble):
        return preamble, rest

    # Check if the first heading itself is "RESUMING MY OWN TASK IN PROGRESS..."
    sections = _split_markdown_sections(text)
    if sections:
        head0, body0 = sections[0]
        if _has_framing_boilerplate(head0) or _has_framing_boilerplate(body0):
            frame_txt = f"{head0}\n{body0}".strip() if head0 else body0
            remaining_parts: List[str] = []
            for h, b in sections[1:]:
                if h:
                    remaining_parts.append(f"## {h}\n{b}".strip())
                elif b:
                    remaining_parts.append(b)
            return frame_txt, "\n\n".join(remaining_parts).strip()

    return None, text


def _checkpoint_group_and_kind(heading: str) -> Tuple[str, str]:
    low = (heading or "").lower()
    if any(k in low for k in ("user request", "request", "resum", "goal", "prompt", "intent")):
        return _CHECKPOINT_GROUP_REQUESTS, "idea"
    if any(k in low for k in ("key finding", "finding", "conflict", "constraint", "commitment", "warning", "active context")):
        if any(k in low for k in ("constraint", "commitment")):
            return _CHECKPOINT_GROUP_FINDINGS, "belief"
        if "conflict" in low:
            return _CHECKPOINT_GROUP_FINDINGS, "conflict"
        return _CHECKPOINT_GROUP_FINDINGS, "fact"
    if any(k in low for k in ("next step", "todo", "remaining", "code map", "files already read", "file", "snapshot")):
        default_kind = "idea" if any(k in low for k in ("next", "todo", "remaining")) else "fact"
        return _CHECKPOINT_GROUP_NEXT, default_kind
    if any(k in low for k in ("overview", "done", "completed", "fix", "implemented", "progress", "summary")):
        default_kind = "decision" if any(k in low for k in ("done", "completed", "fix")) else "fact"
        return _CHECKPOINT_GROUP_OVERVIEW, default_kind
    return _CHECKPOINT_GROUP_OVERVIEW, "fact"


def _load_lake_nodes(lake: Any) -> List[Any]:
    if lake is None:
        return []
    if hasattr(lake, "list_concepts"):
        try:
            return list(lake.list_concepts(include_tombstoned=False))
        except TypeError:
            return list(lake.list_concepts())
    return []


def _match_pills_with_lake(pills: List[KnowledgePill], lake: Any) -> None:
    if lake is None or not pills:
        return

    nodes = _load_lake_nodes(lake)
    by_exact: Dict[str, Any] = {}
    by_norm: Dict[str, Any] = {}
    for n in nodes:
        cname = str(getattr(n, "canonical_name", "") or "")
        if cname:
            by_exact[cname.lower()] = n
            nk = _norm_key(cname)
            if nk and nk not in by_norm:
                by_norm[nk] = n

    for pill in pills:
        matched = None
        candidates = [
            pill.source_meta.get("canonical_name"),
            pill.tracked_name,
            pill.suggested_slug,
            pill.title,
        ]
        for cand in candidates:
            if not cand:
                continue
            cs = str(cand).strip()
            matched = by_exact.get(cs.lower()) or by_norm.get(_norm_key(cs))
            if matched is None and hasattr(lake, "get_concept"):
                try:
                    matched = lake.get_concept(cs)
                except Exception:
                    matched = None
            if matched is not None:
                break

        # Match custom-named blocks persisted from this pill via active_value + origin/title
        if matched is None and nodes and pill.content:
            p_content = pill.content.strip()
            for n in nodes:
                n_val = str(getattr(n, "active_value", "") or "").strip()
                if not n_val or n_val != p_content:
                    continue
                n_sum = str(getattr(n, "summary", "") or "")
                if len(p_content) >= 20 or (pill.origin and pill.origin in n_sum) or (pill.title and pill.title in n_sum):
                    matched = n
                    break

        if matched is not None:
            pill.tracked_node_id = getattr(matched, "node_id", None)
            pill.tracked_name = getattr(matched, "canonical_name", None)
            pill.pinned = bool(getattr(matched, "pinned", False))


# --------------------------------------------------------------------------- stratum builders


def _build_capsule_pills(report: Dict[str, Any], well: Any = None) -> List[KnowledgePill]:
    pc = report.get("palace_context") or {}
    pills: List[KnowledgePill] = []
    seen_ids: Dict[str, int] = {}
    seen_names: set[str] = set()

    def _next_id(key: str) -> str:
        occ = seen_ids.get(key, 0)
        seen_ids[key] = occ + 1
        return _make_pill_id("capsule", key, occ)

    well_injected = list(getattr(well, "injected", []) or []) if well is not None else []
    well_fidelity = dict(getattr(well, "fidelity", {}) or {}) if well is not None else {}

    def _add_capsule_block(
        name: str,
        *,
        category: str = "architecture",
        body: str = "",
        fidelity: str = "full",
        pinned: bool = False,
        source_tag: str = "inj",
    ) -> None:
        clean_name = scrub_text(str(name or "")).strip()
        if not clean_name:
            return
        nk = _norm_key(clean_name)
        if nk in seen_names:
            return
        seen_names.add(nk)
        eff_fid = well_fidelity.get(clean_name, fidelity or "full")
        kind = kind_for(category or "architecture")
        if kind not in KIND_TO_DEFAULT_CATEGORY:
            kind = "fact"
        content = scrub_text(body or clean_name)
        toks = estimate_tokens(f"{clean_name} {content}")
        tag = "pin" if pinned else source_tag
        pills.append(
            KnowledgePill(
                pill_id=_next_id(f"block:{clean_name}"),
                stratum="capsule",
                group="WINDOW CAPSULE BLOCKS",
                kind=kind,
                title=normalize_block_name(clean_name, max_words=12, max_chars=100),
                summary=f"{eff_fid} · {toks}t · {tag}",
                content=content,
                what_it_is="Context Palace block actively loaded into this window's capsule.",
                tokens=toks,
                origin=f"capsule · {category or 'block'}",
                suggested_slug=normalize_block_name(clean_name, max_words=MAX_BLOCK_NAME_WORDS),
                pinned=pinned,
                fidelity=eff_fid,
                source_meta={"canonical_name": clean_name, "category": category, "source": source_tag},
            )
        )

    for item in pc.get("injected_concepts") or []:
        if not isinstance(item, dict):
            continue
        _add_capsule_block(
            str(item.get("name") or ""),
            category=str(item.get("category") or "architecture"),
            body=str(item.get("summary") or item.get("value") or ""),
            fidelity=str(item.get("fidelity") or "full"),
            pinned=bool(item.get("pinned", False)),
            source_tag="inj",
        )

    for cname in well_injected:
        _add_capsule_block(str(cname), fidelity=well_fidelity.get(str(cname), "full"), source_tag="inj")

    for node in pc.get("pinned_nodes") or []:
        if isinstance(node, dict):
            _add_capsule_block(
                str(node.get("canonical_name") or node.get("name") or ""),
                category=str(node.get("category") or "constraint"),
                body=str(node.get("active_value") or node.get("summary") or ""),
                fidelity=str(node.get("fidelity") or "full"),
                pinned=True,
                source_tag="pin",
            )
        elif hasattr(node, "canonical_name"):
            _add_capsule_block(
                str(getattr(node, "canonical_name", "")),
                category=str(getattr(node, "category", "constraint")),
                body=str(getattr(node, "active_value", "") or getattr(node, "summary", "")),
                pinned=True,
                source_tag="pin",
            )
        elif isinstance(node, str):
            _add_capsule_block(node, pinned=True, source_tag="pin")

    for cname in pc.get("pinned_concept_names") or []:
        _add_capsule_block(str(cname), category="constraint", pinned=True, source_tag="pin")

    for node in pc.get("task_relevant_nodes") or []:
        if isinstance(node, dict):
            _add_capsule_block(
                str(node.get("canonical_name") or node.get("name") or ""),
                category=str(node.get("category") or "task"),
                body=str(node.get("active_value") or node.get("summary") or ""),
                fidelity=str(node.get("fidelity") or "summary"),
                pinned=bool(node.get("pinned", False)),
                source_tag="rel",
            )
        elif hasattr(node, "canonical_name"):
            _add_capsule_block(
                str(getattr(node, "canonical_name", "")),
                category=str(getattr(node, "category", "task")),
                body=str(getattr(node, "active_value", "") or getattr(node, "summary", "")),
                pinned=bool(getattr(node, "pinned", False)),
                source_tag="rel",
            )
        elif isinstance(node, str):
            _add_capsule_block(node, category="task", source_tag="rel")

    # Sidecar markdown + sidecar notes
    sidecar_texts: List[str] = []
    if pc.get("sidecar_markdown"):
        sidecar_texts.append(str(pc["sidecar_markdown"]))
    sidecar_notes = pc.get("sidecar_notes")
    if isinstance(sidecar_notes, list):
        sidecar_texts.extend(str(x) for x in sidecar_notes if x)
    elif isinstance(sidecar_notes, str) and sidecar_notes.strip():
        sidecar_texts.append(sidecar_notes)

    seen_sidecar_lines: set[str] = set()
    sidecar_origin = _shorten_path(str(pc.get("sidecar_path") or "sidecar_capsule.md"))
    for raw_block in sidecar_texts:
        for raw_ln in raw_block.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            scrubbed_ln = scrub_text(ln)
            if scrubbed_ln in seen_sidecar_lines:
                continue
            seen_sidecar_lines.add(scrubbed_ln)

            m = _SIDECAR_BULLET_RE.match(scrubbed_ln)
            tag = ""
            body = scrubbed_ln
            if m:
                tag = (m.group(1) or "").strip().lower()
                body = m.group(2).strip()
            kind = tag if tag in KIND_TO_DEFAULT_CATEGORY else _infer_kind(body, default="fact")
            cand_name = ""
            if ":" in body:
                left, right = body.split(":", 1)
                if 1 <= len(left.split()) <= 10 and right.strip():
                    cand_name = left.strip()
            title = _concise_title(cand_name or body, fallback="Sidecar Note")
            toks = estimate_tokens(body)
            pills.append(
                KnowledgePill(
                    pill_id=_next_id(f"sidecar:{body}"),
                    stratum="capsule",
                    group="SIDECAR & SESSION DELTAS",
                    kind=kind,
                    title=title,
                    summary=f"{kind} · {toks}t · sidecar",
                    content=body,
                    what_it_is="Sidecar capsule delta note written for reactive context injection.",
                    tokens=toks,
                    origin=sidecar_origin or "sidecar",
                    suggested_slug=suggest_block_name(body, fallback=title, max_words=MAX_BLOCK_NAME_WORDS),
                    fidelity="full",
                    source_meta={"canonical_name": cand_name} if cand_name else {},
                )
            )

    return pills


def _build_checkpoint_pills(report: Dict[str, Any]) -> List[KnowledgePill]:
    tc = report.get("transcript_context") or {}
    cps = tc.get("compaction_summaries") or []
    pills: List[KnowledgePill] = []
    seen_ids: Dict[str, int] = {}

    def _next_id(key: str) -> str:
        occ = seen_ids.get(key, 0)
        seen_ids[key] = occ + 1
        return _make_pill_id("checkpoint", key, occ)

    for cp in cps[-3:]:
        if not isinstance(cp, dict):
            continue
        cp_kind = str(cp.get("kind") or "compaction")
        step_idx = cp.get("step_index")
        step_str = f"step {step_idx}" if step_idx is not None else "latest"
        origin = f"{cp_kind} · {step_str}"
        raw_summary = scrub_text(str(cp.get("summary") or "").strip())
        if not raw_summary:
            continue

        frame_text, remainder = _extract_framing_and_remainder(raw_summary)
        if frame_text:
            toks = estimate_tokens(frame_text)
            pills.append(
                KnowledgePill(
                    pill_id=_next_id(f"{origin}:frame:{frame_text[:80]}"),
                    stratum="checkpoint",
                    group=_CHECKPOINT_GROUP_REQUESTS,
                    kind="idea",
                    title="Compaction Resumption Frame",
                    summary=f"idea · {toks}t · {step_str}",
                    content=frame_text,
                    what_it_is="Compaction resumption framing directive injected when prior chat history was truncated.",
                    tokens=toks,
                    origin=origin,
                    suggested_slug=suggest_block_name(
                        frame_text,
                        fallback="Compaction Resumption Frame",
                        max_words=MAX_BLOCK_NAME_WORDS,
                    ),
                    source_meta={"step_index": step_idx, "checkpoint_kind": cp_kind, "section": "resumption_frame"},
                )
            )

        if not remainder:
            continue

        sections = _split_markdown_sections(remainder)
        if not sections:
            sections = [("", remainder)]

        for heading, body in sections:
            group_title, section_kind = _checkpoint_group_and_kind(heading)
            items = _split_body_into_items(body) if body else ([heading] if heading else [])
            for item in items:
                clean_item = scrub_text(item.strip())
                if not clean_item:
                    continue
                kind = _infer_kind(f"{heading} {clean_item}", default=section_kind)
                toks = estimate_tokens(clean_item)
                title = _concise_title(clean_item, fallback=heading or "Checkpoint Note", max_words=MAX_BLOCK_NAME_WORDS)
                pills.append(
                    KnowledgePill(
                        pill_id=_next_id(f"{origin}:{heading}:{clean_item[:80]}"),
                        stratum="checkpoint",
                        group=group_title,
                        kind=kind,
                        title=title,
                        summary=f"{kind} · {toks}t · {step_str}",
                        content=clean_item,
                        what_it_is=(
                            f"Compaction checkpoint item from '{heading}' preserved across context compaction."
                            if heading
                            else "Compaction checkpoint note preserved across context truncation."
                        ),
                        tokens=toks,
                        origin=origin,
                        suggested_slug=suggest_block_name(
                            f"{heading} {clean_item}" if heading else clean_item,
                            fallback=title,
                            max_words=MAX_BLOCK_NAME_WORDS,
                        ),
                        source_meta={"step_index": step_idx, "checkpoint_kind": cp_kind, "section": heading},
                    )
                )

    return pills


def _read_instruction_body(entry: Dict[str, Any]) -> Tuple[str, int]:
    path_str = str(entry.get("path") or "").strip()
    est_tokens = int(entry.get("tokens") or entry.get("est_tokens") or 0)
    explicit = entry.get("content") or entry.get("text")
    if isinstance(explicit, str) and explicit.strip():
        scrubbed = scrub_text(explicit)
        if est_tokens <= 0:
            est_tokens = estimate_tokens(scrubbed)
        return scrubbed, est_tokens

    if path_str:
        p = Path(path_str).expanduser()
        try:
            if p.is_file():
                raw = p.read_text(encoding="utf-8", errors="ignore")
                if est_tokens <= 0:
                    est_tokens = estimate_tokens(raw)
                return scrub_text(raw[:_RULE_DISK_READ_LIMIT]), est_tokens
        except OSError:
            pass

    preview = scrub_text(str(entry.get("preview") or "").strip())
    if est_tokens <= 0 and preview:
        est_tokens = estimate_tokens(preview)
    return preview, est_tokens


def _build_rules_pills(report: Dict[str, Any]) -> List[KnowledgePill]:
    inst = report.get("instruction_files") or []
    tc = report.get("transcript_context") or {}
    atts = tc.get("attachments") or []
    pills: List[KnowledgePill] = []
    seen_ids: Dict[str, int] = {}

    def _next_id(key: str) -> str:
        occ = seen_ids.get(key, 0)
        seen_ids[key] = occ + 1
        return _make_pill_id("rules", key, occ)

    for entry in inst:
        if not isinstance(entry, dict):
            continue
        raw_path = str(entry.get("path") or entry.get("name") or "rules.md")
        display_path = _shorten_path(raw_path)
        scope = str(entry.get("scope") or "").strip()
        group_title = f"[{scope}] {display_path}" if scope else display_path
        body, est_tokens = _read_instruction_body(entry)

        if est_tokens > _RULE_BLOAT_THRESHOLD_TOKENS:
            bloat_msg = (
                f"{display_path} is ~{est_tokens:,} tokens (exceeds {_RULE_BLOAT_THRESHOLD_TOKENS:,} token threshold) "
                "and consumes significant prompt headroom on every turn."
            )
            pills.append(
                KnowledgePill(
                    pill_id=_next_id(f"bloat:{raw_path}"),
                    stratum="rules",
                    group=group_title,
                    kind="conflict",
                    title=normalize_block_name(f"Rule File Bloat {Path(raw_path).name} {est_tokens} Tokens"),
                    summary=f"conflict · {est_tokens}t · bloat",
                    content=bloat_msg,
                    what_it_is="Rule file bloat warning: oversized instruction file loaded into every session turn.",
                    tokens=max(1, est_tokens),
                    origin=display_path,
                    suggested_slug=suggest_block_name(
                        f"Rule File Bloat {Path(raw_path).name} Over Ten Thousand Tokens",
                        max_words=MAX_BLOCK_NAME_WORDS,
                    ),
                    source_meta={"path": raw_path, "scope": scope, "est_tokens": est_tokens, "bloat": True},
                )
            )

        if not body:
            fallback_txt = f"Loaded rule file {display_path} (~{max(1, est_tokens):,} tokens)"
            pills.append(
                KnowledgePill(
                    pill_id=_next_id(f"file:{raw_path}"),
                    stratum="rules",
                    group=group_title,
                    kind="fact",
                    title=normalize_block_name(f"{Path(raw_path).name} Instruction File"),
                    summary=f"fact · {max(1, est_tokens)}t · {scope or 'rule'}",
                    content=fallback_txt,
                    what_it_is="Instruction file loaded into the window's system rules.",
                    tokens=max(1, est_tokens),
                    origin=display_path,
                    suggested_slug=suggest_block_name(fallback_txt, max_words=MAX_BLOCK_NAME_WORDS),
                    source_meta={"path": raw_path, "scope": scope},
                )
            )
            continue

        sections = _split_markdown_sections(body)
        if not sections:
            sections = [("", body)]

        for heading, sec_body in sections:
            items = _split_body_into_items(sec_body) if sec_body else ([heading] if heading else [])
            if not items and heading:
                items = [heading]
            for item in items:
                clean_item = scrub_text(item.strip())
                if not clean_item:
                    continue
                kind = _infer_kind(f"{heading} {clean_item}", default="belief")
                toks = estimate_tokens(clean_item)
                title_src = f"{heading}: {clean_item}" if (heading and not clean_item.lower().startswith(heading.lower())) else clean_item
                title = _concise_title(title_src, fallback=heading or Path(raw_path).name, max_words=MAX_BLOCK_NAME_WORDS)
                pills.append(
                    KnowledgePill(
                        pill_id=_next_id(f"{raw_path}:{heading}:{clean_item[:80]}"),
                        stratum="rules",
                        group=group_title,
                        kind=kind,
                        title=title,
                        summary=f"{kind} · {toks}t · {scope or 'rule'}",
                        content=clean_item,
                        what_it_is=f"Instruction directive loaded from {display_path}" + (f" ({heading})" if heading else "") + ".",
                        tokens=toks,
                        origin=display_path,
                        suggested_slug=suggest_block_name(
                            f"{heading} {clean_item}" if heading else clean_item,
                            fallback=title,
                            max_words=MAX_BLOCK_NAME_WORDS,
                        ),
                        source_meta={"path": raw_path, "scope": scope, "heading": heading},
                    )
                )

    for att in atts:
        if not isinstance(att, dict):
            continue
        label = scrub_text(str(att.get("label") or att.get("kind") or "Hook Attachment"))
        att_kind = str(att.get("kind") or "hook")
        preview = scrub_text(str(att.get("preview") or att.get("content") or label).strip())
        toks = estimate_tokens(preview)
        pill_kind = "idea" if "hook" in att_kind else "fact"
        pills.append(
            KnowledgePill(
                pill_id=_next_id(f"att:{att_kind}:{label}:{preview[:60]}"),
                stratum="rules",
                group="LIVE HOOK ATTACHMENTS",
                kind=pill_kind,
                title=_concise_title(label, fallback="Hook Attachment", max_words=MAX_BLOCK_NAME_WORDS),
                summary=f"{pill_kind} · {toks}t · hook",
                content=preview,
                what_it_is="Live hook or session attachment injected into the transcript context.",
                tokens=toks,
                origin=f"attachment · {att_kind}",
                suggested_slug=suggest_block_name(f"{label} {preview}", fallback=label, max_words=MAX_BLOCK_NAME_WORDS),
                source_meta={"attachment_kind": att_kind, "label": label},
            )
        )

    return pills


def _build_files_pills(report: Dict[str, Any]) -> List[KnowledgePill]:
    tc = report.get("transcript_context") or {}
    files = tc.get("files_touched") or []
    tools = tc.get("tools_used") or {}
    pills: List[KnowledgePill] = []
    seen_ids: Dict[str, int] = {}

    def _next_id(key: str) -> str:
        occ = seen_ids.get(key, 0)
        seen_ids[key] = occ + 1
        return _make_pill_id("files", key, occ)

    for f in files:
        if isinstance(f, dict):
            fpath = scrub_text(str(f.get("path") or "").strip())
            refs = int(f.get("references") or 1)
        else:
            fpath = scrub_text(str(f or "").strip())
            refs = 1
        if not fpath:
            continue
        short_p = _shorten_path(fpath)
        fname = Path(fpath).name or short_p
        content = f"{short_p} (referenced {refs}× in session trajectory)"
        toks = estimate_tokens(content)
        pills.append(
            KnowledgePill(
                pill_id=_next_id(f"file:{fpath}"),
                stratum="files",
                group="HOT FILES TOUCHED IN WINDOW",
                kind="fact",
                title=normalize_block_name(f"{fname} ({refs}×)", max_words=MAX_BLOCK_NAME_WORDS),
                summary=f"fact · {toks}t · {refs}×",
                content=content,
                what_it_is="File read, edited, or referenced by tool calls in this session window.",
                tokens=toks,
                origin=f"file · {short_p}",
                suggested_slug=suggest_block_name(f"{fname} file touched in session", fallback=fname, max_words=MAX_BLOCK_NAME_WORDS),
                source_meta={"path": fpath, "references": refs},
            )
        )

    tool_items: Iterable[Tuple[str, Any]]
    if isinstance(tools, dict):
        tool_items = tools.items()
    elif isinstance(tools, list):
        tool_items = [(str(t.get("name", t)), t.get("count", 1)) if isinstance(t, dict) else (str(t), 1) for t in tools]
    else:
        tool_items = []

    for tool_name, count_raw in tool_items:
        tname = scrub_text(str(tool_name or "").strip())
        if not tname:
            continue
        cnt = int(count_raw or 1)
        kind = "decision" if tname.lower() in _MUTATING_TOOLS else "idea"
        content = f"Tool `{tname}` invoked {cnt} time(s) during the session trajectory."
        toks = estimate_tokens(content)
        pills.append(
            KnowledgePill(
                pill_id=_next_id(f"tool:{tname}"),
                stratum="files",
                group="TOOLS INVOKED IN TRAJECTORY",
                kind=kind,
                title=normalize_block_name(f"Tool {tname} ({cnt}×)", max_words=MAX_BLOCK_NAME_WORDS),
                summary=f"{kind} · {toks}t · {cnt}×",
                content=content,
                what_it_is="Tool call frequency recorded inside the active context window.",
                tokens=toks,
                origin=f"tool · {tname}",
                suggested_slug=suggest_block_name(f"Tool {tname} invoked in trajectory", fallback=tname, max_words=MAX_BLOCK_NAME_WORDS),
                source_meta={"tool": tname, "count": cnt},
            )
        )

    return pills


def _build_turns_pills(report: Dict[str, Any]) -> List[KnowledgePill]:
    turns = report.get("turns") or []
    pills: List[KnowledgePill] = []
    seen_ids: Dict[str, int] = {}

    def _next_id(key: str) -> str:
        occ = seen_ids.get(key, 0)
        seen_ids[key] = occ + 1
        return _make_pill_id("turns", key, occ)

    for idx, t in enumerate(turns, start=1):
        if not isinstance(t, dict):
            continue
        tid_raw = t.get("turn_id")
        tid = int(tid_raw) if tid_raw is not None else idx
        role = str(t.get("role") or "assistant").strip().lower()
        is_user = role in ("user", "human", "operator")
        role_tag = "YOU" if is_user else "ASST"
        content = scrub_text(str(t.get("content") or "").strip())
        if not content:
            continue

        default_kind = "idea" if is_user else "fact"
        kind = _infer_kind(content, default=default_kind)
        toks = estimate_tokens(content)
        turn_summary = suggest_block_name(content, fallback=f"turn {tid}", max_words=9)
        title = normalize_block_name(f"T{tid} {role_tag}: {turn_summary}", max_words=12, max_chars=110)

        pills.append(
            KnowledgePill(
                pill_id=_next_id(f"T{tid}:{role}:{content[:60]}"),
                stratum="turns",
                group="CHRONOLOGICAL CONVERSATION TURNS",
                kind=kind,
                title=title,
                summary=f"{kind} · {toks}t · T{tid} {role_tag}",
                content=content,
                what_it_is=(
                    f"User prompt at turn {tid} in the live conversation window."
                    if is_user
                    else f"Assistant response at turn {tid} in the live conversation window."
                ),
                tokens=toks,
                origin=f"turn {tid} · {role}",
                suggested_slug=suggest_block_name(content, fallback=f"turn_{tid}", max_words=MAX_BLOCK_NAME_WORDS),
                turn_id=tid,
                source_meta={"turn_id": tid, "role": role, "timestamp": t.get("timestamp", 0.0)},
            )
        )

    return pills


# --------------------------------------------------------------------------- public API


def build_stratum_pills(
    report: Optional[Dict[str, Any]],
    stratum: str,
    lake: Any = None,
    well: Any = None,
) -> List[KnowledgePill]:
    """Decompose one X-Ray stratum (`capsule|checkpoint|rules|files|turns`) into `KnowledgePill`s."""
    if not report or not isinstance(report, dict):
        return []
    key = (stratum or "").strip().lower()
    if key == "capsule":
        pills = _build_capsule_pills(report, well=well)
    elif key == "checkpoint":
        pills = _build_checkpoint_pills(report)
    elif key == "rules":
        pills = _build_rules_pills(report)
    elif key == "files":
        pills = _build_files_pills(report)
    elif key == "turns":
        pills = _build_turns_pills(report)
    else:
        return []

    _match_pills_with_lake(pills, lake)
    return pills


def build_all_xray_pills(
    report: Optional[Dict[str, Any]],
    lake: Any = None,
    well: Any = None,
) -> Dict[str, List[KnowledgePill]]:
    """Decompose all 5 Session Context X-Ray strata into `KnowledgePill` lists."""
    return {
        stratum: build_stratum_pills(report, stratum, lake=lake, well=well)
        for stratum in STRATUM_ORDER
    }


def group_pills(pills: Sequence[KnowledgePill], filter_mode: str = "all") -> List[PillGroup]:
    """Filter pills by `'all' | 'tracked' | 'ephemeral'` and group in order of appearance."""
    mode = (filter_mode or "all").strip().lower()
    if mode not in PILL_FILTER_MODES:
        mode = "all"

    groups: Dict[str, List[KnowledgePill]] = {}
    order: List[str] = []
    for pill in pills:
        if mode == "tracked" and not pill.tracked:
            continue
        if mode == "ephemeral" and pill.tracked:
            continue
        gname = pill.group or "ITEMS"
        if gname not in groups:
            groups[gname] = []
            order.append(gname)
        groups[gname].append(pill)

    return [PillGroup(title=g, pills=groups[g]) for g in order]


def pill_tracking_counts(
    pills_by_stratum: Mapping[str, Sequence[KnowledgePill]],
) -> Dict[str, Tuple[int, int]]:
    """Return `{stratum: (tracked_count, total_count)}` for each stratum in `pills_by_stratum`."""
    return {
        stratum: (sum(1 for p in plist if p.tracked), len(plist))
        for stratum, plist in pills_by_stratum.items()
    }


def track_pill_as_block(
    lake: Any,
    pill: KnowledgePill,
    *,
    kind_override: Optional[str] = None,
    custom_name: Optional[str] = None,
    pin: bool = False,
    agent_id: str = "operator",
) -> Any:
    """
    Persist an X-Ray `KnowledgePill` as a first-class `ConceptNode` block in `lake`.

    Supports descriptive block names up to ~10-12 words / 120 chars, updates existing nodes
    when already tracked, mutates `pill` tracking fields in-place, and returns the `ConceptNode`.
    """
    if lake is None:
        raise ValueError("Cannot track pill without a ContextLake instance")

    kind = (kind_override or pill.kind or "fact").strip().lower()
    if kind not in KIND_TO_DEFAULT_CATEGORY:
        kind = "fact"
    category = KIND_TO_DEFAULT_CATEGORY[kind]

    raw_name = custom_name if (custom_name is not None and custom_name.strip()) else (
        pill.tracked_name or pill.suggested_slug or pill.title
    )
    block_name = normalize_block_name(raw_name, max_words=12, max_chars=120, allow_spaces=True)
    if not block_name:
        block_name = normalize_block_name(pill.title or "knowledge_pill", max_words=12, max_chars=120, allow_spaces=True) or "knowledge_pill"

    clean_value = scrub_text(pill.content or pill.title or block_name)
    clean_summary = scrub_text(f"{pill.title} · {pill.origin}")

    existing = None
    if pill.tracked_node_id and hasattr(lake, "get_concept"):
        existing = lake.get_concept(pill.tracked_node_id)
    if existing is None and hasattr(lake, "get_concept"):
        existing = lake.get_concept(block_name)

    if existing is not None:
        new_pinned = True if pin else bool(getattr(existing, "pinned", False))
        node = lake.update_concept(
            existing.node_id,
            clean_value,
            summary=clean_summary,
            source_agent_id=agent_id or "operator",
            provenance_type="operator_crud",
            turn_id=int(pill.turn_id or 0),
            pinned=new_pinned,
            category=category,
            canonical_name=block_name,
        )
    else:
        node = lake.create_concept(
            canonical_name=block_name,
            category=category,
            value=clean_value,
            summary=clean_summary,
            source_agent_id=agent_id or "operator",
            provenance_type="operator_crud",
            turn_id=int(pill.turn_id or 0),
            pinned=bool(pin),
        )

    pill.tracked_node_id = node.node_id
    pill.tracked_name = node.canonical_name
    pill.pinned = bool(node.pinned)
    pill.kind = kind
    return node
