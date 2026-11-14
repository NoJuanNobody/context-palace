"""
Transcript & Surrounding Chat Log Resolution for Context Palace.

Parses multi-harness coding agent transcripts (Antigravity, Claude Code, Codex,
plain JSON, Markdown) with secret scrubbing (`scrub_text`), resolves +/-N turns
of surrounding conversation around any `BeliefRevision` or `ConceptNode`, and
supplies full session trajectory logs without importing Textual.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from context_palace.secrets import scrub_text

_WORD_RE = re.compile(r"[a-z0-9]+")
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", flags=re.DOTALL | re.IGNORECASE)
_SYSTEM_NOISE_RE = re.compile(
    r"<(?:SYSTEM_MESSAGE|CONTEXT_SUMMARY)>.*?</(?:SYSTEM_MESSAGE|CONTEXT_SUMMARY)>",
    flags=re.DOTALL | re.IGNORECASE,
)


@dataclass
class ChatTurnContext:
    """One scrubbed conversational turn rendered around a concept/memory revision."""

    agent_id: str
    turn_id: int
    role: str
    content: str
    timestamp: float = 0.0
    is_target: bool = False
    step_type: str = ""
    extracted_concepts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "is_target": self.is_target,
            "step_type": self.step_type,
            "extracted_concepts": list(self.extracted_concepts),
        }


def parse_timestamp_value(raw: Any) -> float:
    """Convert numeric or ISO-8601 timestamp fields into UNIX epoch seconds."""
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return 0.0
        try:
            val = float(s)
            return val / 1000.0 if val > 1e12 else val
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            return datetime.fromisoformat(iso).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _flatten_content_blocks(raw: Any) -> str:
    """Extract clean readable text from string or Claude/Codex structured content blocks."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        if raw.get("type") in ("tool_use", "tool_result", "thinking", "reasoning"):
            return ""
        for k in ("text", "content", "message"):
            if isinstance(raw.get(k), str):
                return raw[k]
        if isinstance(raw.get("content"), list):
            return _flatten_content_blocks(raw["content"])
        return ""
    if isinstance(raw, list):
        parts: List[str] = []
        for item in raw:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "").lower()
                if btype in ("tool_use", "tool_result", "thinking", "reasoning"):
                    continue
                txt = item.get("text") or item.get("output_text") or item.get("input_text") or ""
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _clean_user_or_agent_text(raw_text: str, role: str) -> str:
    """Strip Antigravity wrapper tags and noise while keeping user/agent wording intact."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    if role in ("user", "operator"):
        m_req = _USER_REQUEST_RE.search(text)
        if m_req and m_req.group(1).strip():
            text = m_req.group(1).strip()
        else:
            stripped = _SYSTEM_NOISE_RE.sub("", text).strip()
            if stripped:
                text = stripped
            elif "<SYSTEM_MESSAGE>" in text or "<CONTEXT_SUMMARY>" in text:
                return ""

    lines = [ln.rstrip() for ln in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return ""
    return scrub_text(cleaned)


def _extract_jsonl_turn(obj: Dict[str, Any], seq_idx: int) -> Optional[Dict[str, Any]]:
    """Normalize one JSONL record across Antigravity, Claude Code, Codex, and generic schemas."""
    if obj.get("isMeta") is True:
        return None

    ts = parse_timestamp_value(obj.get("created_at") or obj.get("timestamp") or obj.get("ts"))
    raw_type = str(obj.get("type") or "").strip()
    raw_role = str(obj.get("role") or "").strip()

    # 1. Antigravity trajectory JSONL (`USER_INPUT`, `PLANNER_RESPONSE`)
    if raw_type in ("USER_INPUT", "PLANNER_RESPONSE"):
        role = "user" if raw_type == "USER_INPUT" else "assistant"
        raw_content = obj.get("content") or obj.get("message") or obj.get("text") or ""
        text = _clean_user_or_agent_text(_flatten_content_blocks(raw_content), role)
        if not text:
            return None
        step_raw = obj.get("turn_id") if obj.get("turn_id") is not None else obj.get("step_index")
        turn_id = int(step_raw) if isinstance(step_raw, int) and step_raw > 0 else seq_idx
        return {"turn_id": turn_id, "role": role, "content": text, "timestamp": ts, "step_type": raw_type}

    # 2. Codex `event_msg` (`user_message`, `agent_message`) and `response_item`
    if raw_type == "event_msg" and isinstance(obj.get("payload"), dict):
        payload = obj["payload"]
        ptype = str(payload.get("type") or "")
        if ptype in ("user_message", "agent_message"):
            role = "user" if ptype == "user_message" else "assistant"
            raw_content = payload.get("message") or payload.get("text") or payload.get("content") or ""
            text = _clean_user_or_agent_text(_flatten_content_blocks(raw_content), role)
            if not text:
                return None
            return {"turn_id": seq_idx, "role": role, "content": text, "timestamp": ts, "step_type": f"codex:{ptype}"}
        return None

    if raw_type == "response_item" and isinstance(obj.get("payload"), dict):
        payload = obj["payload"]
        if str(payload.get("type") or "") != "message":
            return None
        prole = str(payload.get("role") or "").lower()
        if prole not in ("user", "assistant"):
            return None
        text = _clean_user_or_agent_text(_flatten_content_blocks(payload.get("content")), prole)
        if not text:
            return None
        return {
            "turn_id": seq_idx,
            "role": prole,
            "content": text,
            "timestamp": ts,
            "step_type": f"codex:response_item:{prole}",
        }

    # 3. Claude Code JSONL (`type` in `user`/`assistant`, nested `message.content`)
    if raw_type in ("user", "human", "assistant", "agent", "operator") or raw_role in (
        "user",
        "human",
        "assistant",
        "agent",
        "operator",
    ):
        r_src = (raw_role or raw_type).lower()
        role = "user" if r_src in ("user", "human") else ("operator" if r_src == "operator" else "assistant")
        msg = obj.get("message")
        raw_content = msg.get("content") if isinstance(msg, dict) and "content" in msg else (
            obj.get("content") or obj.get("text") or (msg if isinstance(msg, str) else "")
        )
        text = _clean_user_or_agent_text(_flatten_content_blocks(raw_content), role)
        if not text:
            return None
        step_raw = obj.get("turn_id") or obj.get("step_index")
        turn_id = int(step_raw) if isinstance(step_raw, int) and step_raw > 0 else seq_idx
        return {"turn_id": turn_id, "role": role, "content": text, "timestamp": ts, "step_type": raw_type or role}

    return None


def _parse_markdown_turns(raw_text: str) -> List[Dict[str, Any]]:
    """Parse lightweight markdown transcripts with `## User` / `**Assistant:**` markers."""
    turns: List[Dict[str, Any]] = []
    cur_role = "assistant"
    cur_lines: List[str] = []
    header_re = re.compile(r"^(?:#{1,4}\s+|\*\*)(user|you|operator|assistant|agent|claude|gemini|codex)\b[:* ]*(.*)$", re.I)

    def _flush() -> None:
        nonlocal cur_lines
        body = _clean_user_or_agent_text("\n".join(cur_lines), cur_role)
        cur_lines = []
        if body:
            turns.append(
                {
                    "turn_id": len(turns) + 1,
                    "role": cur_role,
                    "content": body,
                    "timestamp": 0.0,
                    "step_type": "markdown",
                }
            )

    for ln in raw_text.splitlines():
        m = header_re.match(ln.strip())
        if m:
            _flush()
            tag = m.group(1).lower()
            cur_role = "user" if tag in ("user", "you", "operator") else "assistant"
            rest = m.group(2).strip()
            if rest:
                cur_lines.append(rest)
        else:
            cur_lines.append(ln)
    _flush()
    return turns


def parse_transcript_turns(transcript_path: str, limit: int = 2000) -> List[Dict[str, Any]]:
    """
    Read and parse a `.jsonl`, `.json`, or `.md` transcript file into normalized,
    secret-scrubbed conversational turn dicts (`turn_id`, `role`, `content`, `timestamp`, `step_type`).
    """
    if not transcript_path or not isinstance(transcript_path, str):
        return []
    path = Path(transcript_path).expanduser()
    if not path.exists() or not path.is_file():
        return []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    if not raw_text.strip():
        return []

    turns: List[Dict[str, Any]] = []
    suffix = path.suffix.lower()

    if suffix == ".jsonl" or (raw_text.lstrip().startswith("{") and "\n" in raw_text.strip()):
        seq_idx = 0
        last_sig: Optional[Tuple[str, str]] = None
        for line in raw_text.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            seq_idx += 1
            parsed = _extract_jsonl_turn(obj, seq_idx=seq_idx)
            if parsed is None:
                continue
            sig = (parsed["role"], parsed["content"][:160])
            if sig == last_sig:
                continue
            last_sig = sig
            turns.append(parsed)
    elif suffix == ".json":
        try:
            data = json.loads(raw_text)
        except Exception:
            data = None
        items = data.get("messages", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            parsed = _extract_jsonl_turn(item, seq_idx=idx)
            if parsed is not None:
                turns.append(parsed)
    else:
        turns = _parse_markdown_turns(raw_text)

    if limit > 0 and len(turns) > limit:
        turns = turns[-limit:]
    return turns


def _pick_focus_index(turns: Sequence[Dict[str, Any]], turn_id: int, value_hint: str) -> int:
    """Choose the best matching turn index by exact `turn_id`, lexical overlap, or nearest turn."""
    if not turns:
        return 0

    if turn_id > 0:
        for i, t in enumerate(turns):
            if int(t.get("turn_id", -1)) == int(turn_id):
                return i

    hint_tokens = {w for w in _WORD_RE.findall((value_hint or "").lower()) if len(w) > 2}
    if hint_tokens:
        best_i = -1
        best_score = 0.0
        for i, t in enumerate(turns):
            c_tokens = {w for w in _WORD_RE.findall(str(t.get("content", "")).lower()) if len(w) > 2}
            overlap = len(hint_tokens & c_tokens)
            if overlap == 0:
                continue
            score = overlap + (0.2 if t.get("role") == "user" else 0.0)
            if turn_id > 0:
                score -= abs(int(t.get("turn_id", i + 1)) - int(turn_id)) * 0.01
            if score > best_score:
                best_score = score
                best_i = i
        if best_i >= 0:
            return best_i

    if turn_id > 0:
        return min(range(len(turns)), key=lambda i: abs(int(turns[i].get("turn_id", i + 1)) - int(turn_id)))
    return len(turns) - 1


def _turns_to_context(
    agent_id: str,
    turns: Sequence[Dict[str, Any]],
    focus_idx: Optional[int] = None,
    target_turn_id: Optional[int] = None,
    concepts_by_turn: Optional[Dict[int, List[str]]] = None,
) -> List[ChatTurnContext]:
    out: List[ChatTurnContext] = []
    cmap = concepts_by_turn or {}
    for i, t in enumerate(turns):
        tid = int(t.get("turn_id") or (i + 1))
        is_t = (i == focus_idx) if focus_idx is not None else (target_turn_id is not None and tid == int(target_turn_id))
        out.append(
            ChatTurnContext(
                agent_id=agent_id,
                turn_id=tid,
                role=str(t.get("role") or "assistant"),
                content=scrub_text(str(t.get("content") or "")),
                timestamp=float(t.get("timestamp") or 0.0),
                is_target=is_t,
                step_type=str(t.get("step_type") or ""),
                extracted_concepts=list(cmap.get(tid, [])),
            )
        )
    if out and not any(c.is_target for c in out) and target_turn_id is not None and target_turn_id > 0:
        nearest = min(range(len(out)), key=lambda idx: abs(out[idx].turn_id - int(target_turn_id)))
        out[nearest].is_target = True
    return out


def _concepts_by_turn_map(lake: Any, agent_id: str) -> Dict[int, List[str]]:
    if lake is None or not hasattr(lake, "list_turn_concepts"):
        return {}
    try:
        return dict(lake.list_turn_concepts(agent_id))
    except Exception:
        return {}


def resolve_surrounding_chat(
    lake: Any,
    agent_id: str,
    turn_id: int,
    value_hint: str = "",
    window: int = 2,
    transcript_path: Optional[str] = None,
) -> Tuple[List[ChatTurnContext], str]:
    """
    Resolve +/- `window` conversational turns surrounding `(agent_id, turn_id)`.
    Tries SQLite `chat_turns`, then on-disk `transcript_path`, then neighboring
    same-agent revisions so the caller never receives fabricated dialogue.
    """
    tid = int(turn_id or 0)
    cmap = _concepts_by_turn_map(lake, agent_id)

    # 1. SQLite `chat_turns` table
    if lake is not None and hasattr(lake, "get_turn_context") and agent_id:
        try:
            rows = lake.get_turn_context(agent_id, tid, window=window)
        except Exception:
            rows = []
        if rows:
            if any(int(r.get("turn_id", -1)) == tid for r in rows) or not transcript_path:
                return _turns_to_context(agent_id, rows, target_turn_id=tid, concepts_by_turn=cmap), "lake_chat_turns"

    # 2. On-disk transcript file fallback (`.jsonl` / `.json` / `.md`)
    tp = transcript_path
    if not tp and lake is not None and hasattr(lake, "get_agent_session") and agent_id:
        try:
            sess = lake.get_agent_session(agent_id)
            tp = getattr(sess, "transcript_path", None) if sess is not None else None
        except Exception:
            tp = None
    if tp and os.path.exists(os.path.expanduser(tp)):
        parsed = parse_transcript_turns(tp)
        if parsed:
            focus_idx = _pick_focus_index(parsed, tid, value_hint)
            lo = max(0, focus_idx - max(0, int(window)))
            hi = min(len(parsed), focus_idx + max(0, int(window)) + 1)
            sliced = parsed[lo:hi]
            return (
                _turns_to_context(
                    agent_id,
                    sliced,
                    focus_idx=focus_idx - lo,
                    concepts_by_turn=cmap,
                ),
                "transcript_file",
            )

    # 3. Real SQLite revisions recorded by this agent near `turn_id` (labeled as memory revisions, never fake chat)
    if lake is not None and hasattr(lake, "list_agent_turn_revisions") and agent_id:
        try:
            revs = lake.list_agent_turn_revisions(agent_id, around_turn=tid, window=max(window, 3))
        except Exception:
            revs = []
        if revs:
            focus_idx = _pick_focus_index(revs, tid, value_hint)
            return _turns_to_context(agent_id, revs, focus_idx=focus_idx, concepts_by_turn=cmap), "revisions_fallback"

    return [], "none"


def resolve_session_log(
    lake: Any,
    agent_id: str,
    focus_turn_id: int = 0,
    limit: int = 120,
    transcript_path: Optional[str] = None,
    value_hint: str = "",
) -> Tuple[List[ChatTurnContext], str]:
    """
    Resolve a scrollable session trajectory log for `agent_id`, anchored around
    `focus_turn_id` and annotated with any concepts extracted on each turn.
    """
    tid = int(focus_turn_id or 0)
    cmap = _concepts_by_turn_map(lake, agent_id)

    if lake is not None and hasattr(lake, "list_chat_turns") and agent_id:
        try:
            rows = lake.list_chat_turns(agent_id, after_turn=0, limit=max(limit, 500))
        except Exception:
            rows = []
        if rows:
            focus_idx = _pick_focus_index(rows, tid, value_hint) if (tid > 0 or value_hint) else len(rows) - 1
            if len(rows) > limit:
                half = max(1, limit // 2)
                lo = max(0, min(len(rows) - limit, focus_idx - half))
                rows = rows[lo : lo + limit]
                focus_idx = focus_idx - lo
            return _turns_to_context(agent_id, rows, focus_idx=focus_idx, concepts_by_turn=cmap), "lake_chat_turns"

    tp = transcript_path
    if not tp and lake is not None and hasattr(lake, "get_agent_session") and agent_id:
        try:
            sess = lake.get_agent_session(agent_id)
            tp = getattr(sess, "transcript_path", None) if sess is not None else None
        except Exception:
            tp = None
    if tp and os.path.exists(os.path.expanduser(tp)):
        parsed = parse_transcript_turns(tp, limit=max(limit, 2000))
        if parsed:
            focus_idx = _pick_focus_index(parsed, tid, value_hint) if (tid > 0 or value_hint) else len(parsed) - 1
            if len(parsed) > limit:
                half = max(1, limit // 2)
                lo = max(0, min(len(parsed) - limit, focus_idx - half))
                parsed = parsed[lo : lo + limit]
                focus_idx = focus_idx - lo
            return _turns_to_context(agent_id, parsed, focus_idx=focus_idx, concepts_by_turn=cmap), "transcript_file"

    if lake is not None and hasattr(lake, "list_agent_turn_revisions") and agent_id:
        try:
            revs = lake.list_agent_turn_revisions(agent_id, around_turn=tid, window=max(limit, 30))
        except Exception:
            revs = []
        if revs:
            focus_idx = _pick_focus_index(revs, tid, value_hint)
            return _turns_to_context(agent_id, revs, focus_idx=focus_idx, concepts_by_turn=cmap), "revisions_fallback"

    return [], "none"
