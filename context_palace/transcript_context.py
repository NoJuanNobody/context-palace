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


def _pick_fresher_turns(
    lake_rows: Sequence[Dict[str, Any]],
    file_turns: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Choose live on-disk transcript turns when they are newer/more complete than cached `chat_turns`."""
    if lake_rows and file_turns:
        last_db = lake_rows[-1]
        last_file = file_turns[-1]
        db_tid = int(last_db.get("turn_id") or 0)
        file_tid = int(last_file.get("turn_id") or 0)
        db_ts = float(last_db.get("timestamp") or 0.0)
        file_ts = float(last_file.get("timestamp") or 0.0)
        if len(file_turns) > len(lake_rows) or file_tid > db_tid or file_ts > (db_ts + 1.0):
            return list(file_turns), "transcript_file"
        return list(lake_rows), "lake_chat_turns"
    if lake_rows:
        return list(lake_rows), "lake_chat_turns"
    if file_turns:
        return list(file_turns), "transcript_file"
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
    Prefers the live on-disk transcript when it contains fresher turns than SQLite.
    """
    tid = int(focus_turn_id or 0)
    cmap = _concepts_by_turn_map(lake, agent_id)

    lake_rows: List[Dict[str, Any]] = []
    if lake is not None and hasattr(lake, "list_chat_turns") and agent_id:
        try:
            lake_rows = list(lake.list_chat_turns(agent_id, after_turn=0, limit=max(limit, 500)))
        except Exception:
            lake_rows = []

    tp = transcript_path
    if not tp and lake is not None and hasattr(lake, "get_agent_session") and agent_id:
        try:
            sess = lake.get_agent_session(agent_id)
            tp = getattr(sess, "transcript_path", None) if sess is not None else None
        except Exception:
            tp = None

    file_turns: List[Dict[str, Any]] = []
    if tp and os.path.exists(os.path.expanduser(tp)):
        file_turns = parse_transcript_turns(tp, limit=max(limit, 2000))

    chosen_rows, source_label = _pick_fresher_turns(lake_rows, file_turns)
    if chosen_rows:
        focus_idx = _pick_focus_index(chosen_rows, tid, value_hint) if (tid > 0 or value_hint) else len(chosen_rows) - 1
        if len(chosen_rows) > limit:
            half = max(1, limit // 2)
            lo = max(0, min(len(chosen_rows) - limit, focus_idx - half))
            chosen_rows = chosen_rows[lo : lo + limit]
            focus_idx = focus_idx - lo
        return _turns_to_context(agent_id, chosen_rows, focus_idx=focus_idx, concepts_by_turn=cmap), source_label

    if lake is not None and hasattr(lake, "list_agent_turn_revisions") and agent_id:
        try:
            revs = lake.list_agent_turn_revisions(agent_id, around_turn=tid, window=max(limit, 30))
        except Exception:
            revs = []
        if revs:
            focus_idx = _pick_focus_index(revs, tid, value_hint)
            return _turns_to_context(agent_id, revs, focus_idx=focus_idx, concepts_by_turn=cmap), "revisions_fallback"

    return [], "none"


_PATH_ARG_KEYS = (
    "path",
    "Path",
    "TargetFile",
    "AbsolutePath",
    "DirectoryPath",
    "SearchPath",
    "ScriptPath",
    "file_path",
    "filename",
    "notebook_path",
)
_INSTRUCTION_FILENAMES = ("AGENTS.md", "GEMINI.md", "CLAUDE.md", ".cursorrules", "SOUL.md")


def _extract_path_candidates_from_dict(data: Any) -> List[str]:
    paths: List[str] = []
    if not isinstance(data, dict):
        return paths
    for k in _PATH_ARG_KEYS:
        val = data.get(k)
        if isinstance(val, str):
            cleaned = val.strip().strip('"').strip("'")
            if cleaned and ("/" in cleaned or "." in cleaned) and len(cleaned) <= 260:
                paths.append(cleaned)
    return paths


def _lookup_full_transcript_steps(transcript_path: Path, step_indices: Sequence[int]) -> Dict[int, str]:
    """Fetch full untruncated `content` from sibling `transcript_full.jsonl` when Antigravity truncates checkpoints."""
    want = {int(s) for s in step_indices if int(s) >= 0}
    if not want:
        return {}
    full_path = transcript_path.with_name("transcript_full.jsonl")
    if not full_path.is_file():
        return {}
    out: Dict[int, str] = {}
    try:
        with full_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                si = obj.get("step_index")
                if isinstance(si, int) and si in want and isinstance(obj.get("content"), str):
                    out[si] = obj["content"]
                    if len(out) == len(want):
                        break
    except OSError:
        pass
    return out


def _inspect_transcript_artifacts(transcript_path: Optional[str]) -> Dict[str, Any]:
    """
    Scan an Antigravity or Claude Code JSONL transcript for non-chat context loaded inside the window:
    compaction checkpoints, instruction/hook attachments, tool calls, touched files, and latest token usage.
    """
    empty: Dict[str, Any] = {
        "transcript_exists": False,
        "transcript_path": str(transcript_path or ""),
        "size_bytes": 0,
        "step_count": 0,
        "latest_usage": {},
        "compaction_summaries": [],
        "attachments": [],
        "tools_used": {},
        "files_touched": [],
    }
    if not transcript_path:
        return empty
    tp = Path(transcript_path).expanduser()
    if not tp.is_file():
        return empty

    empty["transcript_exists"] = True
    try:
        empty["size_bytes"] = tp.stat().st_size
        raw_lines = tp.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return empty

    tools_used: Dict[str, int] = {}
    files_seen: Dict[str, int] = {}
    attachments: List[Dict[str, Any]] = []
    att_seen: set[str] = set()
    checkpoints: List[Dict[str, Any]] = []
    truncated_step_indices: List[int] = []
    latest_usage: Dict[str, Any] = {}
    step_count = 0

    def _record_file(path_str: str) -> None:
        cleaned = path_str.strip().strip('"').strip("'")
        if not cleaned or len(cleaned) > 260:
            return
        files_seen[cleaned] = files_seen.get(cleaned, 0) + 1

    for idx, raw_line in enumerate(raw_lines, 1):
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        step_count += 1
        rtype = str(obj.get("type") or "").strip()
        subtype = str(obj.get("subtype") or "").strip()
        ts = parse_timestamp_value(obj.get("created_at") or obj.get("timestamp") or obj.get("ts"))

        # Antigravity usage + tool calls
        if rtype in ("PLANNER_RESPONSE", "CHECKPOINT"):
            u: Dict[str, Any] = {}
            for uk in ("input_tokens", "cache_read_tokens", "output_tokens"):
                if isinstance(obj.get(uk), int):
                    u[uk] = obj[uk]
            if u:
                latest_usage = u

        if rtype == "PLANNER_RESPONSE" and isinstance(obj.get("tool_calls"), list):
            for tc in obj["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name") or "").strip()
                if tname:
                    tools_used[tname] = tools_used.get(tname, 0) + 1
                args_obj = tc.get("args")
                if isinstance(args_obj, str):
                    try:
                        args_obj = json.loads(args_obj)
                    except Exception:
                        args_obj = None
                for fp in _extract_path_candidates_from_dict(args_obj):
                    _record_file(fp)

        # Antigravity CHECKPOINT or post-compaction <CONTEXT_SUMMARY> in USER_INPUT
        if rtype == "CHECKPOINT":
            si = obj.get("step_index")
            step_i = int(si) if isinstance(si, int) else idx
            tfields = obj.get("truncated_fields") or []
            if "content" in tfields:
                truncated_step_indices.append(step_i)
            checkpoints.append(
                {
                    "kind": "antigravity_checkpoint",
                    "step_index": step_i,
                    "timestamp": ts,
                    "summary": scrub_text(str(obj.get("content") or "")),
                }
            )
        elif rtype == "USER_INPUT":
            raw_c = str(obj.get("content") or "")
            if "<CONTEXT_SUMMARY>" in raw_c:
                m = re.search(r"<CONTEXT_SUMMARY>(.*?)</CONTEXT_SUMMARY>", raw_c, flags=re.DOTALL | re.IGNORECASE)
                if m and m.group(1).strip():
                    si = obj.get("step_index")
                    checkpoints.append(
                        {
                            "kind": "context_summary",
                            "step_index": int(si) if isinstance(si, int) else idx,
                            "timestamp": ts,
                            "summary": scrub_text(m.group(1).strip()),
                        }
                    )

        # Claude Code system compaction / away summaries
        if rtype == "system" and (subtype in ("away_summary", "compact_boundary", "microcompact_boundary") or obj.get("isCompactSummary")):
            body = str(obj.get("content") or "").strip()
            if body:
                checkpoints.append(
                    {
                        "kind": f"claude_{subtype or 'compact'}",
                        "step_index": idx,
                        "timestamp": ts,
                        "summary": scrub_text(body),
                    }
                )

        # Claude Code assistant usage + tool_use
        if rtype == "assistant" and isinstance(obj.get("message"), dict):
            msg = obj["message"]
            usage = msg.get("usage")
            if isinstance(usage, dict):
                latest_usage = {
                    k: usage[k]
                    for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
                    if isinstance(usage.get(k), int)
                } or latest_usage
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        tname = str(blk.get("name") or "").strip()
                        if tname:
                            tools_used[tname] = tools_used.get(tname, 0) + 1
                        for fp in _extract_path_candidates_from_dict(blk.get("input")):
                            _record_file(fp)

        # Claude Code loaded instructions / hooks / session_context / edited files
        if rtype == "attachment" and isinstance(obj.get("attachment"), dict):
            att = obj["attachment"]
            at = str(att.get("type") or "").strip()
            if at == "instructions" and isinstance(att.get("files"), list):
                for fi in att["files"]:
                    if not isinstance(fi, dict):
                        continue
                    fp = str(fi.get("path") or "").strip()
                    key = f"instructions:{fp}"
                    if fp and key not in att_seen:
                        att_seen.add(key)
                        content_str = str(fi.get("content") or "")
                        attachments.append(
                            {
                                "kind": "instructions",
                                "label": f"{fi.get('type', 'User')}: {fp}",
                                "path": fp,
                                "chars": len(content_str),
                                "preview": scrub_text(content_str[:280]),
                            }
                        )
            elif at == "hook_additional_context":
                items = att.get("content") if isinstance(att.get("content"), list) else [att.get("content")]
                text_joined = "\n".join(str(x) for x in items if x).strip()
                sig = f"hook_ctx:{text_joined[:80]}"
                if text_joined and sig not in att_seen:
                    att_seen.add(sig)
                    attachments.append(
                        {
                            "kind": "hook_additional_context",
                            "label": "Hook Additional Context",
                            "chars": len(text_joined),
                            "preview": scrub_text(text_joined[:320]),
                        }
                    )
            elif at == "hook_success":
                hname = str(att.get("hookName") or att.get("hookEvent") or "hook")
                stdout = str(att.get("stdout") or "").strip()
                preview = stdout
                if stdout.startswith("{"):
                    try:
                        parsed_s = json.loads(stdout)
                        add_ctx = (parsed_s.get("hookSpecificOutput") or {}).get("additionalContext")
                        if isinstance(add_ctx, str) and add_ctx.strip():
                            preview = add_ctx.strip()
                    except Exception:
                        pass
                sig = f"hook:{hname}:{preview[:80]}"
                if preview and sig not in att_seen:
                    att_seen.add(sig)
                    attachments.append(
                        {
                            "kind": "hook_injection",
                            "label": f"Hook ({hname})",
                            "chars": len(preview),
                            "preview": scrub_text(preview[:320]),
                        }
                    )
            elif at == "session_context" and isinstance(att.get("context"), dict):
                ctx_keys = sorted(str(k) for k in att["context"].keys())
                sig = f"session_context:{','.join(ctx_keys)}"
                if ctx_keys and sig not in att_seen:
                    att_seen.add(sig)
                    attachments.append(
                        {
                            "kind": "session_context",
                            "label": "Session Context Keys",
                            "chars": sum(len(str(v)) for v in att["context"].values()),
                            "preview": ", ".join(ctx_keys),
                        }
                    )
            elif at == "edited_text_file":
                fp = str(att.get("filename") or "").strip()
                if fp:
                    _record_file(fp)

    if truncated_step_indices and checkpoints:
        full_map = _lookup_full_transcript_steps(tp, truncated_step_indices)
        for cp in checkpoints:
            si = int(cp.get("step_index") or -1)
            if si in full_map:
                cp["summary"] = scrub_text(full_map[si])

    top_files = [
        {"path": p, "references": cnt}
        for p, cnt in sorted(files_seen.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    ]
    return {
        "transcript_exists": True,
        "transcript_path": str(tp),
        "size_bytes": empty["size_bytes"],
        "step_count": step_count,
        "latest_usage": latest_usage,
        "compaction_summaries": checkpoints[-3:],
        "attachments": attachments[-12:],
        "tools_used": dict(sorted(tools_used.items(), key=lambda kv: (-kv[1], kv[0]))),
        "files_touched": top_files,
    }


def _discover_workspace_instruction_files(cwd: Optional[str]) -> List[Dict[str, Any]]:
    """Inspect instruction/rule files (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, ...) loaded for `cwd` and `$HOME`."""
    candidates: List[Tuple[str, Path]] = []
    home = Path.home()
    if cwd:
        cur = Path(cwd).expanduser()
        for depth in range(4):
            for fname in _INSTRUCTION_FILENAMES:
                candidates.append(("workspace" if depth == 0 else "parent", cur / fname))
            candidates.append(("workspace", cur / ".claude" / "CLAUDE.md"))
            if cur == home or cur.parent == cur:
                break
            cur = cur.parent
    candidates.extend(
        [
            ("home", home / "AGENTS.md"),
            ("home", home / "GEMINI.md"),
            ("home", home / ".claude" / "CLAUDE.md"),
            ("home", home / ".gemini" / "GEMINI.md"),
        ]
    )
    found: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    for scope, path in candidates:
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        if resolved in seen_paths or not path.is_file():
            continue
        seen_paths.add(resolved)
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        found.append(
            {
                "scope": scope,
                "name": path.name,
                "path": str(path),
                "size_bytes": len(raw.encode("utf-8")),
                "est_tokens": max(1, len(raw) // 4),
                "preview": scrub_text(raw[:240].strip()),
            }
        )
    return found


def inspect_session_context(
    lake: Any,
    agent_id: str,
    *,
    turn_limit: int = 40,
    focus_turn_id: int = 0,
    value_hint: str = "",
) -> Dict[str, Any]:
    """
    Build a complete, secret-scrubbed inspection report of what is currently loaded inside
    `agent_id`'s context window: telemetry, Context Palace injected concepts & sidecar capsule,
    active compaction checkpoint summaries, rule/hook files, touched files/tools, and live turns.
    """
    from context_palace.retrieval import (
        compute_capsule_digest,
        default_capsule_sidecar_path,
        extract_sidecar_capsule_block,
    )
    from context_palace.window_identity import describe_window

    sess = lake.get_agent_session(agent_id) if (lake is not None and hasattr(lake, "get_agent_session")) else None
    meta = dict(getattr(sess, "metadata", None) or {}) if sess is not None else {}
    tp = getattr(sess, "transcript_path", None) if sess is not None else None
    cwd = str(meta.get("cwd") or "")

    # Resolve Palace concepts injected into this window + pinned lake pool
    nodes = list(lake.list_concepts(include_tombstoned=False)) if (lake is not None and hasattr(lake, "list_concepts")) else []
    node_by_name = {n.canonical_name: n for n in nodes}
    fidelity_map = meta.get("injected_fidelity") if isinstance(meta.get("injected_fidelity"), dict) else {}
    injected_names = list(meta.get("injected_concepts") or [])
    injected_items: List[Dict[str, Any]] = []
    for cname in injected_names:
        n = node_by_name.get(cname)
        injected_items.append(
            {
                "name": cname,
                "fidelity": str(fidelity_map.get(cname, "full")),
                "category": getattr(n, "category", "unknown") if n else "unknown",
                "summary": scrub_text((getattr(n, "summary", "") or getattr(n, "active_value", "") or "")[:160]) if n else "",
            }
        )

    pinned_nodes = [n for n in nodes if getattr(n, "pinned", False)]
    sidecar_path = str(meta.get("capsule_sidecar_path") or default_capsule_sidecar_path(agent_id))
    sidecar_block = extract_sidecar_capsule_block(sidecar_path)
    sidecar_facts_count = 0
    if sidecar_block:
        sidecar_facts_count = sum(1 for ln in sidecar_block.splitlines() if ln.lstrip().startswith("- ["))

    transcript_info = _inspect_transcript_artifacts(tp)
    instructions = _discover_workspace_instruction_files(cwd)
    turns, turns_source = resolve_session_log(
        lake,
        agent_id=agent_id,
        focus_turn_id=focus_turn_id,
        limit=turn_limit,
        transcript_path=tp,
        value_hint=value_hint,
    )

    if sess is not None:
        win_desc = describe_window(sess)
        sess_info: Dict[str, Any] = {
            "agent_id": sess.agent_id,
            "registered": True,
            "harness_type": sess.harness_type,
            "model_id": sess.model_id,
            "used_tokens": sess.used_tokens,
            "max_context_tokens": sess.max_context_tokens,
            "remaining_headroom": sess.remaining_headroom,
            "utilization_pct": round(sess.utilization_pct, 2),
            "needs_compaction": bool(sess.needs_compaction),
            "last_processed_turn": int(sess.last_processed_turn or 0),
            "transcript_path": tp or "",
            "window": win_desc,
        }
    else:
        sess_info = {
            "agent_id": agent_id,
            "registered": False,
            "harness_type": "unknown",
            "model_id": "unknown",
            "used_tokens": 0,
            "max_context_tokens": 0,
            "remaining_headroom": 0,
            "utilization_pct": 0.0,
            "needs_compaction": False,
            "last_processed_turn": 0,
            "transcript_path": tp or "",
            "window": {"display_label": agent_id, "cwd": cwd, "full_location": ""},
        }

    return {
        "status": "ok",
        "session": sess_info,
        "palace_context": {
            "injected_concepts": injected_items,
            "pinned_lake_count": len(pinned_nodes),
            "pinned_concept_names": [n.canonical_name for n in pinned_nodes[:30]],
            "pending_capsule_inject": meta.get("pending_capsule_inject"),
            "last_injected_digest": meta.get("last_injected_digest"),
            "last_injected_at": meta.get("last_injected_at"),
            "compaction_history": meta.get("compaction_history") or [],
            "sidecar_path": sidecar_path,
            "sidecar_exists": bool(sidecar_block),
            "sidecar_digest": compute_capsule_digest(sidecar_block) if sidecar_block else None,
            "sidecar_facts_count": sidecar_facts_count,
            "sidecar_markdown": scrub_text(sidecar_block) if sidecar_block else "",
        },
        "instruction_files": instructions,
        "transcript_context": transcript_info,
        "turns_source": turns_source,
        "turn_count": len(turns),
        "turns": [t.to_dict() for t in turns],
    }


def format_session_context_markdown(report: Dict[str, Any], *, max_turns: int = 10) -> str:
    """Render an `inspect_session_context` report into concise, scannable Markdown."""
    s = report.get("session", {})
    w = s.get("window", {})
    pc = report.get("palace_context", {})
    tc = report.get("transcript_context", {})
    inst = report.get("instruction_files", [])
    turns = report.get("turns", [])

    lines: List[str] = [
        f"## Session Context Inspector: `{s.get('agent_id', '')}`",
        f"- **Window:** {w.get('display_label') or s.get('agent_id', '')} ({s.get('harness_type')} · `{s.get('model_id')}`)",
    ]
    if s.get("max_context_tokens"):
        lines.append(
            f"- **Utilization:** `{s.get('used_tokens', 0):,} / {s.get('max_context_tokens', 0):,}` tokens "
            f"(`{s.get('utilization_pct', 0.0):.2f}%` · `{s.get('remaining_headroom', 0):,}` headroom)"
        )
    if tc.get("latest_usage"):
        u = tc["latest_usage"]
        usage_parts = [f"{k}={v:,}" for k, v in u.items()]
        lines.append(f"- **Latest API Usage:** {', '.join(usage_parts)}")
    if s.get("transcript_path"):
        lines.append(
            f"- **Transcript:** `{s['transcript_path']}` "
            f"({tc.get('step_count', 0)} steps, source=`{report.get('turns_source', 'none')}`)"
        )

    lines.append("")
    lines.append("### 1. Context Palace Injected & Pinned Layer")
    inj = pc.get("injected_concepts") or []
    lines.append(
        f"- **Manually Injected Window Blocks ({len(inj)}):** "
        + (", ".join(f"`{i['name']}` ({i['fidelity']})" for i in inj) if inj else "(none — using proactive lake pins)")
    )
    lines.append(
        f"- **Sidecar Capsule:** `{pc.get('sidecar_path', '')}` "
        + (
            f"({pc.get('sidecar_facts_count', 0)} facts, digest=`{pc.get('sidecar_digest')}`)"
            if pc.get("sidecar_exists")
            else "(not written yet)"
        )
    )
    if pc.get("pending_capsule_inject"):
        lines.append(f"- **Pending Hook Push:** `{pc['pending_capsule_inject'].get('reason', 'queued')}`")
    lines.append(f"- **Lake Pinned Pool:** {pc.get('pinned_lake_count', 0)} pinned concept(s)")
    if pc.get("sidecar_markdown"):
        lines.append("")
        lines.append(pc["sidecar_markdown"])

    compactions = tc.get("compaction_summaries") or []
    if compactions:
        lines.append("")
        lines.append(f"### 2. Active Compaction Checkpoint / Summary ({len(compactions)} recorded)")
        latest_cp = compactions[-1]
        lines.append(f"- **Latest:** `{latest_cp.get('kind')}` at step {latest_cp.get('step_index')}")
        lines.append("")
        lines.append(latest_cp.get("summary", "")[:2400])

    if inst or tc.get("attachments"):
        lines.append("")
        lines.append("### 3. Loaded Rule Files & Hook Attachments")
        for f in inst:
            lines.append(f"- **[{f['scope']}]** `{f['path']}` (~{f['est_tokens']:,} tok, {f['size_bytes']:,} B)")
        for att in tc.get("attachments", []):
            lines.append(f"- **[{att['kind']}]** {att['label']}: {att['preview'][:160].replace(chr(10), ' ')}")

    tools = tc.get("tools_used") or {}
    files = tc.get("files_touched") or []
    if tools or files:
        lines.append("")
        lines.append("### 4. Active Files & Tools in Window")
        if tools:
            top_t = ", ".join(f"`{k}`×{v}" for k, v in list(tools.items())[:10])
            lines.append(f"- **Tool Calls:** {top_t}")
        for fi in files[:15]:
            lines.append(f"- `{fi['path']}` ({fi['references']}×)")

    if turns and max_turns > 0:
        tail = turns[-max_turns:]
        lines.append("")
        lines.append(f"### 5. Recent Live Turns (showing last {len(tail)} of {len(turns)})")
        for t in tail:
            snippet = str(t.get("content") or "").replace("\n", " ")[:240]
            lines.append(f"- **T{t.get('turn_id')} [{str(t.get('role', '')).upper()}]:** {snippet}")

    return "\n".join(lines)
