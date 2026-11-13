"""
Unified machine, process, TTY, workspace, and model window identification for Context Palace.

Ensures every live agent context window (Antigravity root & swarm workers, Claude Code, Codex,
Gemini CLI, Ollama local models, and synced multi-machine peer windows) has clean, human-scannable
attribution across TUI panes, `[b] Blocks`, MCP responses, and CLI outputs.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import socket
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from context_palace.secrets import scrub_metadata, scrub_text

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_TRAILING_PROSE_RE = re.compile(
    r"(?:\.\s+no\s+need\s+to\s+comment\b.*$|\.\s+if\s+reporting\s+what\s+model\b.*$)",
    flags=re.IGNORECASE,
)


def clean_model_selection_text(raw: str) -> str:
    """
    Extract a clean model identifier/name from Antigravity USER_SETTINGS_CHANGE strings
    or raw transcript model values without trailing prose, quotes, or JSON punctuation.
    """
    text = str(raw or "").strip()
    if not text:
        return ""
    if "model selection" in text.lower():
        m = re.search(
            r"Model\s+Selection.*?\bto\s+([^\n\r\"',]+?)(?=\.\s|\.$|[\"'}]|$)",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            text = m.group(1).strip()
    text = _TRAILING_PROSE_RE.sub("", text).strip()
    text = text.strip(" \t\r\n\"',.;")
    return text


def clean_model_display(
    model_id: str,
    metadata: Optional[Dict[str, Any]] = None,
    max_len: int = 0,
) -> str:
    """
    Return a clean human-scannable model label from a session's `model_id` and `metadata`,
    scrubbing any corrupted legacy transcript strings stored in older DB rows.
    """
    meta = metadata if isinstance(metadata, dict) else {}
    raw_canon = str(meta.get("canonical_model_name") or "").strip()
    raw_mid = str(model_id or "").strip()

    cleaned_canon = clean_model_selection_text(raw_canon)
    cleaned_mid = clean_model_selection_text(raw_mid)

    label = cleaned_canon or cleaned_mid or raw_mid or "unknown-model"
    # Strip verbose reasoning effort annotations in tight display contexts if a clean base exists
    if cleaned_canon and len(label) > 22:
        label = re.sub(r"\s*\((?:Low|Medium|High|XHigh|Reasoning|Thinking)\)\s*$", "", label, flags=re.IGNORECASE).strip()

    if max_len > 0 and len(label) > max_len:
        return label[: max(1, max_len - 1)] + "…"
    return label


def normalize_host_key(host: str) -> str:
    """Normalize a host/machine name for case-insensitive multi-machine comparisons."""
    s = str(host or "").strip().lower()
    for sfx in (".localdomain", ".local", ".lan", ".home"):
        if s.endswith(sfx):
            s = s[: -len(sfx)]
    return s


def shorten_host_name(host: str) -> str:
    """Shorten a machine hostname into a concise badge such as `MBP`, `Studio`, or `mini`."""
    clean = str(host or "").strip()
    for sfx in (".localdomain", ".local", ".lan", ".home"):
        if clean.lower().endswith(sfx):
            clean = clean[: -len(sfx)]
    if not clean:
        return "local"
    for pat, label in (
        (r"^(?:[A-Za-z0-9_]+[-_ ])?MacBook[-_ ]?Pro$", "MBP"),
        (r"^(?:[A-Za-z0-9_]+[-_ ])?MBP$", "MBP"),
        (r"^(?:[A-Za-z0-9_]+[-_ ])?MacBook[-_ ]?Air$", "MBA"),
        (r"^(?:[A-Za-z0-9_]+[-_ ])?Mac[-_ ]?Studio$", "Studio"),
        (r"^(?:[A-Za-z0-9_]+[-_ ])?Mac[-_ ]?mini$", "Mini"),
    ):
        if re.match(pat, clean, flags=re.IGNORECASE):
            return label
    if len(clean) <= 16:
        return clean
    return clean[:15] + "…"


_CACHED_DEFAULT_MACHINE: Optional[Dict[str, str]] = None


def get_machine_identity() -> Dict[str, str]:
    """
    Identify the current host machine (`host`, `host_short`, `os`).
    Respects `CONTEXT_PALACE_HOST` when explicitly set for multi-machine deployments or tests.
    """
    global _CACHED_DEFAULT_MACHINE
    env_host = os.environ.get("CONTEXT_PALACE_HOST", "").strip()
    if not env_host and _CACHED_DEFAULT_MACHINE is not None:
        return dict(_CACHED_DEFAULT_MACHINE)

    host = env_host
    if not host and platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["scutil", "--get", "LocalHostName"],
                stderr=subprocess.DEVNULL,
                timeout=0.5,
                text=True,
            ).strip()
            if out:
                host = out
        except Exception:
            pass
    if not host:
        host = socket.gethostname() or platform.node() or "localhost"
    for sfx in (".localdomain", ".local", ".lan", ".home"):
        if host.lower().endswith(sfx):
            host = host[: -len(sfx)]
    info = {
        "host": host,
        "host_short": shorten_host_name(host),
        "host_key": normalize_host_key(host),
        "os": platform.system().lower(),
    }
    if not env_host:
        _CACHED_DEFAULT_MACHINE = dict(info)
    return info


def _is_generic_home_or_root(path_str: str) -> bool:
    if not path_str:
        return True
    norm = os.path.normpath(path_str)
    home = os.path.normpath(os.path.expanduser("~"))
    return norm in ("/", home, "/Users", "/home", "/root")


def derive_project_name(
    cwd: str = "",
    workspace_uris: Optional[Sequence[str]] = None,
    git_repo: str = "",
) -> str:
    """
    Derive a meaningful repository/workspace name from `cwd`, workspace URIs, or git metadata.
    Avoids turning `$HOME` itself (e.g. `/Users/alice`) into a misleading project label.
    """
    for candidate in (cwd, *[u.removeprefix("file://") for u in (workspace_uris or [])]):
        c = str(candidate or "").strip()
        if not c or _is_generic_home_or_root(c):
            continue
        base = os.path.basename(os.path.normpath(c))
        if base:
            return scrub_text(base)
    if git_repo:
        base = os.path.basename(git_repo.rstrip("/"))
        if base.endswith(".git"):
            base = base[:-4]
        if base:
            return scrub_text(base)
    return ""


def _short_cwd(cwd: str) -> str:
    if not cwd:
        return ""
    home = os.path.expanduser("~")
    if cwd == home:
        return "~"
    if cwd.startswith(home + "/"):
        return "~/" + cwd[len(home) + 1 :]
    return cwd


def encode_claude_project_dir(cwd: str) -> str:
    """Encode a working directory path into Claude Code's `~/.claude/projects/<slug>` format."""
    if not cwd:
        return ""
    return re.sub(r"[^A-Za-z0-9\-]", "-", cwd)


def _row_to_summary(sel: Sequence[str], row: Sequence[Any]) -> Tuple[str, Dict[str, Any]]:
    rec = dict(zip(sel, row))
    cid = str(rec.get("conversation_id") or "").strip()
    uris: List[str] = []
    raw_uris = rec.get("workspace_uris")
    if isinstance(raw_uris, str) and raw_uris.strip():
        try:
            parsed = json.loads(raw_uris)
            if isinstance(parsed, list):
                uris = [str(u) for u in parsed if isinstance(u, str)]
        except Exception:
            pass
    return cid, {
        "title": scrub_text(str(rec.get("title") or "").strip()),
        "workspace_uris": uris,
        "step_count": int(rec.get("step_count") or 0),
        "agent_name": scrub_text(str(rec.get("agent_name") or "").strip()),
        "parent_conversation_id": str(rec.get("parent_conversation_id") or "").strip(),
        "not_fully_idle": bool(rec.get("not_fully_idle") or 0),
        "killed": bool(rec.get("killed") or 0),
        "last_modified_time": str(rec.get("last_modified_time") or ""),
        "group_id": str(rec.get("group_id") or "").strip(),
    }


def lookup_antigravity_summary(
    conversation_id: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch a single Antigravity conversation summary by ID (read-only) with minimal overhead."""
    cid = str(conversation_id or "").strip()
    if not cid:
        return {}
    target = Path(db_path or os.path.expanduser("~/.gemini/antigravity-cli/conversation_summaries.db"))
    if not target.exists():
        return {}
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=0.3)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(conversation_summaries)")}
        wanted = [
            "conversation_id",
            "title",
            "workspace_uris",
            "step_count",
            "agent_name",
            "parent_conversation_id",
            "not_fully_idle",
            "killed",
            "last_modified_time",
            "group_id",
        ]
        sel = [c for c in wanted if c in cols]
        if "conversation_id" not in sel:
            return {}
        row = conn.execute(
            f"SELECT {', '.join(sel)} FROM conversation_summaries WHERE conversation_id = ? LIMIT 1",
            (cid,),
        ).fetchone()
        if not row:
            return {}
        _, meta = _row_to_summary(sel, row)
        return meta
    except Exception:
        return {}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def read_antigravity_summaries(db_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """
    Safely read Antigravity's `conversation_summaries.db` (read-only) to retrieve human titles,
    workspace URIs, parent swarm links, worker `agent_name`s, and active status.
    """
    target = Path(db_path or os.path.expanduser("~/.gemini/antigravity-cli/conversation_summaries.db"))
    if not target.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=0.5)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(conversation_summaries)")}
        wanted = [
            "conversation_id",
            "title",
            "workspace_uris",
            "step_count",
            "agent_name",
            "parent_conversation_id",
            "not_fully_idle",
            "killed",
            "last_modified_time",
            "group_id",
        ]
        sel = [c for c in wanted if c in cols]
        if "conversation_id" not in sel:
            return {}
        for row in conn.execute(f"SELECT {', '.join(sel)} FROM conversation_summaries"):
            cid, meta = _row_to_summary(sel, row)
            if cid:
                out[cid] = meta
    except Exception:
        return out
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return out


def _detect_harness_from_cmd(cmd: str) -> Optional[str]:
    low = (cmd or "").strip().lower()
    if not low or "no-session-persistence" in low:
        return None
    parts = low.split()
    exe = os.path.basename(parts[0])
    # Exclude daemon/headless helper subcommands (e.g. `agy remote-control serve` on tty ??)
    if exe in ("agy", "antigravity") or "/bin/agy" in parts[0]:
        if "remote-control" in parts[1:3] and "serve" in parts[1:4]:
            return None
        return "antigravity"
    if exe == "claude" or re.search(r"(?:^|/)(?:claude|claude-code)(?:\s|$)", low):
        if "mcp" in parts[1:3] and "serve" in parts[1:4]:
            return None
        return "claude_code"
    if exe == "codex" or "/codex" in parts[0]:
        return "codex"
    if exe == "gemini" or "/gemini" in parts[0]:
        if "mcp" in parts[1:3]:
            return None
        return "gemini"
    return None


def _read_tmux_panes() -> Dict[str, Dict[str, str]]:
    """Query `tmux list-panes` once when TMUX panes are detected; returns `{pane_id: info}`."""
    try:
        out = subprocess.check_output(
            [
                "tmux",
                "list-panes",
                "-a",
                "-F",
                "#{pane_id}\t#{session_name}:#{window_index}.#{pane_index}\t#{window_name}\t#{pane_current_path}",
            ],
            stderr=subprocess.DEVNULL,
            timeout=0.8,
            text=True,
        )
    except Exception:
        return {}
    panes: Dict[str, Dict[str, str]] = {}
    for ln in out.splitlines():
        cols = ln.split("\t")
        if len(cols) >= 4 and cols[0].startswith("%"):
            panes[cols[0]] = {
                "tmux_slot": cols[1].strip(),
                "tmux_window": cols[2].strip(),
                "tmux_path": cols[3].strip(),
            }
    return panes


def _parse_ps_eww(pids: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """Inspect process environment variables (`ITERM_SESSION_ID`, `TERM_PROGRAM`, `TMUX_PANE`, `PWD`)."""
    if not pids:
        return {}
    try:
        out = subprocess.check_output(
            ["ps", "eww", "-p", ",".join(pids)],
            stderr=subprocess.DEVNULL,
            timeout=1.2,
            text=True,
        )
    except Exception:
        return {}

    env_by_pid: Dict[str, Dict[str, str]] = {}
    keys = (
        "TERM_PROGRAM",
        "ITERM_SESSION_ID",
        "TERM_SESSION_ID",
        "TMUX_PANE",
        "WEZTERM_PANE",
        "KITTY_WINDOW_ID",
        "PWD",
    )
    pattern = re.compile(r"(?:^|\s)(" + "|".join(keys) + r")=([^\s]+)")
    for ln in out.splitlines():
        m_pid = re.match(r"^\s*(\d+)\s+", ln)
        if not m_pid:
            continue
        pid = m_pid.group(1)
        found = dict(pattern.findall(ln))
        if found:
            env_by_pid[pid] = found
    return env_by_pid


def _format_terminal_slot(env: Dict[str, str], tmux_panes: Dict[str, Dict[str, str]]) -> Tuple[str, str]:
    """Return `(term_app, term_slot)` such as `('iTerm2', 'w0t0p0')` or `('tmux', 'main:0.1')`."""
    tmux_pane = env.get("TMUX_PANE", "")
    if tmux_pane and tmux_pane in tmux_panes:
        return "tmux", tmux_panes[tmux_pane].get("tmux_slot") or tmux_pane
    iterm_id = env.get("ITERM_SESSION_ID", "")
    if iterm_id:
        slot = iterm_id.split(":", 1)[0]
        return "iTerm2", slot
    tp = env.get("TERM_PROGRAM", "")
    if "iterm" in tp.lower():
        return "iTerm2", ""
    if "apple_terminal" in tp.lower():
        return "Terminal", ""
    if "vscode" in tp.lower():
        return "VSCode", ""
    if env.get("WEZTERM_PANE"):
        return "WezTerm", f"p{env['WEZTERM_PANE']}"
    if env.get("KITTY_WINDOW_ID"):
        return "Kitty", f"w{env['KITTY_WINDOW_ID']}"
    if tmux_pane:
        return "tmux", tmux_pane
    return tp or "", ""


def _parse_lsof_by_pid(pids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Run `lsof -F pfn -p ...` to obtain exact per-PID `cwd` and open brain/conversation/JSONL paths."""
    res: Dict[str, Dict[str, Any]] = {
        pid: {"cwd": "", "agy_convs": set(), "paths": []}
        for pid in pids
    }
    if not pids:
        return res
    try:
        out = subprocess.check_output(
            ["lsof", "-F", "pfn", "-p", ",".join(pids)],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        )
    except Exception:
        return res

    cur_pid = ""
    cur_fd = ""
    for ln in out.splitlines():
        if not ln:
            continue
        tag, val = ln[0], ln[1:]
        if tag == "p":
            cur_pid = val.strip()
            cur_fd = ""
            res.setdefault(cur_pid, {"cwd": "", "agy_convs": set(), "paths": []})
        elif tag == "f":
            cur_fd = val.strip()
        elif tag == "n" and cur_pid and val.startswith("/"):
            entry = res[cur_pid]
            if cur_fd == "cwd" and not entry["cwd"]:
                entry["cwd"] = val
            m_brain = re.search(r"/brain/([0-9a-fA-F\-]{8,36})(?:/|$)", val)
            if m_brain:
                entry["agy_convs"].add(m_brain.group(1))
            m_db = re.search(r"/conversations/([0-9a-fA-F\-]{8,36})\.db", val)
            if m_db:
                entry["agy_convs"].add(m_db.group(1))
            if ".claude/projects/" in val or ".codex/sessions/" in val or "/brain/" in val:
                entry["paths"].append(val)
    return res


def _read_claude_pid_sessions() -> Dict[str, Dict[str, Any]]:
    """Read `~/.claude/sessions/*.json` (PID -> {sessionId, cwd, startedAt}) when available."""
    out: Dict[str, Dict[str, Any]] = {}
    sess_dir = Path(os.path.expanduser("~/.claude/sessions"))
    if not sess_dir.is_dir():
        return out
    for p in sess_dir.glob("*.json"):
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(obj, dict) and obj.get("pid"):
                out[str(obj["pid"])] = obj
        except Exception:
            continue
    return out


def _transcript_mtime_for_conv(conv_id: str) -> float:
    base = Path(os.path.expanduser("~/.gemini/antigravity-cli"))
    for p in (
        base / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl",
        base / "conversations" / f"{conv_id}.db-wal",
        base / "conversations" / f"{conv_id}.db",
    ):
        try:
            if p.exists():
                return float(p.stat().st_mtime)
        except OSError:
            continue
    return 0.0


def inspect_live_processes() -> Dict[str, Any]:
    """
    Inspect live agent processes across OS TTYs, resolving host, PID, TTY, terminal slot,
    working directory, Antigravity root/worker attribution, and Claude/Codex bindings.
    """
    machine = get_machine_identity()
    agy_procs: List[Dict[str, Any]] = []
    claude_procs: List[Dict[str, Any]] = []
    codex_procs: List[Dict[str, Any]] = []
    gemini_procs: List[Dict[str, Any]] = []
    ollama_pid: Optional[int] = None

    try:
        ps_out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,tty=,command="],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        )
    except Exception:
        return {
            "machine": machine,
            "probe_ok": False,
            "agy_tty_count": -1,
            "claude_tty_count": -1,
            "codex_tty_count": -1,
            "gemini_tty_count": -1,
            "agy_roots": {},
            "agy_workers": {},
            "claude_paths": {},
            "codex_paths": {},
            "ollama_pid": None,
            "open_agy_conv_ids": set(),
            "agy_summaries": {},
        }

    all_pids: List[str] = []
    for ln in ps_out.splitlines():
        parts = ln.strip().split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        pid, ppid, tty, cmd = parts[0], parts[1], parts[2], parts[3]
        exe = os.path.basename(cmd.split()[0]).lower()
        if exe == "ollama":
            ollama_pid = int(pid)
            continue
        if tty in ("??", "?", "-"):
            continue
        harness = _detect_harness_from_cmd(cmd)
        if not harness:
            continue
        rec = {
            "pid": int(pid),
            "pid_str": pid,
            "ppid": int(ppid) if ppid.isdigit() else 0,
            "tty": f"tty{tty}" if not tty.startswith("tty") else tty,
            "harness_type": harness,
            "command": cmd,
        }
        all_pids.append(pid)
        if harness == "antigravity":
            agy_procs.append(rec)
        elif harness == "claude_code":
            claude_procs.append(rec)
        elif harness == "codex":
            codex_procs.append(rec)
        elif harness == "gemini":
            gemini_procs.append(rec)

    env_by_pid = _parse_ps_eww(all_pids)
    has_tmux = any("TMUX_PANE" in e for e in env_by_pid.values())
    tmux_panes = _read_tmux_panes() if has_tmux else {}
    lsof_by_pid = _parse_lsof_by_pid(all_pids)

    for proc_list in (agy_procs, claude_procs, codex_procs, gemini_procs):
        for proc in proc_list:
            pid_s = proc["pid_str"]
            env = env_by_pid.get(pid_s, {})
            term_app, term_slot = _format_terminal_slot(env, tmux_panes)
            tmux_pane_id = env.get("TMUX_PANE", "")
            lsof_cwd = lsof_by_pid.get(pid_s, {}).get("cwd", "")
            cwd = lsof_cwd or env.get("PWD", "") or tmux_panes.get(tmux_pane_id, {}).get("tmux_path", "")
            proc["term_app"] = term_app
            proc["term_slot"] = term_slot
            proc["cwd"] = cwd
            proc["project"] = derive_project_name(cwd)
            proc["open_paths"] = lsof_by_pid.get(pid_s, {}).get("paths", [])
            proc["open_agy_convs"] = set(lsof_by_pid.get(pid_s, {}).get("agy_convs", set()))

    # Attribute Antigravity root sessions + active swarm workers per PID
    summaries = read_antigravity_summaries()
    agy_roots: Dict[str, Dict[str, Any]] = {}
    agy_workers: Dict[str, Dict[str, Any]] = {}
    claimed_roots: Set[str] = set()

    # Deterministic order: TTY then PID; narrower FD sets first so single-conv PIDs claim first
    agy_sorted = sorted(agy_procs, key=lambda p: (len(p["open_agy_convs"]), p["tty"], p["pid"]))
    for proc in agy_sorted:
        candidates = [c for c in proc["open_agy_convs"] if c not in claimed_roots]
        if not candidates:
            continue

        def _root_rank(cid: str) -> Tuple[int, int, int, float]:
            meta = summaries.get(cid, {})
            is_root = 1 if not meta.get("parent_conversation_id") else 0
            not_killed = 0 if meta.get("killed") else 1
            active = 1 if meta.get("not_fully_idle") else 0
            mtime = _transcript_mtime_for_conv(cid)
            return (is_root, not_killed, active, mtime)

        root_cid = max(candidates, key=_root_rank)
        claimed_roots.add(root_cid)
        rmeta = summaries.get(root_cid, {})
        proj = proc["project"] or derive_project_name(
            proc["cwd"], workspace_uris=rmeta.get("workspace_uris")
        )
        root_title = rmeta.get("title") or ""
        agy_roots[root_cid] = {
            "host": machine["host"],
            "host_short": machine["host_short"],
            "pid": proc["pid"],
            "tty": proc["tty"],
            "term_app": proc["term_app"],
            "term_slot": proc["term_slot"],
            "cwd": proc["cwd"],
            "project": proj,
            "title": root_title,
            "window_kind": "main",
            "agent_name": rmeta.get("agent_name") or "",
            "parent_conversation_id": rmeta.get("parent_conversation_id") or "",
        }

        # Active non-killed worker sub-windows under this coordinator root
        for child_cid in sorted(proc["open_agy_convs"]):
            if child_cid == root_cid or child_cid in agy_roots:
                continue
            cmeta = summaries.get(child_cid, {})
            if cmeta.get("killed"):
                continue
            parent_cid = cmeta.get("parent_conversation_id") or ""
            is_child_of_root = parent_cid == root_cid
            if not is_child_of_root or not cmeta.get("not_fully_idle"):
                continue
            agy_workers[child_cid] = {
                "host": machine["host"],
                "host_short": machine["host_short"],
                "pid": proc["pid"],
                "tty": proc["tty"],
                "term_app": proc["term_app"],
                "term_slot": proc["term_slot"],
                "cwd": proc["cwd"],
                "project": proj or derive_project_name(proc["cwd"], workspace_uris=cmeta.get("workspace_uris")),
                "title": cmeta.get("title") or "",
                "window_kind": "worker",
                "agent_name": cmeta.get("agent_name") or child_cid[:8],
                "parent_conversation_id": root_cid,
                "parent_agent_id": f"agy-{root_cid[:8]}",
                "parent_title": root_title or f"agy-{root_cid[:8]}",
            }

    # Attribute Claude Code sessions via ~/.claude/sessions/<pid>.json, lsof, or cwd project dir
    claude_pid_files = _read_claude_pid_sessions()
    claude_paths: Dict[str, Dict[str, Any]] = {}
    claimed_claude: Set[str] = set()
    for proc in sorted(claude_procs, key=lambda p: (p["tty"], p["pid"])):
        pid_s = proc["pid_str"]
        chosen_path = ""
        pid_rec = claude_pid_files.get(pid_s)
        if pid_rec:
            sid = str(pid_rec.get("sessionId") or "")
            p_cwd = str(pid_rec.get("cwd") or proc["cwd"] or "")
            if p_cwd and not proc["cwd"]:
                proc["cwd"] = p_cwd
                proc["project"] = derive_project_name(p_cwd)
            if sid:
                enc = encode_claude_project_dir(p_cwd)
                cand_glob = (
                    glob.glob(os.path.expanduser(f"~/.claude/projects/{enc}/{sid}.jsonl"))
                    if enc
                    else glob.glob(os.path.expanduser(f"~/.claude/projects/*/{sid}.jsonl"))
                )
                if cand_glob:
                    chosen_path = cand_glob[0]
        if not chosen_path:
            for op in proc["open_paths"]:
                if ".claude/projects/" in op and op.endswith(".jsonl") and op not in claimed_claude:
                    chosen_path = op
                    break
        if not chosen_path and proc["cwd"]:
            enc = encode_claude_project_dir(proc["cwd"])
            cands = glob.glob(os.path.expanduser(f"~/.claude/projects/{enc}/*.jsonl"))
            cands = [
                c
                for c in cands
                if c not in claimed_claude and "subagents" not in c and "observer-sessions" not in c
            ]
            if cands:
                cands.sort(key=lambda c: os.path.getmtime(c), reverse=True)
                chosen_path = cands[0]
        if chosen_path:
            claimed_claude.add(chosen_path)
            claude_paths[chosen_path] = {
                "host": machine["host"],
                "host_short": machine["host_short"],
                "pid": proc["pid"],
                "tty": proc["tty"],
                "term_app": proc["term_app"],
                "term_slot": proc["term_slot"],
                "cwd": proc["cwd"],
                "project": proc["project"],
                "window_kind": "main",
            }

    # Attribute Codex sessions if active processes present
    codex_paths: Dict[str, Dict[str, Any]] = {}
    for proc in sorted(codex_procs, key=lambda p: (p["tty"], p["pid"])):
        for op in proc["open_paths"]:
            if ".codex/sessions/" in op and op.endswith(".jsonl"):
                codex_paths[op] = {
                    "host": machine["host"],
                    "host_short": machine["host_short"],
                    "pid": proc["pid"],
                    "tty": proc["tty"],
                    "term_app": proc["term_app"],
                    "term_slot": proc["term_slot"],
                    "cwd": proc["cwd"],
                    "project": proc["project"],
                    "window_kind": "main",
                }
                break

    return {
        "machine": machine,
        "probe_ok": True,
        "agy_tty_count": len(agy_procs),
        "claude_tty_count": len(claude_procs),
        "codex_tty_count": len(codex_procs),
        "gemini_tty_count": len(gemini_procs),
        "agy_roots": agy_roots,
        "agy_workers": agy_workers,
        "claude_paths": claude_paths,
        "codex_paths": codex_paths,
        "ollama_pid": ollama_pid,
        "open_agy_conv_ids": set(agy_roots.keys()) | set(agy_workers.keys()),
        "agy_summaries": summaries,
    }


def discover_ollama_ps_sessions(
    registry: Any,
    machine: Optional[Dict[str, str]] = None,
    ollama_pid: Optional[int] = None,
) -> List[Any]:
    """Query local Ollama `/api/ps` (fast 0.35s timeout) for models currently loaded in VRAM."""
    if os.environ.get("CONTEXT_PALACE_DISABLE_NETWORK", "").lower() in ("1", "true", "yes"):
        return []
    from context_palace.models import AgentSession

    mach = machine or get_machine_identity()
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=0.35) as resp:
            if resp.status != 200:
                return []
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return []

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list) or not models:
        return []

    sessions: List[AgentSession] = []
    now = time.time()
    for m in models:
        if not isinstance(m, dict):
            continue
        raw_name = str(m.get("model") or m.get("name") or "").strip()
        if not raw_name:
            continue
        spec = registry.resolve_model_window(raw_name, fetch_live=False)
        ctx_len = int(m.get("context_length") or 0) or spec.max_context_tokens
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_name.lower()).strip("-")
        meta = scrub_metadata(
            {
                "host": mach["host"],
                "host_short": mach["host_short"],
                "pid": ollama_pid,
                "tty": "VRAM",
                "project": raw_name,
                "title": f"Ollama · {raw_name}",
                "canonical_model_name": spec.canonical_name,
                "provider": spec.provider,
                "size_vram": int(m.get("size_vram") or 0),
                "window_kind": "local_model",
                "topic_summary": f"Loaded model {raw_name}",
            }
        )
        sessions.append(
            AgentSession(
                agent_id=f"ollama-{slug[:24]}",
                harness_type="ollama",
                model_id=spec.model_id,
                max_context_tokens=ctx_len,
                used_tokens=0,
                transcript_path=None,
                updated_at=now,
                metadata=meta,
            )
        )
    return sessions


def enrich_session_metadata(
    session: Any,
    extra: Optional[Dict[str, Any]] = None,
    machine: Optional[Dict[str, str]] = None,
) -> None:
    """Attach normalized host, process, workspace, title, and window descriptor fields to `session.metadata`."""
    meta = dict(session.metadata) if isinstance(getattr(session, "metadata", None), dict) else {}
    mach = machine or get_machine_identity()
    if extra:
        for k, v in extra.items():
            if v not in (None, ""):
                meta[k] = v

    if not meta.get("host"):
        meta["host"] = mach["host"]
    meta["host_short"] = shorten_host_name(str(meta.get("host") or mach["host"]))

    if not meta.get("project"):
        meta["project"] = derive_project_name(
            cwd=str(meta.get("cwd") or ""),
            workspace_uris=meta.get("workspace_uris") if isinstance(meta.get("workspace_uris"), list) else None,
        )

    # Clean legacy corrupted model_id in place when clearly polluted by settings prose
    raw_mid = str(getattr(session, "model_id", "") or "")
    cleaned_mid = clean_model_selection_text(raw_mid)
    if cleaned_mid and cleaned_mid != raw_mid and "no-need-to-comment" in raw_mid.lower():
        session.model_id = cleaned_mid.lower().replace(" ", "-")
    meta["model_label"] = clean_model_display(str(getattr(session, "model_id", "")), meta)
    meta["last_seen_at"] = meta.get("last_seen_at") or float(getattr(session, "updated_at", 0.0) or time.time())
    session.metadata = scrub_metadata(meta)


def _short_id_for(agent_id: str) -> str:
    s = str(agent_id or "").strip()
    if "-" in s:
        tail = s.rsplit("-", 1)[-1]
        if len(tail) >= 4 and re.fullmatch(r"[0-9a-fA-F]+", tail):
            return tail[:8]
    return s[:12]


def describe_window(session: Any) -> Dict[str, Any]:
    """
    Produce canonical, scannable identity descriptors for an `AgentSession` (real or synthetic)
    without mutating its stable `agent_id` primary key.
    """
    aid = str(getattr(session, "agent_id", "") or "")
    meta = session.metadata if isinstance(getattr(session, "metadata", None), dict) else {}

    host = str(meta.get("host") or "").strip()
    host_short = str(meta.get("host_short") or (shorten_host_name(host) if host else "")).strip()
    tty = str(meta.get("tty") or "").strip()
    pid = meta.get("pid")
    term_app = str(meta.get("term_app") or "").strip()
    term_slot = str(meta.get("term_slot") or "").strip()
    cwd = str(meta.get("cwd") or "").strip()
    project = str(meta.get("project") or derive_project_name(cwd)).strip()
    title = str(meta.get("title") or "").strip()
    slug = str(meta.get("slug") or "").strip()
    git_branch = str(meta.get("git_branch") or "").strip()
    agent_name = str(meta.get("agent_name") or "").strip()
    parent_title = str(meta.get("parent_title") or meta.get("parent_agent_id") or "").strip()
    window_kind = str(meta.get("window_kind") or ("worker" if agent_name and meta.get("parent_conversation_id") else "main"))
    topic_summary = str(meta.get("topic_summary") or "").strip()
    short_id = _short_id_for(aid)
    model_label = clean_model_display(str(getattr(session, "model_id", "")), meta)

    if window_kind == "worker" and agent_name:
        if len(parent_title) > 20:
            words = parent_title[:20].rsplit(" ", 1)[0]
            parent_short = (words or parent_title[:18]) + "…"
        else:
            parent_short = parent_title
        primary_name = f"↳ {agent_name}" + (f" ({parent_short})" if parent_short else "")
    else:
        primary_name = title or project or slug or topic_summary or aid

    loc_parts: List[str] = []
    if host_short:
        loc_parts.append(host_short)
    if tty:
        loc_parts.append(tty)
    compact_location = ":".join(loc_parts)

    slot_parts: List[str] = []
    if compact_location:
        slot_parts.append(compact_location)
    if term_slot:
        slot_parts.append(f"{term_app} {term_slot}".strip() if term_app else term_slot)
    elif term_app:
        slot_parts.append(term_app)
    if pid:
        slot_parts.append(f"pid {pid}")
    if git_branch and git_branch not in ("HEAD", ""):
        slot_parts.append(f"git:{git_branch}")

    full_location = " · ".join(slot_parts)
    has_identity = bool(host or tty or pid or title or project or slug or agent_name)

    if has_identity:
        at_loc = f"@{compact_location}" if compact_location else ""
        suffix = f" [{short_id}]" if short_id and short_id not in primary_name else ""
        display_label = f"{primary_name} {at_loc}{suffix}".replace("  ", " ").strip()
    else:
        display_label = aid

    return {
        "agent_id": aid,
        "short_id": short_id,
        "name": primary_name,
        "title": title,
        "project": project,
        "cwd": cwd,
        "cwd_short": _short_cwd(cwd),
        "host": host,
        "host_short": host_short,
        "tty": tty,
        "pid": pid,
        "term_app": term_app,
        "term_slot": term_slot,
        "git_branch": git_branch,
        "window_kind": window_kind,
        "agent_name": agent_name,
        "parent_agent_id": str(meta.get("parent_agent_id") or ""),
        "compact_location": compact_location,
        "full_location": full_location,
        "model_label": model_label,
        "display_label": display_label,
        "has_identity": has_identity,
    }


def format_window_label(session: Any, max_len: int = 36) -> str:
    """Format a compact single-line window label that preserves `@host:tty` even when truncated."""
    desc = describe_window(session)
    if not desc["has_identity"]:
        raw = desc["agent_id"]
        return raw if len(raw) <= max_len else raw[: max(1, max_len - 1)] + "…"
    name = desc["name"]
    loc = f"@{desc['compact_location']}" if desc["compact_location"] else ""
    if loc and len(name) + 1 + len(loc) <= max_len:
        return f"{name} {loc}"
    if loc and len(loc) + 4 < max_len:
        keep = max_len - len(loc) - 2
        return f"{name[:keep]}… {loc}"
    return name if len(name) <= max_len else name[: max(1, max_len - 1)] + "…"


def is_remote_session(session: Any, local_host: Optional[str] = None) -> bool:
    """Return True when `session` explicitly belongs to a different machine than `local_host`."""
    meta = session.metadata if isinstance(getattr(session, "metadata", None), dict) else {}
    if meta.get("remote") is True:
        return True
    sess_host = str(meta.get("host") or "").strip()
    if not sess_host:
        return False
    here = local_host or get_machine_identity()["host"]
    return normalize_host_key(sess_host) != normalize_host_key(here)
