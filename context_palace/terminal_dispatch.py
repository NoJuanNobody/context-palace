"""
Immediate terminal `/compact` dispatch with safety guards for Context Palace.

Delivers `/compact` (or another slash command) directly into an idle, local
Antigravity or Claude Code terminal pane/tab across tmux, iTerm2, Apple Terminal,
WezTerm, and Kitty without mutating or touching remote, busy, dead, or caller tabs.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from typing import Any, Callable, Dict, Optional, Tuple

from context_palace.window_identity import is_remote_session

ELIGIBLE_HARNESSES = frozenset({"antigravity", "claude_code"})

_DEFAULT_SUBPROCESS_RUN = subprocess.run

_ITERM2_SLOT_RE = re.compile(r"^w(\d+)t(\d+)p(\d+)(?::.*)?$", re.IGNORECASE)

_ITERM2_TTY_APPLESCRIPT = """on run argv
    set targetTty to item 1 of argv
    set cmdText to item 2 of argv
    tell application "iTerm2"
        repeat with w in windows
            repeat with t in tabs of w
                repeat with s in sessions of t
                    try
                        if (tty of s as text) is equal to targetTty then
                            tell s to write text cmdText
                            return "OK"
                        end if
                    end try
                end repeat
            end repeat
        end repeat
    end tell
    return "NOT_FOUND"
end run"""

_ITERM2_INDEX_APPLESCRIPT = """on run argv
    set wIdx to (item 1 of argv) as integer
    set tIdx to (item 2 of argv) as integer
    set pIdx to (item 3 of argv) as integer
    set cmdText to item 4 of argv
    tell application "iTerm2"
        if (count of windows) >= wIdx then
            set w to window wIdx
            if (count of tabs of w) >= tIdx then
                set t to tab tIdx of w
                if (count of sessions of t) >= pIdx then
                    tell session pIdx of t to write text cmdText
                    return "OK"
                end if
            end if
        end if
    end tell
    return "NOT_FOUND"
end run"""

_ITERM2_UID_APPLESCRIPT = """on run argv
    set targetSlot to item 1 of argv
    set cmdText to item 2 of argv
    tell application "iTerm2"
        repeat with w in windows
            repeat with t in tabs of w
                repeat with s in sessions of t
                    try
                        if (unique ID of s as text) is equal to targetSlot then
                            tell s to write text cmdText
                            return "OK"
                        end if
                    end try
                end repeat
            end repeat
        end repeat
    end tell
    return "NOT_FOUND"
end run"""

_TERMINAL_TTY_APPLESCRIPT = """on run argv
    set targetTty to item 1 of argv
    set cmdText to item 2 of argv
    tell application "Terminal"
        repeat with w in windows
            repeat with t in tabs of w
                try
                    if (tty of t as text) is equal to targetTty then
                        do script cmdText in t
                        return "OK"
                    end if
                end try
            end repeat
        end repeat
    end tell
    return "NOT_FOUND"
end run"""


def _session_metadata(session: Any) -> Dict[str, Any]:
    meta = getattr(session, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _normalize_tty_name(raw_tty: Any) -> str:
    """Normalize `/dev/ttys003` or `ttys003` to bare TTY device name (`ttys003`)."""
    s = str(raw_tty or "").strip()
    if not s or s in ("??", "?", "-", "VRAM"):
        return ""
    if s.startswith("/dev/"):
        s = s[5:]
    elif s.startswith("dev/"):
        s = s[4:]
    s = s.lstrip("/")
    if not s or s in ("??", "?", "-", "VRAM"):
        return ""
    return s


def _first_non_empty(meta: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = str(meta.get(key) or "").strip()
        if val:
            return val
    return ""


def _strip_slot_prefix(raw: str, prefix: str) -> str:
    if len(raw) > 1 and raw[0].lower() == prefix.lower() and raw[1:].isdigit():
        return raw[1:]
    return raw


def _canonical_term_app(raw_app: str) -> str:
    low = str(raw_app or "").strip().lower()
    if low == "tmux":
        return "tmux"
    if low in ("iterm2", "iterm", "iterm.app"):
        return "iTerm2"
    if low in ("terminal", "apple_terminal", "terminal.app"):
        return "Terminal"
    if low == "wezterm":
        return "WezTerm"
    if low == "kitty":
        return "Kitty"
    return ""


def _resolve_terminal_target(session: Any) -> Tuple[str, str]:
    """Resolve `(backend, target)` from `session.metadata`, or `('none', '')`."""
    if session is None:
        return "none", ""
    meta = _session_metadata(session)
    backend = _canonical_term_app(str(meta.get("term_app") or ""))
    if not backend:
        return "none", ""

    norm_tty = _normalize_tty_name(meta.get("tty"))
    if backend == "tmux":
        target = _first_non_empty(meta, "term_slot", "tmux_pane")
        return ("tmux", target) if target else ("none", "")

    if backend == "iTerm2":
        if norm_tty:
            return "iTerm2", f"/dev/{norm_tty}"
        slot = _first_non_empty(meta, "term_slot")
        return ("iTerm2", slot) if slot else ("none", "")

    if backend == "Terminal":
        if norm_tty:
            return "Terminal", f"/dev/{norm_tty}"
        return "none", ""

    if backend == "WezTerm":
        raw_pane = _first_non_empty(meta, "term_slot", "wezterm_pane")
        if not raw_pane:
            return "none", ""
        return "WezTerm", _strip_slot_prefix(raw_pane, "p")

    if backend == "Kitty":
        raw_win = _first_non_empty(meta, "term_slot", "kitty_window_id")
        if not raw_win:
            return "none", ""
        return "Kitty", _strip_slot_prefix(raw_win, "w")

    return "none", ""


def _parse_positive_pid(raw_pid: Any) -> Optional[int]:
    if raw_pid is None or isinstance(raw_pid, bool):
        return None
    s = str(raw_pid).strip()
    if not s:
        return None
    try:
        val = int(s)
    except (TypeError, ValueError):
        return -1
    return val


def can_dispatch_compact(
    session: Any,
    *,
    force: bool = False,
    idle_seconds: float = 2.0,
    self_tty: Optional[str] = None,
    self_pid: Optional[int] = None,
    check_os: bool = True,
) -> Tuple[bool, str]:
    """
    Determine whether `session` is eligible for immediate terminal `/compact` dispatch.

    Returns `(eligible, reason)` where `reason` is `"ok"` when eligible or a machine-readable
    guard reason (`unsupported_harness`, `remote_session`, `unsupported_terminal`,
    `self_terminal`, `busy_transcript`, `dead_process`, `missing_tty`).
    """
    if session is None:
        return False, "unsupported_harness"

    harness = str(getattr(session, "harness_type", "") or "").strip().lower()
    if harness not in ELIGIBLE_HARNESSES:
        return False, "unsupported_harness"

    if is_remote_session(session):
        return False, "remote_session"

    backend, target = _resolve_terminal_target(session)
    if backend == "none" or not target:
        return False, "unsupported_terminal"

    if force:
        return True, "ok"

    meta = _session_metadata(session)
    sess_pid = _parse_positive_pid(meta.get("pid"))
    caller_pid = _parse_positive_pid(self_pid)
    if (
        sess_pid is not None
        and sess_pid > 0
        and caller_pid is not None
        and caller_pid > 0
        and sess_pid == caller_pid
    ):
        return False, "self_terminal"

    norm_sess_tty = _normalize_tty_name(meta.get("tty"))
    norm_self_tty = _normalize_tty_name(self_tty)
    if norm_sess_tty and norm_self_tty and norm_sess_tty == norm_self_tty:
        return False, "self_terminal"

    transcript_path = getattr(session, "transcript_path", None)
    if transcript_path:
        try:
            mtime = float(os.stat(str(transcript_path)).st_mtime)
        except OSError:
            mtime = None
        if mtime is not None and (time.time() - mtime) < float(idle_seconds):
            return False, "busy_transcript"

    if check_os:
        if sess_pid is not None:
            if sess_pid <= 0:
                return False, "dead_process"
            try:
                os.kill(sess_pid, 0)
            except ProcessLookupError:
                return False, "dead_process"
            except PermissionError:
                pass

        if backend in ("iTerm2", "Terminal") and target.startswith("/dev/"):
            if not os.path.exists(target):
                return False, "missing_tty"

    return True, "ok"


def _format_skip_detail(
    reason: str,
    *,
    session: Any,
    backend: str,
    target: str,
    idle_seconds: float,
) -> str:
    meta = _session_metadata(session) if session is not None else {}
    if reason == "unsupported_harness":
        harness = str(getattr(session, "harness_type", "") or "").strip()
        return (
            f"Harness {harness!r} is not eligible for terminal dispatch "
            "(only antigravity and claude_code are supported)."
        )
    if reason == "remote_session":
        host = str(meta.get("host") or "remote").strip()
        return f"Session belongs to remote host {host!r}; skipping local terminal dispatch."
    if reason == "unsupported_terminal":
        term_app = str(meta.get("term_app") or "").strip()
        return f"Unsupported or incomplete local terminal target (term_app={term_app!r})."
    if reason == "self_terminal":
        return "Refusing to dispatch /compact into the caller's own terminal."
    if reason == "busy_transcript":
        return (
            f"Transcript was modified within {idle_seconds:.1f}s; "
            "skipping dispatch during an active turn."
        )
    if reason == "dead_process":
        return f"Target process PID {meta.get('pid')} is no longer running."
    if reason == "missing_tty":
        return f"Target TTY device {target} does not exist."
    return f"Terminal dispatch skipped ({reason}) for {backend} ({target})."


def _decode_stream(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        return raw
    return ""


def _invoke_runner(
    runner: Callable[..., Any],
    argv: list[str],
) -> Tuple[int, str, str]:
    proc = runner(argv, capture_output=True, text=True, timeout=5.0, check=False)
    raw_rc = getattr(proc, "returncode", 0)
    rc = raw_rc if isinstance(raw_rc, int) else 0
    stdout = _decode_stream(getattr(proc, "stdout", ""))
    stderr = _decode_stream(getattr(proc, "stderr", ""))
    return rc, stdout, stderr


def _build_osascript_argv(backend: str, target: str, command: str) -> list[str]:
    if backend == "Terminal":
        return ["osascript", "-e", _TERMINAL_TTY_APPLESCRIPT, target, command]
    # iTerm2: TTY-targeted when target is `/dev/...`, otherwise slot-targeted.
    if target.startswith("/dev/"):
        return ["osascript", "-e", _ITERM2_TTY_APPLESCRIPT, target, command]
    m = _ITERM2_SLOT_RE.match(target)
    if m:
        w_idx = str(int(m.group(1)) + 1)
        t_idx = str(int(m.group(2)) + 1)
        p_idx = str(int(m.group(3)) + 1)
        return ["osascript", "-e", _ITERM2_INDEX_APPLESCRIPT, w_idx, t_idx, p_idx, command]
    return ["osascript", "-e", _ITERM2_UID_APPLESCRIPT, target, command]


def _error_result(
    *,
    backend: str,
    target: str,
    command: str,
    reason: str,
    detail: str,
) -> Dict[str, Any]:
    return {
        "status": "error",
        "dispatched": False,
        "backend": backend,
        "target": target,
        "command": command,
        "reason": reason,
        "detail": detail,
    }


def _run_step(
    runner: Callable[..., Any],
    argv: list[str],
    *,
    backend: str,
    target: str,
    command: str,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    rc, stdout, stderr = _invoke_runner(runner, argv)
    if rc != 0:
        err = (stderr or stdout).strip()
        detail = (
            f"{backend} command failed (exit {rc}): {err}"
            if err
            else f"{backend} command failed (exit {rc})"
        )
        return (
            False,
            stdout,
            _error_result(
                backend=backend,
                target=target,
                command=command,
                reason="command_failed",
                detail=detail,
            ),
        )
    return True, stdout, None


def dispatch_terminal_compact(
    session: Any,
    *,
    command: str = "/compact",
    force: bool = False,
    dry_run: bool = False,
    idle_seconds: float = 2.0,
    runner: Callable[..., Any] = subprocess.run,
    self_tty: Optional[str] = None,
    self_pid: Optional[int] = None,
    check_os: bool = True,
) -> Dict[str, Any]:
    """
    Validate safety guards and dispatch `command` (default `/compact`) to `session`'s local terminal.

    Returns a structured status dictionary with keys:
    `status`, `dispatched`, `backend`, `target`, `command`, `reason`, and `detail`.
    """
    ok, reason = can_dispatch_compact(
        session,
        force=force,
        idle_seconds=idle_seconds,
        self_tty=self_tty,
        self_pid=self_pid,
        check_os=check_os,
    )
    backend, target = _resolve_terminal_target(session)

    if not ok:
        return {
            "status": "skipped",
            "dispatched": False,
            "backend": backend,
            "target": target,
            "command": command,
            "reason": reason,
            "detail": _format_skip_detail(
                reason,
                session=session,
                backend=backend,
                target=target,
                idle_seconds=idle_seconds,
            ),
        }

    if backend == "none" or not target:
        return {
            "status": "skipped",
            "dispatched": False,
            "backend": "none",
            "target": "",
            "command": command,
            "reason": "unsupported_terminal",
            "detail": _format_skip_detail(
                "unsupported_terminal",
                session=session,
                backend="none",
                target="",
                idle_seconds=idle_seconds,
            ),
        }

    if dry_run:
        return {
            "status": "ok",
            "dispatched": False,
            "backend": backend,
            "target": target,
            "command": command,
            "reason": "dry_run",
            "detail": f"Dry run: would dispatch {command!r} via {backend} ({target}).",
        }

    effective_runner = subprocess.run if runner is _DEFAULT_SUBPROCESS_RUN else runner
    cmd_clean = command.rstrip("\r\n")

    try:
        if backend == "tmux":
            commands = [
                ["tmux", "send-keys", "-t", target, "-l", command],
                ["tmux", "send-keys", "-t", target, "Enter"],
            ]
            for argv in commands:
                step_ok, _, err_res = _run_step(
                    effective_runner,
                    argv,
                    backend=backend,
                    target=target,
                    command=command,
                )
                if not step_ok and err_res is not None:
                    return err_res
        elif backend in ("iTerm2", "Terminal"):
            argv = _build_osascript_argv(backend, target, command)
            step_ok, stdout, err_res = _run_step(
                effective_runner,
                argv,
                backend=backend,
                target=target,
                command=command,
            )
            if not step_ok and err_res is not None:
                return err_res
            if "NOT_FOUND" in stdout:
                return _error_result(
                    backend=backend,
                    target=target,
                    command=command,
                    reason="session_not_found",
                    detail=f"{backend} did not find an open session matching {target}.",
                )
        elif backend in ("WezTerm", "Kitty"):
            argv = (
                ["wezterm", "cli", "send-text", "--pane-id", target, "--no-paste", f"{cmd_clean}\r"]
                if backend == "WezTerm"
                else ["kitty", "@", "send-text", "--match", f"id:{target}", f"{cmd_clean}\r"]
            )
            step_ok, _, err_res = _run_step(
                effective_runner,
                argv,
                backend=backend,
                target=target,
                command=command,
            )
            if not step_ok and err_res is not None:
                return err_res
        else:
            return _error_result(
                backend=backend,
                target=target,
                command=command,
                reason="command_failed",
                detail=f"Unknown terminal backend {backend!r}.",
            )
    except Exception as exc:
        err_extra = ""
        if isinstance(exc, subprocess.CalledProcessError):
            err_extra = _decode_stream(getattr(exc, "stderr", "")).strip()
        msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        if err_extra and err_extra not in msg:
            msg = f"{msg} ({err_extra})"
        return _error_result(
            backend=backend,
            target=target,
            command=command,
            reason="command_failed",
            detail=f"{backend} dispatch failed: {msg}",
        )

    return {
        "status": "ok",
        "dispatched": True,
        "backend": backend,
        "target": target,
        "command": command,
        "reason": "dispatched",
        "detail": f"Dispatched {command!r} via {backend} ({target}).",
    }
