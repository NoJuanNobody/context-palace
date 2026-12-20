"""
Unit tests for immediate terminal `/compact` dispatch and safety guards.

All tests run purely in-memory / against `tmp_path` transcripts with mocked runners
and OS checks so live user terminal tabs are never touched.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import pytest

from context_palace import terminal_dispatch
from context_palace.models import AgentSession
from context_palace.terminal_dispatch import can_dispatch_compact, dispatch_terminal_compact


def _make_session(
    *,
    agent_id: str = "claude-test-1",
    harness_type: str = "claude_code",
    transcript_path: str | None = None,
    **metadata: Any,
) -> AgentSession:
    return AgentSession(
        agent_id=agent_id,
        harness_type=harness_type,
        model_id="claude-sonnet-4-6",
        max_context_tokens=200_000,
        used_tokens=150_000,
        transcript_path=transcript_path,
        metadata=dict(metadata),
    )


class _RecordingRunner:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.calls: List[list[str]] = []
        self.kwargs_list: List[dict[str, Any]] = []
        self._responses = list(responses or [])

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        self.kwargs_list.append(dict(kwargs))
        if self._responses:
            nxt = self._responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt
        return subprocess.CompletedProcess(argv, returncode=0, stdout="OK\n", stderr="")


# ---------------------------------------------------------------------------
# Eligibility & guard tests (can_dispatch_compact)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("harness", ["antigravity", "claude_code"])
def test_eligible_harnesses_succeed(harness: str) -> None:
    sess = _make_session(harness_type=harness, term_app="tmux", term_slot="main:0.1")
    ok, reason = can_dispatch_compact(sess, check_os=False)
    assert ok is True
    assert reason == "ok"


@pytest.mark.parametrize("harness", ["codex", "ollama", "gemini", "custom", ""])
def test_unsupported_harnesses_skipped_even_with_force(harness: str) -> None:
    sess = _make_session(harness_type=harness, term_app="tmux", term_slot="main:0.1")
    assert can_dispatch_compact(sess, check_os=False) == (False, "unsupported_harness")
    assert can_dispatch_compact(sess, force=True, check_os=False) == (False, "unsupported_harness")

    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, force=True, runner=runner, check_os=False)
    assert res["status"] == "skipped"
    assert res["dispatched"] is False
    assert res["reason"] == "unsupported_harness"
    assert res["backend"] == "tmux"
    assert res["target"] == "main:0.1"
    assert runner.calls == []


def test_none_session_rejected_safely() -> None:
    assert can_dispatch_compact(None, check_os=False) == (False, "unsupported_harness")
    runner = _RecordingRunner()
    res = dispatch_terminal_compact(None, runner=runner, check_os=False)
    assert res["status"] == "skipped"
    assert res["dispatched"] is False
    assert res["backend"] == "none"
    assert res["target"] == ""
    assert res["reason"] == "unsupported_harness"
    assert runner.calls == []


def test_remote_session_skipped_even_with_force(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXT_PALACE_HOST", "MacBook-Pro")
    remote_flag = _make_session(remote=True, term_app="tmux", term_slot="%1")
    assert can_dispatch_compact(remote_flag, check_os=False) == (False, "remote_session")
    assert can_dispatch_compact(remote_flag, force=True, check_os=False) == (False, "remote_session")

    other_host = _make_session(host="Mac-Studio", term_app="iTerm2", tty="ttys003")
    assert can_dispatch_compact(other_host, check_os=False) == (False, "remote_session")

    same_host = _make_session(host="macbook-pro.local", term_app="tmux", term_slot="%2")
    assert can_dispatch_compact(same_host, check_os=False) == (True, "ok")


@pytest.mark.parametrize(
    "meta",
    [
        {},
        {"term_app": "VSCode", "tty": "ttys001"},
        {"term_app": "", "tty": "ttys001"},
        {"term_app": "tmux", "term_slot": "   "},
        {"term_app": "iTerm2", "tty": "", "term_slot": ""},
        {"term_app": "Terminal", "tty": ""},
        {"term_app": "Terminal", "tty": "??"},
        {"term_app": "Terminal", "tty": "VRAM"},
        {"term_app": "WezTerm", "term_slot": "", "wezterm_pane": ""},
        {"term_app": "Kitty", "term_slot": "", "kitty_window_id": ""},
    ],
)
def test_unsupported_terminal_targets_skipped(meta: dict[str, Any]) -> None:
    sess = _make_session(**meta)
    assert can_dispatch_compact(sess, check_os=False) == (False, "unsupported_terminal")
    assert can_dispatch_compact(sess, force=True, check_os=False) == (False, "unsupported_terminal")

    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, runner=runner, check_os=False)
    assert res["status"] == "skipped"
    assert res["dispatched"] is False
    assert res["backend"] == "none"
    assert res["target"] == ""
    assert res["reason"] == "unsupported_terminal"
    assert runner.calls == []


def test_supported_terminal_target_variants() -> None:
    cases = [
        ({"term_app": "tmux", "term_slot": "main:0.1"}, "tmux", "main:0.1"),
        ({"term_app": "tmux", "term_slot": "  ", "tmux_pane": "%7"}, "tmux", "%7"),
        ({"term_app": "iTerm2", "tty": "ttys003"}, "iTerm2", "/dev/ttys003"),
        ({"term_app": "iTerm2", "tty": "/dev/dv1"}, "iTerm2", "/dev/dv1"),
        ({"term_app": "iTerm2", "tty": "dev0"}, "iTerm2", "/dev/dev0"),
        ({"term_app": "iTerm2", "term_slot": "w0t1p2"}, "iTerm2", "w0t1p2"),
        ({"term_app": "Terminal", "tty": "ttys004"}, "Terminal", "/dev/ttys004"),
        ({"term_app": "WezTerm", "term_slot": "p12"}, "WezTerm", "12"),
        ({"term_app": "WezTerm", "wezterm_pane": "15"}, "WezTerm", "15"),
        ({"term_app": "Kitty", "term_slot": "w3"}, "Kitty", "3"),
        ({"term_app": "Kitty", "kitty_window_id": "9"}, "Kitty", "9"),
    ]
    for meta, exp_backend, exp_target in cases:
        sess = _make_session(**meta)
        ok, reason = can_dispatch_compact(sess, check_os=False)
        assert (ok, reason) == (True, "ok")
        res = dispatch_terminal_compact(sess, dry_run=True, check_os=False)
        assert res["backend"] == exp_backend
        assert res["target"] == exp_target


def test_self_terminal_guard_and_force_override() -> None:
    sess = _make_session(term_app="iTerm2", tty="ttys003", pid=4242)

    assert can_dispatch_compact(sess, self_pid=4242, check_os=False) == (False, "self_terminal")
    assert can_dispatch_compact(sess, self_tty="/dev/ttys003", check_os=False) == (False, "self_terminal")
    assert can_dispatch_compact(sess, self_tty="ttys003", check_os=False) == (False, "self_terminal")
    assert can_dispatch_compact(sess, self_pid=9999, self_tty="/dev/ttys009", check_os=False) == (True, "ok")

    # Empty TTY on both caller and tmux session must NOT trigger self_terminal
    tmux_sess = _make_session(term_app="tmux", term_slot="%1")
    assert can_dispatch_compact(tmux_sess, self_tty="", check_os=False) == (True, "ok")

    # force=True overrides self_terminal
    assert can_dispatch_compact(sess, force=True, self_pid=4242, self_tty="/dev/ttys003", check_os=False) == (
        True,
        "ok",
    )


def test_busy_transcript_guard_and_force_override(tmp_path: Path) -> None:
    tp = tmp_path / "session.jsonl"
    tp.write_text('{"role": "assistant"}\n', encoding="utf-8")

    # Freshly written file -> busy
    sess = _make_session(transcript_path=str(tp), term_app="tmux", term_slot="%1")
    assert can_dispatch_compact(sess, idle_seconds=5.0, check_os=False) == (False, "busy_transcript")

    # Force bypasses busy_transcript
    assert can_dispatch_compact(sess, force=True, idle_seconds=5.0, check_os=False) == (True, "ok")

    # Aged mtime -> idle -> eligible
    old_time = time.time() - 10.0
    os.utime(tp, (old_time, old_time))
    assert can_dispatch_compact(sess, idle_seconds=2.0, check_os=False) == (True, "ok")

    # Non-existent transcript file does not block dispatch
    missing_sess = _make_session(transcript_path=str(tmp_path / "gone.jsonl"), term_app="tmux", term_slot="%1")
    assert can_dispatch_compact(missing_sess, idle_seconds=2.0, check_os=False) == (True, "ok")


def test_os_liveness_and_tty_checks() -> None:
    sess = _make_session(term_app="tmux", term_slot="%1", pid=987654)
    with patch("context_palace.terminal_dispatch.os.kill", side_effect=ProcessLookupError) as mock_kill:
        assert can_dispatch_compact(sess, check_os=True) == (False, "dead_process")
        mock_kill.assert_called_once_with(987654, 0)

    # PermissionError means process exists
    with patch("context_palace.terminal_dispatch.os.kill", side_effect=PermissionError):
        assert can_dispatch_compact(sess, check_os=True) == (True, "ok")

    # Non-positive PID never calls os.kill(0, 0) or os.kill(-1, 0)
    bad_pid_sess = _make_session(term_app="tmux", term_slot="%1", pid=0)
    with patch("context_palace.terminal_dispatch.os.kill") as mock_kill:
        assert can_dispatch_compact(bad_pid_sess, check_os=True) == (False, "dead_process")
        mock_kill.assert_not_called()

    # Live current PID succeeds
    live_sess = _make_session(term_app="tmux", term_slot="%1", pid=os.getpid())
    assert can_dispatch_compact(live_sess, check_os=True) == (True, "ok")

    # TTY-targeted iTerm2 / Terminal checks `/dev/<tty>` when check_os=True
    tty_sess = _make_session(term_app="Terminal", tty="ttys999", pid=os.getpid())
    with patch("context_palace.terminal_dispatch.os.path.exists", return_value=False) as mock_exists:
        assert can_dispatch_compact(tty_sess, check_os=True) == (False, "missing_tty")
        mock_exists.assert_called_once_with("/dev/ttys999")

    with patch("context_palace.terminal_dispatch.os.path.exists", return_value=True):
        assert can_dispatch_compact(tty_sess, check_os=True) == (True, "ok")

    # Slot-targeted iTerm2 without tty does not require /dev/<tty>
    slot_sess = _make_session(term_app="iTerm2", term_slot="w0t0p0", pid=os.getpid())
    assert can_dispatch_compact(slot_sess, check_os=True) == (True, "ok")

    # force=True skips check_os dead_process and missing_tty
    dead_tty_sess = _make_session(term_app="iTerm2", tty="ttys999", pid=987654)
    with patch("context_palace.terminal_dispatch.os.kill", side_effect=ProcessLookupError) as mock_kill:
        assert can_dispatch_compact(dead_tty_sess, force=True, check_os=True) == (True, "ok")
        mock_kill.assert_not_called()


# ---------------------------------------------------------------------------
# Backend dispatch & safety tests (dispatch_terminal_compact)
# ---------------------------------------------------------------------------


def test_dry_run_skips_runner() -> None:
    sess = _make_session(term_app="tmux", term_slot="main:0.2")
    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, dry_run=True, runner=runner, check_os=False)
    assert res["status"] == "ok"
    assert res["dispatched"] is False
    assert res["backend"] == "tmux"
    assert res["target"] == "main:0.2"
    assert res["command"] == "/compact"
    assert res["reason"] == "dry_run"
    assert "Dry run" in res["detail"]
    assert runner.calls == []


def test_dispatch_tmux_literal_then_enter() -> None:
    sess = _make_session(term_app="tmux", term_slot="dev:1.0")
    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, command="/compact keep auth", runner=runner, check_os=False)
    assert res["status"] == "ok"
    assert res["dispatched"] is True
    assert res["backend"] == "tmux"
    assert res["target"] == "dev:1.0"
    assert res["reason"] == "dispatched"
    assert runner.calls == [
        ["tmux", "send-keys", "-t", "dev:1.0", "-l", "/compact keep auth"],
        ["tmux", "send-keys", "-t", "dev:1.0", "Enter"],
    ]


def test_dispatch_tmux_aborts_enter_on_first_failure() -> None:
    sess = _make_session(term_app="tmux", tmux_pane="%4")
    runner = _RecordingRunner(
        [subprocess.CompletedProcess(["tmux"], returncode=1, stdout="", stderr="can't find pane: %4")]
    )
    res = dispatch_terminal_compact(sess, runner=runner, check_os=False)
    assert res["status"] == "error"
    assert res["dispatched"] is False
    assert res["backend"] == "tmux"
    assert res["target"] == "%4"
    assert res["reason"] == "command_failed"
    assert "can't find pane" in res["detail"]
    assert len(runner.calls) == 1


def test_dispatch_iterm2_tty_injection_proof_and_not_found() -> None:
    sess = _make_session(term_app="iTerm2", tty="ttys003")
    evil_cmd = '/compact "quote" \\ ; do shell script "touch /tmp/pwned"'
    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, command=evil_cmd, runner=runner, check_os=False)
    assert res["status"] == "ok"
    assert res["dispatched"] is True
    assert res["backend"] == "iTerm2"
    assert res["target"] == "/dev/ttys003"
    assert len(runner.calls) == 1

    argv = runner.calls[0]
    assert argv[0] == "osascript"
    assert argv[1] == "-e"
    script = argv[2]
    assert "on run argv" in script
    assert 'tell application "iTerm2"' in script
    assert "write text" in script
    # Untrusted command & tty path are passed strictly via argv, never interpolated in AppleScript
    assert evil_cmd not in script
    assert "/dev/ttys003" not in script
    assert argv[3:] == ["/dev/ttys003", evil_cmd]

    # NOT_FOUND stdout maps to session_not_found
    nf_runner = _RecordingRunner(
        [subprocess.CompletedProcess(["osascript"], returncode=0, stdout="NOT_FOUND\n", stderr="")]
    )
    nf_res = dispatch_terminal_compact(sess, runner=nf_runner, check_os=False)
    assert nf_res["status"] == "error"
    assert nf_res["dispatched"] is False
    assert nf_res["reason"] == "session_not_found"


def test_dispatch_iterm2_slot_fallback() -> None:
    sess = _make_session(term_app="iTerm2", term_slot="w1t2p0")
    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, runner=runner, check_os=False)
    assert res["status"] == "ok"
    assert res["dispatched"] is True
    assert res["target"] == "w1t2p0"
    argv = runner.calls[0]
    assert argv[:2] == ["osascript", "-e"]
    assert "on run argv" in argv[2]
    assert argv[3:] == ["2", "3", "1", "/compact"]


def test_dispatch_terminal_app_injection_proof_and_not_found() -> None:
    sess = _make_session(term_app="Terminal", tty="/dev/ttys008")
    evil_cmd = '/compact "$(rm -rf /)" "quoted"'
    runner = _RecordingRunner()
    res = dispatch_terminal_compact(sess, command=evil_cmd, runner=runner, check_os=False)
    assert res["status"] == "ok"
    assert res["dispatched"] is True
    assert res["backend"] == "Terminal"
    assert res["target"] == "/dev/ttys008"

    argv = runner.calls[0]
    assert argv[:2] == ["osascript", "-e"]
    script = argv[2]
    assert "on run argv" in script
    assert 'tell application "Terminal"' in script
    assert "do script" in script
    assert evil_cmd not in script
    assert "/dev/ttys008" not in script
    assert argv[3:] == ["/dev/ttys008", evil_cmd]

    nf_runner = _RecordingRunner(
        [subprocess.CompletedProcess(["osascript"], returncode=0, stdout="NOT_FOUND\n", stderr="")]
    )
    nf_res = dispatch_terminal_compact(sess, runner=nf_runner, check_os=False)
    assert nf_res["status"] == "error"
    assert nf_res["dispatched"] is False
    assert nf_res["reason"] == "session_not_found"


def test_dispatch_wezterm_and_kitty() -> None:
    wez_sess = _make_session(term_app="WezTerm", term_slot="p12")
    wez_runner = _RecordingRunner()
    wez_res = dispatch_terminal_compact(wez_sess, runner=wez_runner, check_os=False)
    assert wez_res["status"] == "ok"
    assert wez_res["dispatched"] is True
    assert wez_res["backend"] == "WezTerm"
    assert wez_res["target"] == "12"
    assert wez_runner.calls == [
        ["wezterm", "cli", "send-text", "--pane-id", "12", "--no-paste", "/compact\r"]
    ]

    kitty_sess = _make_session(term_app="Kitty", term_slot="w3")
    kitty_runner = _RecordingRunner()
    kitty_res = dispatch_terminal_compact(kitty_sess, runner=kitty_runner, check_os=False)
    assert kitty_res["status"] == "ok"
    assert kitty_res["dispatched"] is True
    assert kitty_res["backend"] == "Kitty"
    assert kitty_res["target"] == "3"
    assert kitty_runner.calls == [
        ["kitty", "@", "send-text", "--match", "id:3", "/compact\r"]
    ]


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError("tmux not found"),
        subprocess.TimeoutExpired(cmd=["tmux"], timeout=5.0),
        subprocess.CalledProcessError(returncode=2, cmd=["osascript"], stderr="AppleEvent timed out"),
        RuntimeError("unexpected error"),
    ],
)
def test_runner_exceptions_captured_cleanly(exc: BaseException) -> None:
    sess = _make_session(term_app="tmux", term_slot="%1")
    runner = _RecordingRunner([exc])
    res = dispatch_terminal_compact(sess, runner=runner, check_os=False)
    assert res["status"] == "error"
    assert res["dispatched"] is False
    assert res["reason"] == "command_failed"
    assert type(exc).__name__ in res["detail"]


def test_monkeypatched_can_dispatch_and_subprocess_run(monkeypatch: pytest.MonkeyPatch) -> None:
    sess = _make_session(term_app="Kitty", kitty_window_id="22")
    monkeypatch.setattr(terminal_dispatch, "can_dispatch_compact", lambda *a, **kw: (False, "custom_guard"))
    res = dispatch_terminal_compact(sess)
    assert res["status"] == "skipped"
    assert res["reason"] == "custom_guard"
    assert res["backend"] == "Kitty"
    assert res["target"] == "22"

    # Also verify default runner obeys patch("subprocess.run")
    monkeypatch.undo()
    called: list[list[str]] = []

    def fake_subproc_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        called.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode=0, stdout="", stderr="")

    with patch("subprocess.run", side_effect=fake_subproc_run):
        ok_res = dispatch_terminal_compact(sess, check_os=False)
    assert ok_res["status"] == "ok"
    assert ok_res["dispatched"] is True
    assert called == [["kitty", "@", "send-text", "--match", "id:22", "/compact\r"]]
