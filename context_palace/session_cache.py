"""
Background cache for `inspect_session_context` reports (O(transcript), so never on the UI thread).

One in-flight load per agent; results are cached for `ttl` seconds. Callbacks are marshalled through `post`
(the screen passes `app.call_from_thread`). The lake's sqlite connection is opened with
`check_same_thread=False` and sqlite3 is built in serialized mode (threadsafety==3), so the read-only
inspection is safe to run in a worker thread.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from context_palace.session_xray import Layer, build_layers

MAX_TRANSCRIPT_BYTES = 20 * 1024 * 1024


def default_loader(lake: Any) -> Callable[[str, int], Optional[Dict[str, Any]]]:
    from context_palace.transcript_context import inspect_session_context

    def _load(agent_id: str, turn_limit: int) -> Optional[Dict[str, Any]]:
        sess = lake.get_agent_session(agent_id) if hasattr(lake, "get_agent_session") else None
        tp = getattr(sess, "transcript_path", None) if sess is not None else None
        if tp:
            try:
                if Path(tp).expanduser().stat().st_size > MAX_TRANSCRIPT_BYTES:
                    return None  # too big to scan cheaply: no strata
            except OSError:
                pass
        return inspect_session_context(lake, agent_id, turn_limit=turn_limit)

    return _load


class SessionReportCache:
    def __init__(
        self,
        lake_getter: Callable[[], Any],
        ttl: float = 20.0,
        loader: Optional[Callable[[str, int], Optional[Dict[str, Any]]]] = None,
        post: Optional[Callable[[Callable[[], None]], None]] = None,
        threaded: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lake_getter = lake_getter
        self.ttl = ttl
        self._loader = loader
        self._post = post or (lambda fn: fn())
        self._threaded = threaded
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="cp-xray") if threaded else None
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._reports: Dict[str, Dict[str, Any]] = {}
        self._at: Dict[str, float] = {}
        self._gen: Dict[str, int] = {}
        self._waiting: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}

    # -- reads
    def peek(self, agent_id: str) -> Optional[Dict[str, Any]]:
        return self._reports.get(agent_id)

    def layers(self, agent_id: str) -> Optional[List[Layer]]:
        r = self._reports.get(agent_id)
        return build_layers(r) if r else None

    def loading(self, agent_id: str) -> bool:
        return agent_id in self._waiting

    # -- writes
    def put(self, agent_id: str, report: Dict[str, Any]) -> None:
        with self._lock:
            self._reports[agent_id] = report
            self._at[agent_id] = self._clock()

    def invalidate(self, agent_id: str) -> None:
        with self._lock:
            self._reports.pop(agent_id, None)
            self._at.pop(agent_id, None)
            self._gen[agent_id] = self._gen.get(agent_id, 0) + 1
            self._waiting.pop(agent_id, None)  # in-flight result for the old generation is discarded

    def request(
        self,
        agent_id: str,
        on_ready: Callable[[Dict[str, Any]], None],
        force: bool = False,
        turn_limit: int = 12,
    ) -> None:
        with self._lock:
            fresh = agent_id in self._at and self._clock() - self._at[agent_id] < self.ttl
            if fresh and not force:
                cached = self._reports.get(agent_id)
                if cached is None:
                    return  # recent failed/skipped load: don't retry until the TTL lapses
            else:
                cached = None
                if agent_id in self._waiting:
                    self._waiting[agent_id].append(on_ready)
                    return
                self._waiting[agent_id] = [on_ready]
                gen = self._gen.get(agent_id, 0)
        if cached is not None:
            on_ready(cached)
            return
        if self._threaded and self._executor is not None:
            self._executor.submit(self._run, agent_id, gen, turn_limit)
        else:
            self._run(agent_id, gen, turn_limit)

    def _run(self, agent_id: str, gen: int, turn_limit: int) -> None:
        report: Optional[Dict[str, Any]] = None
        try:
            lake = self._lake_getter()
            loader = self._loader or default_loader(lake)
            report = loader(agent_id, turn_limit)
        except Exception:
            report = None
        with self._lock:
            if self._gen.get(agent_id, 0) != gen:
                return  # invalidated while loading
            cbs = self._waiting.pop(agent_id, [])
            if report is not None:
                self._reports[agent_id] = report
            self._at[agent_id] = self._clock()  # also throttles retries after a failure/skip
        if report is None:
            return

        def _deliver() -> None:
            for cb in cbs:
                try:
                    cb(report)
                except Exception:
                    pass

        try:
            self._post(_deliver)
        except Exception:
            pass  # app already shutting down
