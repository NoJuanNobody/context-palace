"""
Rich / Textual Terminal User Interface (TUI) for Context Palace.
v2 mint/ink layout: WINDOWS / LAKE / GRAPH / AUDIT panes (see tui_view.py, tui_app.py), plus the
live conversational engine ([a] Ask) and the full lake inventory ([l] List All).
Provides full visibility into Connected Local Agents, Auto-Detected Model Context Windows,
the Bitemporal Knowledge Graph, Relationships & Consensus Audit log, and full CRUD controls.
"""

from __future__ import annotations

import inspect
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from rich.console import Console, Group  # type: ignore
    from rich.layout import Layout  # type: ignore
    from rich.panel import Panel  # type: ignore
    from rich.progress_bar import ProgressBar  # type: ignore
    from rich.table import Table  # type: ignore
    from rich.text import Text  # type: ignore
except ImportError:
    class Text:  # type: ignore[no-redef]
        def __init__(self, text: str = "", style: str = "") -> None:
            self.text = str(text)
            self.style = style

        def __str__(self) -> str:
            return self.text

    class Group:  # type: ignore[no-redef]
        def __init__(self, *renderables: Any) -> None:
            self.renderables = renderables

        def __str__(self) -> str:
            return "\n".join(str(r) for r in self.renderables)

    class Panel:  # type: ignore[no-redef]
        def __init__(
            self,
            renderable: Any,
            border_style: str = "",
            title: Optional[str] = None,
        ) -> None:
            self.renderable = renderable
            self.border_style = border_style
            self.title = title

        def __str__(self) -> str:
            header = f"╭─ {self.title} ─╮" if self.title else "╭────────────╮"
            body = str(self.renderable)
            return f"{header}\n{body}\n╰────────────╯"

    class Table:  # type: ignore[no-redef]
        def __init__(
            self,
            title: Optional[str] = None,
            expand: bool = True,
            show_lines: bool = False,
        ) -> None:
            self.title = title
            self.expand = expand
            self.show_lines = show_lines
            self.columns: List[str] = []
            self.rows: List[List[str]] = []

        def add_column(self, header: str, **kwargs: Any) -> None:
            self.columns.append(header)

        def add_row(self, *cells: Any) -> None:
            self.rows.append([str(c) for c in cells])

        def __str__(self) -> str:
            lines: List[str] = []
            if self.title:
                lines.append(f"=== {self.title} ===")
            if self.columns:
                lines.append(" | ".join(self.columns))
                lines.append("-" * max(20, len(lines[-1])))
            for row in self.rows:
                lines.append(" | ".join(row))
            return "\n".join(lines)

    class Layout:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    class ProgressBar:  # type: ignore[no-redef]
        def __init__(self, total: int = 100, completed: int = 0, width: int = 12) -> None:
            self.total = total
            self.completed = completed
            self.width = width

    class Console:  # type: ignore[no-redef]
        def __init__(
            self,
            record: bool = True,
            width: int = 120,
            force_terminal: bool = False,
        ) -> None:
            self.record = record
            self.width = width
            self.force_terminal = force_terminal
            self._buffer: List[str] = []

        def print(self, *objects: Any) -> None:
            for obj in objects:
                self._buffer.append(str(obj))

        def export_text(self) -> str:
            return "\n\n".join(self._buffer) + "\n"

from context_palace.models import (
    AgentSession,
    BeliefRevision,
    ConceptNode,
    ConflictResolutionEvent,
    ContextCapsule,
    RelationEdge,
    estimate_tokens,
)
from context_palace.retrieval import (
    default_capsule_sidecar_path,
    queue_session_capsule_inject,
)
from context_palace import terminal_dispatch as _terminal_dispatch
from context_palace.terminal_dispatch import dispatch_terminal_compact

_ORIG_DISPATCH_TERMINAL_COMPACT = dispatch_terminal_compact


def _detect_caller_tty() -> Optional[str]:
    """Return the caller's TTY device path if stdin is a TTY, else None."""
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            return os.ttyname(sys.stdin.fileno())
    except Exception:
        pass
    return None


def _format_dispatch_note(dispatch_res: Dict[str, Any]) -> str:
    """Format a concise status suffix for a terminal `/compact` dispatch result."""
    if dispatch_res.get("dispatched"):
        backend = dispatch_res.get("backend") or "terminal"
        target = dispatch_res.get("target") or ""
        return f"Dispatched /compact -> {backend} ({target})"
    reason = str(dispatch_res.get("reason") or dispatch_res.get("status") or "skipped")
    status = str(dispatch_res.get("status") or "skipped")
    if reason == "dry_run":
        backend = dispatch_res.get("backend") or "terminal"
        target = dispatch_res.get("target") or ""
        return f"/compact dry_run -> {backend} ({target})"
    if status == "error":
        return f"/compact failed ({reason})"
    return f"/compact skipped ({reason})"


# Graceful optional imports for inventory and conversational engine
try:
    from context_palace.inventory import (  # type: ignore
        LakeInventoryExporter,
        list_everything,
        render_list_all_report,
    )
except (ImportError, ValueError):
    try:
        from .inventory import (  # type: ignore
            LakeInventoryExporter,
            list_everything,
            render_list_all_report,
        )
    except (ImportError, ValueError):
        LakeInventoryExporter = None
        list_everything = None
        render_list_all_report = None

try:
    from context_palace.conversation import ConversationalMemoryPalace  # type: ignore
except (ImportError, ValueError):
    try:
        from .conversation import ConversationalMemoryPalace  # type: ignore
    except (ImportError, ValueError):
        ConversationalMemoryPalace = None


def render_unicode_bar(ratio: float, width: int = 12, colored: bool = True) -> str:
    """
    Render a visual Unicode progress bar using █ and ░ with color coding:
    - green: ratio < 0.60
    - yellow: 0.60 <= ratio < 0.85
    - red: ratio >= 0.85
    """
    safe_ratio = max(0.0, min(1.0, float(ratio)))
    filled = int(round(safe_ratio * width))
    empty = max(0, width - filled)
    bar = ("█" * filled) + ("░" * empty)
    if not colored:
        return bar
    if safe_ratio < 0.60:
        color = "green"
    elif safe_ratio < 0.85:
        color = "yellow"
    else:
        color = "red"
    return f"[{color}]{bar}[/{color}]"


def _synthesize_chat_turn(
    lake: Any,
    retriever: Optional[Any],
    message: str,
    as_of: Optional[float] = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Deterministic conversational synthesis fallback when conversation.py is not yet merged."""
    msg = message.strip()
    msg_lower = msg.lower()

    # 1. Natural Language CRUD: remember / set
    if msg_lower.startswith("remember ") or msg_lower.startswith("set "):
        content = msg[9:].strip() if msg_lower.startswith("remember ") else msg[4:].strip()
        sep = " is " if " is " in content else (" to " if " to " in content else " = ")
        if sep in content:
            name_part, val_part = content.split(sep, 1)
            canonical = name_part.strip().replace(" ", "_").lower()
            val = val_part.strip()
            if hasattr(lake, "create_concept"):
                lake.create_concept(canonical_name=canonical, category="architecture", value=val)
            elif hasattr(lake, "update_concept"):
                lake.update_concept(canonical, new_value=val)
            return {
                "answer": f"Understood. Recorded belief '{canonical}' as '{val}' in Context Lake.",
                "intent": "create",
                "cited_nodes": [canonical],
            }

    # 2. Natural Language CRUD: forget / delete
    if msg_lower.startswith("forget ") or msg_lower.startswith("delete "):
        target = msg[7:].strip().replace(" ", "_").lower()
        if hasattr(lake, "delete_concept"):
            lake.delete_concept(target)
        return {
            "answer": f"Tombstoned concept '{target}' in Context Lake.",
            "intent": "delete",
            "cited_nodes": [target],
        }

    # 3. Time-travel intent
    if "time travel" in msg_lower or "at timestamp" in msg_lower or "as of" in msg_lower:
        return {
            "answer": f"Time-travel belief state reconstructed for query '{msg}' (as_of={as_of}).",
            "intent": "time_travel",
            "cited_nodes": [],
        }

    # 4. Proactive query intent
    nodes: List[Any] = []
    edges: List[Any] = []
    if retriever is not None and hasattr(retriever, "query_subgraph"):
        try:
            nodes, edges = retriever.query_subgraph(query=msg, top_k=top_k, as_of=as_of)
        except Exception:
            pass

    if not nodes and hasattr(lake, "list_concepts"):
        all_nodes = lake.list_concepts(include_tombstoned=False)
        words = [w for w in msg_lower.split() if len(w) > 3]
        for n in all_nodes:
            txt = f"{n.canonical_name} {n.active_value} {n.category}".lower()
            if any(w in txt for w in words):
                nodes.append(n)
        if not nodes and all_nodes:
            nodes = all_nodes[:min(3, len(all_nodes))]

    cited = [n.canonical_name for n in nodes if hasattr(n, "canonical_name")]
    if nodes:
        summaries = [f"• {n.canonical_name} ({n.category}): {n.active_value}" for n in nodes[:5]]
        answer = f"Found {len(nodes)} relevant belief(s) in Context Palace:\n" + "\n".join(summaries)
    else:
        answer = f"No active concepts found matching '{msg}' in Context Palace."

    return {
        "answer": answer,
        "intent": "query",
        "cited_nodes": cited,
    }


def _call_compatible(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a callable while filtering kwargs to accepted parameters if needed."""
    try:
        sig = inspect.signature(fn)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not accepts_var_kw:
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return fn(*args, **filtered_kwargs)
    except (ValueError, TypeError):
        pass
    return fn(*args, **kwargs)


class MemoryPalaceTUI:
    """
    Rich/Textual TUI Dashboard & Interactive CRUD Inspector for the Federated Context Lake.
    Context Palace v2 (mint/ink): WINDOWS / LAKE / GRAPH / AUDIT panes, with the
    conversational engine ([a] Ask, answers in AUDIT) and full inventory ([l] List All).
    """

    HOTKEY_BAR_TEXT = (
        "[c] Create  [r] Read  [u] Update  [d] Delete  [l] List All  [a] Ask  "
        "[p] Pin & Inject  [m] Models  [t] Time-Travel  [q] Quit"
    )

    def __init__(
        self,
        lake: Any,
        retriever: Optional[Any] = None,
        registry: Optional[Any] = None,
        theme_mode: str = "dark",
    ) -> None:
        self.lake = lake
        self.retriever = retriever
        self.registry = registry
        self.theme_mode: str = theme_mode if theme_mode in ("dark", "light") else "dark"
        self.as_of: Optional[float] = None
        self.selected_agent_id: Optional[str] = None
        self.selected_node_id: Optional[str] = None
        self.graph_sort_order: str = "pinned_recent"
        self.status_message: str = "Ready"
        self.chat_history: List[Dict[str, Any]] = []
        self.last_capsule: Optional[Dict[str, Any]] = None
        self.last_output: List[str] = []
        self._sessions_synced_at: float = 0.0

    @staticmethod
    def _clean_agent_sessions(raw: Sequence[AgentSession]) -> List[AgentSession]:
        cleaned: List[AgentSession] = []
        for s in raw:
            tp = str(s.transcript_path or "")
            if "/chunks/" in tp or "observer-sessions" in tp:
                continue
            if s.agent_id.startswith("session-") and s.harness_type == "conversation" and not tp:
                continue
            cleaned.append(s)
        return cleaned

    def sync_sessions_now(self) -> List[AgentSession]:
        """Explicitly reconcile live OS agent sessions into the lake (may take ~1-3s)."""
        return self._fetch_agent_sessions(force_sync=True)

    def discover_live_sessions_for_sync(
        self,
        existing_snapshot: Sequence[AgentSession],
        limit: int = 24,
    ) -> Tuple[Optional[List[AgentSession]], Dict[str, Dict[str, Any]]]:
        """
        Phase 1 (worker-thread, read-only) of two-phase thread-safe live-session sync.
        Runs OS/transcript discovery and pre-extracts transcript topic summaries off the
        UI thread without performing any SQLite reads or writes on `self.lake`.
        """
        from context_palace.model_registry import ModelContextRegistry
        from context_palace.summarizer import extract_transcript_summary
        from context_palace.window_identity import get_machine_identity, is_remote_session

        discovered: Optional[List[AgentSession]] = None
        if self.registry is not None and not isinstance(self.registry, ModelContextRegistry):
            if hasattr(self.registry, "discover_local_agents"):
                discovered = list(
                    _call_compatible(
                        self.registry.discover_local_agents,
                        search_dirs=None,
                        limit=limit,
                        active_only=True,
                    )
                )
        else:
            db_path_str = str(getattr(self.lake, "db_path", "") or "")
            default_db_str = os.path.expanduser("~/.context_palace/context_lake.db")
            is_live_user_db = (
                os.path.abspath(os.path.expanduser(db_path_str)) == os.path.abspath(default_db_str)
                if db_path_str and db_path_str != ":memory:"
                else False
            )
            local_host = get_machine_identity()["host"]
            has_real_transcript_sessions = any(
                not is_remote_session(s, local_host=local_host)
                and s.transcript_path
                and (
                    ".gemini/antigravity-cli/brain" in str(s.transcript_path)
                    or ".claude/projects" in str(s.transcript_path)
                    or ".codex/sessions" in str(s.transcript_path)
                )
                for s in existing_snapshot
            )
            if not is_live_user_db and not has_real_transcript_sessions:
                return None, {}
            reg = self.registry if isinstance(self.registry, ModelContextRegistry) else ModelContextRegistry()
            discovered = list(
                _call_compatible(
                    reg.discover_local_agents,
                    search_dirs=None,
                    limit=limit,
                    active_only=True,
                )
            )

        preextracted: Dict[str, Dict[str, Any]] = {}
        for sess in discovered or ():
            tp = getattr(sess, "transcript_path", None)
            if not tp or not isinstance(tp, str) or tp in preextracted:
                continue
            if os.path.exists(tp):
                try:
                    preextracted[tp] = extract_transcript_summary(tp)
                except Exception:
                    pass

        return discovered, preextracted

    def apply_synced_sessions(
        self,
        discovered: Optional[List[AgentSession]],
        preextracted_topics: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[AgentSession]:
        """
        Phase 2 (UI-thread, TOCTOU-safe) of two-phase thread-safe live-session sync.
        Re-reads `self.lake.list_agent_sessions()` immediately before merging metadata and
        pruning stale sessions so edits made during discovery are never clobbered.
        """
        from context_palace.model_registry import ModelContextRegistry
        from context_palace.models import preserve_session_metadata
        from context_palace.summarizer import sync_session_topics_to_lake
        from context_palace.window_identity import (
            enrich_session_metadata,
            get_machine_identity,
            is_remote_session,
        )

        existing: List[AgentSession] = []
        if hasattr(self.lake, "list_agent_sessions"):
            existing = list(self.lake.list_agent_sessions())
        elif hasattr(self.lake, "get_agent_sessions"):
            existing = list(self.lake.get_agent_sessions())

        if discovered is None:
            self._sessions_synced_at = time.monotonic()
            return self._clean_agent_sessions(existing)

        existing_by_id = {s.agent_id: s for s in existing}
        live_by_id = {s.agent_id: s for s in discovered}
        is_default_registry = self.registry is None or isinstance(self.registry, ModelContextRegistry)

        local_host = get_machine_identity()["host"]

        def _is_closed_local_transcript(sess: AgentSession) -> bool:
            if is_remote_session(sess, local_host=local_host):
                return False
            tp = str(sess.transcript_path or "")
            return (
                ".gemini/antigravity-cli/brain" in tp
                or ".claude/projects" in tp
                or ".codex/sessions" in tp
                or (bool(tp) and not os.path.exists(tp))
            )

        if is_default_registry:
            for old_s in existing:
                if old_s.agent_id not in live_by_id and _is_closed_local_transcript(old_s):
                    if hasattr(self.lake, "delete_agent_session"):
                        self.lake.delete_agent_session(old_s.agent_id)

        result: List[AgentSession] = []
        for s in discovered:
            prev = existing_by_id.get(s.agent_id)
            if prev is not None:
                preserve_session_metadata(s, prev)
            if is_default_registry:
                enrich_session_metadata(s)
            if hasattr(self.lake, "upsert_agent_session"):
                self.lake.upsert_agent_session(s)
            result.append(s)

        for old_s in existing:
            if old_s.agent_id not in live_by_id:
                if not is_default_registry or not _is_closed_local_transcript(old_s):
                    result.append(old_s)

        try:
            sync_session_topics_to_lake(
                self.lake,
                discovered,
                preextracted_topics=preextracted_topics,
            )
        except Exception:
            pass

        self._sessions_synced_at = time.monotonic()
        return self._clean_agent_sessions(result)

    def _fetch_agent_sessions(self, force_sync: bool = False) -> List[AgentSession]:
        raw: List[AgentSession] = []
        if force_sync:
            try:
                from context_palace.model_registry import sync_live_agent_sessions

                raw = sync_live_agent_sessions(self.lake, self.registry)
                self._sessions_synced_at = time.monotonic()
            except Exception:
                raw = []
        if not raw:
            if hasattr(self.lake, "list_agent_sessions"):
                sessions = self.lake.list_agent_sessions()
                raw = list(sessions) if sessions else []
            elif hasattr(self.lake, "get_agent_sessions"):
                sessions = self.lake.get_agent_sessions()
                raw = list(sessions) if sessions else []
            # If the lake has zero sessions and we haven't synced yet, try a one-time sync
            if not raw and not force_sync and self._sessions_synced_at == 0.0:
                self._sessions_synced_at = time.monotonic()
                try:
                    from context_palace.model_registry import sync_live_agent_sessions

                    raw = sync_live_agent_sessions(self.lake, self.registry)
                except Exception:
                    pass

        return self._clean_agent_sessions(raw)

    def _fetch_concepts_and_edges(
        self,
        as_of: Optional[float] = None,
        search_query: str = "",
    ) -> tuple[List[ConceptNode], List[RelationEdge], List[ConflictResolutionEvent]]:
        nodes: List[ConceptNode] = []
        edges: List[RelationEdge] = []
        conflicts: List[ConflictResolutionEvent] = []

        q_strip = (search_query or "").strip()
        if q_strip and self.retriever is not None and hasattr(self.retriever, "search_memory"):
            search_res = self.retriever.search_memory(
                query=q_strip,
                top_k=50,
                hops=1,
                as_of=as_of,
                include_pinned=False,
                mode="hybrid",
            )
            nodes = list(search_res.nodes)
            edges = list(search_res.edges)
        elif as_of is not None and hasattr(self.lake, "snapshot"):
            snap = _call_compatible(self.lake, as_of=as_of) if callable(self.lake) else _call_compatible(self.lake.snapshot, as_of=as_of)
            if isinstance(snap, dict):
                raw_nodes = snap.get("nodes", snap.get("concepts", []))
                raw_edges = snap.get("edges", snap.get("relations", []))
                raw_conflicts = snap.get("conflicts", snap.get("conflict_events", []))
                for item in raw_nodes:
                    if isinstance(item, ConceptNode):
                        nodes.append(item)
                    elif isinstance(item, dict):
                        nodes.append(
                            ConceptNode(
                                node_id=str(item.get("node_id", "")),
                                canonical_name=str(item.get("canonical_name", "")),
                                category=str(item.get("category", "general")),
                                active_value=str(item.get("active_value", item.get("value", ""))),
                                summary=str(item.get("summary", "")),
                                confidence=float(item.get("confidence", 0.9)),
                                pinned=bool(item.get("pinned", False)),
                                source_agent_id=str(item.get("source_agent_id", "system")),
                                created_at=float(item.get("created_at", 0.0)),
                                updated_at=float(item.get("updated_at", 0.0)),
                                tombstoned=bool(item.get("tombstoned", False)),
                            )
                        )
                for edge in raw_edges:
                    if isinstance(edge, RelationEdge):
                        edges.append(edge)
                    elif isinstance(edge, dict):
                        edges.append(
                            RelationEdge(
                                edge_id=str(edge.get("edge_id", "")),
                                source_id=str(edge.get("source_id", "")),
                                target_id=str(edge.get("target_id", "")),
                                relation_type=str(edge.get("relation_type", "related_to")),
                                weight=float(edge.get("weight", 1.0)),
                                source_agent_id=str(edge.get("source_agent_id", "system")),
                                valid_from=float(edge.get("valid_from", 0.0)),
                                valid_to=edge.get("valid_to"),
                            )
                        )
                for c in raw_conflicts:
                    if isinstance(c, ConflictResolutionEvent):
                        conflicts.append(c)
        else:
            if search_query and hasattr(self.lake, "search_concepts"):
                nodes = list(_call_compatible(self.lake.search_concepts, search_query, limit=50))
            elif hasattr(self.lake, "list_concepts"):
                nodes = list(_call_compatible(self.lake.list_concepts, include_tombstoned=False))

            if hasattr(self.lake, "list_edges"):
                edges = list(_call_compatible(self.lake.list_edges, active_only=True))
            elif hasattr(self.lake, "get_edges"):
                edges = list(_call_compatible(self.lake.get_edges))

        if not conflicts:
            if hasattr(self.lake, "list_conflict_events"):
                conflicts = list(_call_compatible(self.lake.list_conflict_events))
            elif hasattr(self.lake, "get_conflict_events"):
                conflicts = list(_call_compatible(self.lake.get_conflict_events))

        if q_strip and not (self.retriever is not None and hasattr(self.retriever, "search_memory")) and not hasattr(self.lake, "search_concepts"):
            q_lower = q_strip.lower()
            nodes = [
                n
                for n in nodes
                if q_lower in n.canonical_name.lower()
                or q_lower in n.category.lower()
                or q_lower in n.active_value.lower()
                or q_lower in n.summary.lower()
                or q_lower in n.node_id.lower()
            ]

        return nodes, edges, conflicts

    def collect_dashboard_data(
        self,
        as_of: Optional[float] = None,
        selected_agent_id: Optional[str] = None,
        search_query: str = "",
        frontend: str = "rich",
        size: Optional[tuple] = None,
    ) -> "DashboardData":
        """
        Gather live data for the WINDOWS / LAKE / GRAPH / AUDIT panes from the lake,
        consensus weights and the last pushed capsule.
        """
        import time as _time

        from context_palace.consensus import PROVENANCE_WEIGHTS
        from context_palace.tui_view import DashboardData

        effective_as_of = as_of if as_of is not None else self.as_of
        effective_agent = selected_agent_id if selected_agent_id is not None else self.selected_agent_id

        sessions = self._fetch_agent_sessions()
        nodes, edges, conflicts = self._fetch_concepts_and_edges(
            as_of=effective_as_of, search_query=search_query
        )

        # Provenance per node = provenance_type of its active (or latest as-of) revision.
        node_prov: Dict[str, str] = {}
        rev_prov: Dict[str, str] = {}
        rev_val: Dict[str, str] = {}
        if hasattr(self.lake, "get_belief_history"):
            wanted = {n.node_id for n in nodes}
            wanted.update(c.node_id for c in conflicts)
            for nid in wanted:
                try:
                    history = list(self.lake.get_belief_history(nid))
                except Exception:
                    continue
                for rev in history:
                    rev_prov[rev.revision_id] = rev.provenance_type
                    rev_val[rev.revision_id] = rev.value
                visible = [
                    r
                    for r in history
                    if effective_as_of is None
                    or (r.valid_from <= effective_as_of and (r.valid_to is None or r.valid_to > effective_as_of))
                ]
                active = [r for r in visible if effective_as_of is not None or r.valid_to is None] or visible
                if active:
                    node_prov[nid] = active[-1].provenance_type

        rev_count: Optional[int] = None
        rev_ts: List[float] = []
        if hasattr(self.lake, "list_revision_timestamps"):
            try:
                rev_ts = list(self.lake.list_revision_timestamps())
                rev_count = len(rev_ts)
            except Exception:
                rev_ts = []

        selected_chat_ctx: List[Dict[str, Any]] = []
        selected_chat_src = ""
        active_nodes = [n for n in nodes if not getattr(n, "tombstoned", False)]
        audit_node = None
        if self.selected_node_id:
            audit_node = next(
                (n for n in active_nodes if n.canonical_name == self.selected_node_id or n.node_id == self.selected_node_id),
                None,
            )
        if audit_node is None and active_nodes:
            audit_node = sorted(
                active_nodes,
                key=lambda n: (not bool(n.pinned), -float(n.confidence), -float(getattr(n, "updated_at", 0.0))),
            )[0]
        if audit_node is not None:
            try:
                from context_palace.transcript_context import resolve_surrounding_chat

                n_hist = list(self.lake.get_belief_history(audit_node.node_id)) if hasattr(self.lake, "get_belief_history") else []
                act_rev = next((r for r in reversed(n_hist) if getattr(r, "valid_to", None) is None), n_hist[-1] if n_hist else None)
                aid = (getattr(act_rev, "source_agent_id", None) if act_rev else None) or getattr(audit_node, "source_agent_id", "")
                tid = int(getattr(act_rev, "turn_id", 1) or 1) if act_rev else 1
                vhint = (getattr(act_rev, "value", "") if act_rev else "") or getattr(audit_node, "active_value", "")
                ctx_list, selected_chat_src = resolve_surrounding_chat(
                    self.lake,
                    agent_id=aid,
                    turn_id=tid,
                    value_hint=vhint,
                    window=1,
                )
                selected_chat_ctx = [c.to_dict() for c in ctx_list]
            except Exception:
                selected_chat_ctx = []
                selected_chat_src = ""

        return DashboardData(
            now=_time.time(),
            as_of=effective_as_of,
            db_path=str(getattr(self.lake, "db_path", ":memory:")),
            status_message=self.status_message,
            search_query=search_query,
            selected_agent_id=effective_agent,
            selected_node_id=self.selected_node_id,
            graph_sort_order=self.graph_sort_order,
            sessions=sessions,
            nodes=nodes,
            edges=edges,
            conflicts=conflicts,
            node_provenance=node_prov,
            revision_provenance=rev_prov,
            revision_values=rev_val,
            revision_count=rev_count,
            revision_timestamps=rev_ts,
            provenance_weights=dict(PROVENANCE_WEIGHTS),
            last_capsule=self.last_capsule,
            last_output=list(self.last_output),
            chat_history=list(self.chat_history),
            selected_chat_context=selected_chat_ctx,
            selected_chat_source=selected_chat_src,
            frontend=frontend,
            size=size,
            theme_mode=self.theme_mode,
        )

    def render_dashboard(
        self,
        as_of: Optional[float] = None,
        selected_agent_id: Optional[str] = None,
        search_query: str = "",
        width: int = 120,
    ) -> str:
        """
        Render the v2 Memory Palace TUI (header, WINDOWS / LAKE / GRAPH / AUDIT panes,
        hotkey status bar) into a plain-text string. Below 160 columns the 2x2 grid
        stacks into a single column so the WINDOWS table keeps all of its columns.
        """
        from rich.console import Console as RichConsole

        from context_palace.tui_view import build_dashboard

        data = self.collect_dashboard_data(
            as_of=as_of,
            selected_agent_id=selected_agent_id,
            search_query=search_query,
            frontend="rich",
            size=(width, 0),
        )
        data.size = None
        import io

        console = RichConsole(
            record=True, width=width, force_terminal=False, color_system=None, file=io.StringIO()
        )
        console.print(build_dashboard(data, width=width))
        return console.export_text()

    def render_to_text(
        self,
        width: int = 140,
        as_of: Optional[float] = None,
        selected_agent_id: Optional[str] = None,
        search_query: str = "",
    ) -> str:
        """Render the complete four-pane v2 TUI dashboard to text."""
        return self.render_dashboard(
            as_of=as_of,
            selected_agent_id=selected_agent_id,
            search_query=search_query,
            width=width,
        )

    def handle_command(self, cmd: str) -> Dict[str, Any]:
        """
        Execute an interactive command in the Memory Palace TUI:
        - 'l' or 'list-all': renders full untruncated inventory and updates status message.
        - 'a', 'ask', or 'chat <msg>': runs conversational turn against Context Palace.
        - 'c', 'r', 'u', 'd', 'p', 'm', 't': delegates to execute_key_action.
        """
        cmd_str = cmd.strip()
        if not cmd_str:
            return {"status": "ok", "message": "empty command"}

        if cmd_str.startswith("/"):
            action = "search"
            arg = cmd_str[1:].strip()
        else:
            parts = cmd_str.split(maxsplit=1)
            action = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

        if action in ("search", "find", "bm25", "graphrag"):
            search_mode = action if action in ("bm25", "graphrag") else "hybrid"
            query_text = arg.strip()
            if self.retriever is not None and hasattr(self.retriever, "search_memory"):
                res = self.retriever.search_memory(
                    query=query_text,
                    top_k=12,
                    hops=0 if search_mode == "bm25" else 1,
                    as_of=self.as_of,
                    mode=search_mode,
                )
                hits_dicts = [h.to_dict() for h in res.hits]
                self.status_message = (
                    f"Search ({res.mode}) matched {len(res.hits)} node(s), {len(res.edges)} edge(s) for {query_text!r}"
                )
                self.last_output = [
                    f"palace$ {action} {query_text}  → {len(res.hits)} hit(s) · {len(res.communities)} community(ies)",
                    *[
                        f"  - {h['canonical_name']} (score={h['score']:.3f}, bm25={h['bm25_score']:.3f}, ppr={h['ppr_score']:.3f}): {h['active_value'][:80]}"
                        for h in hits_dicts[:6]
                    ],
                ]
                return {
                    "status": "ok",
                    "action": "search",
                    "mode": res.mode,
                    "query": query_text,
                    "count": len(res.hits),
                    "hits": hits_dicts,
                    "communities": [c.to_dict() for c in res.communities],
                    "paths": [p.to_dict() for p in res.paths],
                    "context_text": res.context_text,
                    "message": self.status_message,
                }
            matched = (
                list(_call_compatible(self.lake.search_concepts, query_text, limit=12))
                if hasattr(self.lake, "search_concepts")
                else []
            )
            self.status_message = f"Search matched {len(matched)} node(s) for {query_text!r}"
            return {
                "status": "ok",
                "action": "search",
                "mode": "fts5",
                "query": query_text,
                "count": len(matched),
                "hits": [n.to_dict() for n in matched],
                "message": self.status_message,
            }

        if action in ("l", "list-all", "ls"):
            nodes, edges, _ = self._fetch_concepts_and_edges(as_of=self.as_of)
            sessions = self._fetch_agent_sessions()
            n_count = len(nodes)
            m_count = len(edges)
            k_count = len(sessions)
            self.status_message = f"Listed all {n_count} nodes, {m_count} edges, {k_count} sessions"
            self.last_output = [f"palace$ l  → {n_count} nodes · {m_count} edges · {k_count} sessions"]
            return {
                "status": "ok",
                "action": "list-all",
                "nodes": n_count,
                "edges": m_count,
                "sessions": k_count,
                "message": self.status_message,
            }

        if action in ("a", "ask", "chat"):
            message = arg or "What do my agents know about federated memory?"
            answer = ""
            cited: List[str] = []
            intent = "query"
            if ConversationalMemoryPalace is not None:
                try:
                    engine = _call_compatible(
                        ConversationalMemoryPalace,
                        lake=self.lake,
                        retriever=self.retriever,
                        registry=self.registry,
                    )
                    turn = engine.ask(message, as_of=self.as_of)
                    answer = getattr(turn, "answer", str(turn.get("answer", "")))
                    raw_cited = getattr(turn, "cited_nodes", list(turn.get("cited_nodes", [])))
                    cited = [
                        str(c.get("canonical_name") or c.get("node_id") or "")
                        if isinstance(c, dict)
                        else str(c)
                        for c in raw_cited
                    ]
                    raw_intent = getattr(turn, "intent", str(turn.get("intent", "query")))
                    intent = "create" if raw_intent == "remember" else ("delete" if raw_intent == "forget" else raw_intent)
                except Exception:
                    turn = _synthesize_chat_turn(self.lake, self.retriever, message, as_of=self.as_of)
                    answer = turn["answer"]
                    cited = turn["cited_nodes"]
                    intent = turn["intent"]
            else:
                turn = _synthesize_chat_turn(self.lake, self.retriever, message, as_of=self.as_of)
                answer = turn["answer"]
                cited = turn["cited_nodes"]
                intent = turn["intent"]

            self.chat_history.append(
                {"user": message, "palace": answer, "cited_nodes": cited, "intent": intent}
            )
            self.status_message = f"Palace answered: {answer[:40]}..."
            return {
                "status": "ok",
                "action": "chat",
                "message": message,
                "answer": answer,
                "cited_nodes": cited,
                "intent": intent,
            }

        # Delegate single-character actions to execute_key_action
        if action in ("c", "r", "u", "d", "p", "m", "t", "k", "theme", "e", "s"):
            payload: Dict[str, Any] = {}
            if action == "c":
                c_parts = arg.split(maxsplit=2)
                payload["canonical_name"] = c_parts[0] if len(c_parts) > 0 else "concept"
                payload["category"] = c_parts[1] if len(c_parts) > 1 else "architecture"
                payload["value"] = c_parts[2] if len(c_parts) > 2 else ""
            elif action in ("r", "d", "p"):
                payload["node_id_or_name"] = arg.strip()
            elif action == "u":
                u_parts = arg.split(maxsplit=1)
                payload["node_id_or_name"] = u_parts[0] if len(u_parts) > 0 else ""
                payload["new_value"] = u_parts[1] if len(u_parts) > 1 else ""
            elif action == "t":
                payload["as_of"] = float(arg.strip()) if arg.strip() else None
            elif action in ("k", "theme"):
                action = "k"
                if arg.strip().lower() in ("dark", "light"):
                    payload["theme_mode"] = arg.strip().lower()
            return self.execute_key_action(action, payload)

        return {"status": "error", "message": f"Unknown command: {cmd_str}"}

    def execute_key_action(
        self,
        key: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute deterministic CRUD or control actions in the Memory Palace.
        Supported keys:
          - 'c': Create Concept
          - 'r': Read Concept & Belief History
          - 'u': Update Concept Belief
          - 'd': Delete / Tombstone / Hard-Evict Concept
          - 'p': Pin Concept & Build/Inject Context Capsule
          - 'm': Refresh Auto-Detected Model Windows for Local Agents
          - 't': Time-Travel Snapshot
          - 'l': List All Inventory
          - 'a': Ask / Conversational Chat
        """
        payload = payload or {}
        action_key = key.strip().lower()

        if action_key in ("l", "list-all"):
            return self.handle_command("l")

        if action_key in ("a", "ask", "chat"):
            msg = payload.get("message") or payload.get("query") or ""
            return self.handle_command(f"a {msg}".strip())

        if action_key == "c":
            from context_palace.secrets import sanitize_secret_node_value, scrub_text

            canonical_name = scrub_text(payload["canonical_name"])
            category = payload.get("category", "architecture")
            value = payload.get("value", payload.get("active_value", ""))
            summary = payload.get("summary", "")
            if str(category).strip().lower() == "secret":
                category = "secret"
                value, summary = sanitize_secret_node_value(canonical_name, value, summary)
            else:
                value = scrub_text(value)
                summary = scrub_text(summary)
            confidence = float(payload.get("confidence", 0.9))
            source_agent_id = payload.get("source_agent_id", "operator_tui")
            provenance_type = payload.get("provenance_type", "operator_crud")
            pinned = bool(payload.get("pinned", False))
            timestamp = payload.get("timestamp")

            kwargs: Dict[str, Any] = {
                "canonical_name": canonical_name,
                "category": category,
                "value": value,
                "summary": summary,
                "confidence": confidence,
                "source_agent_id": source_agent_id,
                "provenance_type": provenance_type,
                "pinned": pinned,
            }
            if timestamp is not None:
                kwargs["timestamp"] = float(timestamp)

            node = _call_compatible(self.lake.create_concept, **kwargs)
            edge_target = (payload.get("edge_target") or "").strip()
            edge_relation = (payload.get("edge_relation") or "related_to").strip() or "related_to"
            edge_obj = None
            if edge_target and hasattr(self.lake, "add_edge"):
                edge_obj = _call_compatible(
                    self.lake.add_edge,
                    source_id=node.node_id,
                    target_id=edge_target,
                    relation_type=edge_relation,
                    source_agent_id=source_agent_id,
                )
            self.status_message = f"Created concept '{canonical_name}'"
            return {
                "status": "ok",
                "action": "create",
                "node": node.to_dict() if hasattr(node, "to_dict") else node,
                "edge": edge_obj.to_dict() if (edge_obj and hasattr(edge_obj, "to_dict")) else edge_obj,
            }

        if action_key == "r":
            identifier = payload.get("node_id_or_name") or payload.get("canonical_name") or payload.get("node_id")
            if not identifier:
                raise ValueError("Missing 'node_id_or_name' in payload for read action 'r'.")
            node = self.lake.get_concept(identifier)
            history: List[BeliefRevision] = []
            if hasattr(self.lake, "get_belief_history"):
                history = list(self.lake.get_belief_history(identifier))
            edges_list: List[RelationEdge] = []
            if hasattr(self.lake, "list_edges"):
                edges_list = list(self.lake.list_edges(node_id=identifier, active_only=True))
            self.status_message = f"Read concept '{identifier}' ({len(history)} revisions)"
            return {
                "status": "ok",
                "action": "read",
                "node": node.to_dict() if (node and hasattr(node, "to_dict")) else node,
                "history": [
                    rev.to_dict() if hasattr(rev, "to_dict") else rev for rev in history
                ],
                "edges": [
                    e.to_dict() if hasattr(e, "to_dict") else e for e in edges_list
                ],
            }

        if action_key == "u":
            from context_palace.secrets import sanitize_secret_node_value, scrub_text

            identifier = payload.get("node_id_or_name") or payload.get("canonical_name") or payload.get("node_id")
            if not identifier:
                raise ValueError("Missing 'node_id_or_name' in payload for update action 'u'.")
            new_value = payload.get("new_value", payload.get("value", ""))
            confidence = float(payload.get("confidence", 0.95))
            source_agent_id = payload.get("source_agent_id", "operator_tui")
            provenance_type = payload.get("provenance_type", "operator_crud")
            summary = payload.get("summary")
            pinned = payload.get("pinned")
            timestamp = payload.get("timestamp")
            category = payload.get("category")
            new_canonical_name = payload.get("new_canonical_name")

            if new_canonical_name is not None:
                new_canonical_name = scrub_text(new_canonical_name)
            existing_target = self.lake.get_concept(identifier, include_tombstoned=True) if hasattr(self.lake, "get_concept") else None
            effective_cat = category or (getattr(existing_target, "category", "") if existing_target else "")
            effective_name = new_canonical_name or (getattr(existing_target, "canonical_name", str(identifier)) if existing_target else str(identifier))
            if str(effective_cat).strip().lower() == "secret":
                new_value, sec_summary = sanitize_secret_node_value(effective_name, new_value, summary or "")
                summary = sec_summary
            else:
                new_value = scrub_text(new_value)
                if summary is not None:
                    summary = scrub_text(summary)

            update_kwargs: Dict[str, Any] = {
                "node_id_or_name": identifier,
                "new_value": new_value,
                "confidence": confidence,
                "source_agent_id": source_agent_id,
                "provenance_type": provenance_type,
            }
            if summary is not None:
                update_kwargs["summary"] = summary
            if pinned is not None:
                update_kwargs["pinned"] = bool(pinned)
            if timestamp is not None:
                update_kwargs["timestamp"] = float(timestamp)
            if category is not None:
                update_kwargs["category"] = category
            if new_canonical_name is not None:
                update_kwargs["canonical_name"] = new_canonical_name

            updated = _call_compatible(self.lake.update_concept, **update_kwargs)
            edge_target = (payload.get("edge_target") or "").strip()
            edge_relation = (payload.get("edge_relation") or "related_to").strip() or "related_to"
            edge_obj = None
            if edge_target and hasattr(self.lake, "add_edge"):
                edge_obj = _call_compatible(
                    self.lake.add_edge,
                    source_id=updated.node_id,
                    target_id=edge_target,
                    relation_type=edge_relation,
                    source_agent_id=source_agent_id,
                )
            self.status_message = f"Updated concept '{updated.canonical_name}'"
            return {
                "status": "ok",
                "action": "update",
                "node": updated.to_dict() if hasattr(updated, "to_dict") else updated,
                "edge": edge_obj.to_dict() if (edge_obj and hasattr(edge_obj, "to_dict")) else edge_obj,
            }

        if action_key == "d":
            identifier = payload.get("node_id_or_name") or payload.get("canonical_name") or payload.get("node_id")
            if not identifier:
                raise ValueError("Missing 'node_id_or_name' in payload for delete action 'd'.")
            hard = bool(payload.get("hard", False))
            deleted = _call_compatible(self.lake.delete_concept, identifier, hard=hard)
            self.status_message = f"Deleted concept '{identifier}' (hard={hard})"
            return {
                "status": "ok",
                "action": "delete",
                "deleted": bool(deleted),
                "hard": hard,
            }

        if action_key == "p":
            identifier = payload.get("node_id_or_name") or payload.get("canonical_name") or payload.get("node_id")
            pinned_flag = bool(payload.get("pinned", True))
            pinned_node = None
            if identifier:
                if hasattr(self.lake, "pin_concept"):
                    pinned_node = _call_compatible(self.lake.pin_concept, identifier, pinned=pinned_flag)
                else:
                    existing = self.lake.get_concept(identifier)
                    if existing is not None:
                        pinned_node = _call_compatible(
                            self.lake.update_concept,
                            node_id_or_name=identifier,
                            new_value=existing.active_value,
                            pinned=pinned_flag,
                        )

            capsule_dict = None
            sidecar_path_res = None
            target_agent_id = payload.get("agent_id") or self.selected_agent_id
            query = payload.get("query", "")
            reason = str(payload.get("reason") or "pin_inject")
            sidecar_path = payload.get("sidecar_path")
            write_sidecar = bool(payload.get("write_sidecar", True))

            if self.retriever is not None and target_agent_id:
                session_obj = None
                session_in_lake = False
                if hasattr(self.lake, "get_agent_session"):
                    session_obj = self.lake.get_agent_session(target_agent_id)
                    session_in_lake = session_obj is not None
                if session_obj is None:
                    session_obj = AgentSession(
                        agent_id=target_agent_id,
                        harness_type="antigravity",
                        model_id="gemini-4-argon",
                        max_context_tokens=1_000_000,
                        used_tokens=0,
                    )
                if not sidecar_path and write_sidecar:
                    meta = session_obj.metadata if isinstance(getattr(session_obj, "metadata", None), dict) else {}
                    sidecar_path = meta.get("capsule_sidecar_path") or default_capsule_sidecar_path(target_agent_id)
                capsule = _call_compatible(
                    self.retriever.build_context_capsule,
                    session=session_obj,
                    task_query=query,
                    agent_id=target_agent_id,
                    query=query,
                    as_of=self.as_of,
                )
                if sidecar_path and hasattr(self.retriever, "inject_into_sidecar"):
                    self.retriever.inject_into_sidecar(capsule, sidecar_path)
                    sidecar_path_res = str(sidecar_path)
                capsule_dict = capsule.to_dict() if hasattr(capsule, "to_dict") else capsule
                capsule_md = str(
                    (capsule_dict.get("markdown_payload") if isinstance(capsule_dict, dict) else getattr(capsule, "markdown_payload", ""))
                    or ""
                )
                capsule_tokens = int(
                    (capsule_dict.get("capsule_tokens") if isinstance(capsule_dict, dict) else getattr(capsule, "capsule_tokens", 0))
                    or 0
                )
                queued = bool(
                    session_in_lake
                    and queue_session_capsule_inject(
                        self.lake,
                        target_agent_id,
                        markdown_payload=capsule_md,
                        capsule_tokens=capsule_tokens,
                        sidecar_path=sidecar_path_res,
                        reason=reason,
                        query=query,
                    )
                )
                if isinstance(capsule_dict, dict):
                    self.last_capsule = dict(capsule_dict)
                    self.last_capsule.pop("nodes", None)
                    self.last_capsule.pop("edges", None)
                    self.last_capsule.pop("markdown_payload", None)
                    self.last_capsule["sidecar_path"] = sidecar_path_res
                    self.last_capsule["queued"] = queued

            self.status_message = (
                f"Pinned '{identifier or ''}' & injected capsule ({sidecar_path_res or 'memory'})"
            )
            return {
                "status": "ok",
                "action": "pin_and_inject",
                "node": pinned_node.to_dict() if (pinned_node and hasattr(pinned_node, "to_dict")) else pinned_node,
                "capsule": capsule_dict,
                "sidecar_path": sidecar_path_res,
                "queued": bool(target_agent_id),
            }

        if action_key == "m":
            discovered: List[AgentSession] = []
            if self.registry is not None and hasattr(self.registry, "discover_local_agents"):
                search_dirs = payload.get("search_dirs")
                limit = int(payload.get("limit", 10))
                if search_dirs is None:
                    try:
                        from context_palace.model_registry import ModelContextRegistry, sync_live_agent_sessions

                        if isinstance(self.registry, ModelContextRegistry):
                            discovered = sync_live_agent_sessions(self.lake, self.registry)
                    except Exception:
                        discovered = []
                if not discovered:
                    discovered = list(
                        _call_compatible(
                            self.registry.discover_local_agents,
                            search_dirs=search_dirs,
                            limit=limit,
                        )
                    )
                    if hasattr(self.lake, "upsert_agent_session"):
                        for sess in discovered:
                            self.lake.upsert_agent_session(sess)
                try:
                    from context_palace.summarizer import sync_session_topics_to_lake

                    sync_session_topics_to_lake(self.lake, discovered)
                except Exception:
                    pass
            else:
                discovered = self._fetch_agent_sessions()

            self.status_message = f"Synced {len(discovered)} live open agent window(s)"
            return {
                "status": "ok",
                "action": "refresh_models",
                "sessions": [s.to_dict() if hasattr(s, "to_dict") else s for s in discovered],
            }

        if action_key == "t":
            self.as_of = float(payload["as_of"]) if payload.get("as_of") is not None else None
            snap: Dict[str, Any] = {}
            if hasattr(self.lake, "snapshot"):
                raw_snap = _call_compatible(self.lake.snapshot, as_of=self.as_of)
                if isinstance(raw_snap, dict):
                    snap = {
                        k: [item.to_dict() if hasattr(item, "to_dict") else item for item in v]
                        if isinstance(v, list)
                        else v
                        for k, v in raw_snap.items()
                    }
            mode = f"as_of={self.as_of}" if self.as_of is not None else "LIVE"
            self.status_message = f"Time-travel set to {mode}"
            return {
                "status": "ok",
                "action": "time_travel",
                "as_of": self.as_of,
                "snapshot": snap,
            }

        if action_key in ("k", "theme"):
            requested = payload.get("theme_mode")
            if requested in ("dark", "light"):
                self.theme_mode = str(requested)
            else:
                self.theme_mode = "light" if self.theme_mode == "dark" else "dark"
            self.status_message = f"Theme switched to {self.theme_mode.upper()} mode"
            return {
                "status": "ok",
                "action": "theme",
                "theme_mode": self.theme_mode,
            }

        if action_key == "e":
            sub = (payload.get("op") or "create").lower()
            if sub == "delete":
                edge_id = payload.get("edge_id") or ""
                hard = bool(payload.get("hard", False))
                deleted = _call_compatible(self.lake.delete_edge, edge_id, hard=hard) if hasattr(self.lake, "delete_edge") else False
                self.status_message = f"Deleted edge '{edge_id}'"
                return {"status": "ok", "action": "delete_edge", "deleted": bool(deleted), "edge_id": edge_id}
            src = payload.get("source_id") or ""
            tgt = payload.get("target_id") or ""
            rel = payload.get("relation_type") or "related_to"
            weight = float(payload.get("weight", 1.0))
            edge = _call_compatible(self.lake.add_edge, source_id=src, target_id=tgt, relation_type=rel, weight=weight)
            self.status_message = f"Added edge {src} -[{rel}]-> {tgt}"
            return {
                "status": "ok",
                "action": "add_edge",
                "edge": edge.to_dict() if hasattr(edge, "to_dict") else edge,
            }

        if action_key == "s":
            sub = (payload.get("op") or "upsert").lower()
            agent_id = (payload.get("agent_id") or "").strip()
            if not agent_id:
                raise ValueError("Missing 'agent_id' in payload for session action 's'.")
            if sub == "delete":
                deleted = _call_compatible(self.lake.delete_agent_session, agent_id) if hasattr(self.lake, "delete_agent_session") else False
                if self.selected_agent_id == agent_id:
                    self.selected_agent_id = None
                self.status_message = f"Deleted agent session '{agent_id}'"
                return {"status": "ok", "action": "delete_session", "deleted": bool(deleted), "agent_id": agent_id}
            existing_sess = self.lake.get_agent_session(agent_id) if hasattr(self.lake, "get_agent_session") else None
            existing_meta = (
                dict(existing_sess.metadata)
                if existing_sess is not None and isinstance(existing_sess.metadata, dict)
                else {}
            )
            sess = AgentSession(
                agent_id=agent_id,
                harness_type=str(payload.get("harness_type") or (existing_sess.harness_type if existing_sess else "antigravity")),
                model_id=str(payload.get("model_id") or (existing_sess.model_id if existing_sess else "gemini-4-argon")),
                max_context_tokens=int(payload.get("max_context_tokens") or (existing_sess.max_context_tokens if existing_sess else 1_000_000)),
                used_tokens=int(payload.get("used_tokens") if payload.get("used_tokens") is not None else (existing_sess.used_tokens if existing_sess else 0)),
                transcript_path=existing_sess.transcript_path if existing_sess else None,
                last_processed_turn=existing_sess.last_processed_turn if existing_sess else 0,
                last_byte_offset=existing_sess.last_byte_offset if existing_sess else 0,
                metadata=existing_meta,
            )
            saved = self.lake.upsert_agent_session(sess)
            self.selected_agent_id = agent_id
            self.status_message = f"Saved agent session '{agent_id}'"
            return {
                "status": "ok",
                "action": "upsert_session",
                "session": saved.to_dict() if hasattr(saved, "to_dict") else saved,
            }

        if action_key in ("o", "sort"):
            orders = ("pinned_recent", "recent", "session", "category", "color")
            req_order = (payload.get("order") or "").strip().lower()
            if req_order in orders:
                self.graph_sort_order = req_order
            else:
                idx = orders.index(self.graph_sort_order) if self.graph_sort_order in orders else 0
                self.graph_sort_order = orders[(idx + 1) % len(orders)]
            labels = {
                "pinned_recent": "1. ★ Pinned & Recent",
                "recent": "2. Latest Updated",
                "session": "3. By Session/Agent",
                "category": "4. ▲ By Category Shape",
                "color": "5. ◆ By Color / Kind",
            }
            self.status_message = f"Graph viewing order: {labels.get(self.graph_sort_order, self.graph_sort_order)}"
            return {"status": "ok", "action": "sort", "graph_sort_order": self.graph_sort_order}

        if action_key == "nl":
            from context_palace.summarizer import execute_natural_language_agent_turn

            instruction = str(payload.get("instruction") or payload.get("message") or "").strip()
            default_node = payload.get("default_node_name") or self.selected_node_id
            return execute_natural_language_agent_turn(self, instruction, default_node_name=default_node)

        if action_key == "dnd":
            import re
            from context_palace.secrets import scrub_metadata, scrub_text
            from context_palace.summarizer import get_session_topic_summary, summarize_concept

            op = str(payload.get("op") or "lake_to_window").strip().lower()
            if op == "lake_to_window":
                node_ref = str(payload.get("node_id_or_name") or "").strip()
                agent_id = str(payload.get("agent_id") or self.selected_agent_id or "").strip()
                if not node_ref or not agent_id:
                    raise ValueError("Drag & Drop requires both a concept node and a target agent window.")
                node = self.lake.get_concept(node_ref, include_tombstoned=True)
                if node is None:
                    raise KeyError(f"Concept {node_ref!r} not found in Centralized SQLite Lake.")
                sess = self.lake.get_agent_session(agent_id) if hasattr(self.lake, "get_agent_session") else None
                if sess is None:
                    raise KeyError(f"Agent window {agent_id!r} not found.")
                if not isinstance(sess.metadata, dict):
                    sess.metadata = {}
                injected: List[str] = list(sess.metadata.get("injected_concepts") or [])
                if node.canonical_name in injected:
                    injected.remove(node.canonical_name)
                injected.insert(0, node.canonical_name)
                sess.metadata["injected_concepts"] = injected
                fidelity = "summary" if str(payload.get("fidelity") or "full").strip().lower() == "summary" else "full"
                fid_map = dict(sess.metadata.get("injected_fidelity") or {})
                if fidelity == "summary":
                    fid_map[node.canonical_name] = "summary"
                else:  # a full drop (re)upgrades the block to full fidelity
                    fid_map.pop(node.canonical_name, None)
                sess.metadata["injected_fidelity"] = fid_map
                if not node.pinned:
                    # The "p" call below pins the concept lake-wide as a side effect of injecting; remember
                    # that, so compact_window can tell injection-pins from pins the user chose.
                    auto = list(sess.metadata.get("injection_auto_pinned") or [])
                    if node.canonical_name not in auto:
                        auto.append(node.canonical_name)
                    sess.metadata["injection_auto_pinned"] = auto
                sess.metadata = scrub_metadata(sess.metadata)
                self.lake.upsert_agent_session(sess)
                c_info = summarize_concept(node.canonical_name, node.active_value, node.summary, node.category)
                short_topic = scrub_text(c_info["short_topic"])
                sidecar_path = default_capsule_sidecar_path(agent_id)
                cap_res = self.execute_key_action(
                    "p",
                    {
                        "node_id_or_name": node.canonical_name,
                        "agent_id": agent_id,
                        "query": f"{short_topic} {node.canonical_name}",
                        "sidecar_path": sidecar_path,
                        "reason": "lake_to_window",
                    },
                )
                self.selected_node_id = node.canonical_name
                self.selected_agent_id = agent_id
                self.status_message = (
                    f"Dropped SQLite Context '{short_topic}' ({node.canonical_name}) ──► Window '{agent_id}'"
                )
                return {
                    "status": "ok",
                    "action": "dnd_lake_to_window",
                    "node": node.canonical_name,
                    "short_topic": short_topic,
                    "agent_id": agent_id,
                    "injected_concepts": injected,
                    "fidelity": fidelity,
                    "capsule": cap_res.get("capsule"),
                }

            if op == "window_to_lake":
                agent_id = str(payload.get("agent_id") or self.selected_agent_id or "").strip()
                if not agent_id:
                    raise ValueError("Drag & Drop requires a source agent window.")
                sess = self.lake.get_agent_session(agent_id) if hasattr(self.lake, "get_agent_session") else None
                if sess is None:
                    raise KeyError(f"Agent window {agent_id!r} not found.")
                short_topic, detail = get_session_topic_summary(sess)
                slug_words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", short_topic)[:4]]
                canonical_name = "_".join(slug_words) if slug_words else f"window_{agent_id.replace('-', '_')}"
                val_text = detail or short_topic
                sum_text = f"[{agent_id}] {short_topic}: {val_text}"
                node = self.lake.create_concept(
                    canonical_name=canonical_name,
                    category="architecture",
                    value=val_text,
                    summary=sum_text,
                    confidence=0.96,
                    pinned=True,
                    source_agent_id=agent_id,
                    provenance_type="user_explicit",
                )
                if not isinstance(sess.metadata, dict):
                    sess.metadata = {}
                injected = list(sess.metadata.get("injected_concepts") or [])
                if node.canonical_name not in injected:
                    injected.insert(0, node.canonical_name)
                sess.metadata["injected_concepts"] = injected
                self.lake.upsert_agent_session(sess)
                self.selected_node_id = node.canonical_name
                self.selected_agent_id = agent_id
                self.status_message = (
                    f"Dropped Window '{agent_id}' ('{short_topic}') ──► Centralized SQLite Lake ({node.canonical_name})"
                )
                return {
                    "status": "ok",
                    "action": "dnd_window_to_lake",
                    "agent_id": agent_id,
                    "node": node.canonical_name,
                    "short_topic": short_topic,
                }

            if op == "window_to_window":
                src_agent = str(payload.get("source_agent_id") or "").strip()
                dst_agent = str(payload.get("target_agent_id") or "").strip()
                if not src_agent or not dst_agent:
                    raise ValueError("Window-to-Window Drag & Drop requires source and target windows.")
                res_lake = self.execute_key_action("dnd", {"op": "window_to_lake", "agent_id": src_agent})
                created_cname = res_lake["node"]
                res_win = self.execute_key_action(
                    "dnd",
                    {"op": "lake_to_window", "node_id_or_name": created_cname, "agent_id": dst_agent},
                )
                self.status_message = (
                    f"Dragged Context '{res_lake['short_topic']}' from Window '{src_agent}' ──► Window '{dst_agent}'"
                )
                return {
                    "status": "ok",
                    "action": "dnd_window_to_window",
                    "source_agent_id": src_agent,
                    "target_agent_id": dst_agent,
                    "node": created_cname,
                    "short_topic": res_lake["short_topic"],
                    "capsule": res_win.get("capsule"),
                }

            if op == "remove_from_window":
                node_ref = str(payload.get("node_id_or_name") or "").strip()
                agent_id = str(payload.get("agent_id") or "").strip()
                sess = self.lake.get_agent_session(agent_id) if hasattr(self.lake, "get_agent_session") else None
                if sess is not None and isinstance(sess.metadata, dict):
                    injected = [c for c in (sess.metadata.get("injected_concepts") or []) if c != node_ref]
                    sess.metadata["injected_concepts"] = injected
                    if isinstance(sess.metadata.get("injected_fidelity"), dict):
                        sess.metadata["injected_fidelity"].pop(node_ref, None)
                    auto_pinned = list(sess.metadata.get("injection_auto_pinned") or [])
                    if node_ref in auto_pinned:
                        sess.metadata["injection_auto_pinned"] = [c for c in auto_pinned if c != node_ref]
                        held_elsewhere = False
                        if hasattr(self.lake, "list_agent_sessions"):
                            for other in self.lake.list_agent_sessions():
                                if other.agent_id != agent_id and isinstance(other.metadata, dict):
                                    if node_ref in (other.metadata.get("injected_concepts") or []):
                                        held_elsewhere = True
                                        break
                        if not held_elsewhere and hasattr(self.lake, "pin_concept"):
                            try:
                                self.lake.pin_concept(node_ref, pinned=False)
                            except Exception:
                                pass
                    self.lake.upsert_agent_session(sess)
                    try:
                        self.execute_key_action(
                            "p",
                            {
                                "agent_id": agent_id,
                                "query": "remove_from_window",
                                "sidecar_path": default_capsule_sidecar_path(agent_id),
                                "reason": "remove_from_window",
                            },
                        )
                    except Exception:
                        pass
                self.status_message = f"Removed '{node_ref}' from Window '{agent_id}' context capsule"
                return {
                    "status": "ok",
                    "action": "dnd_remove_from_window",
                    "node": node_ref,
                    "agent_id": agent_id,
                }

            if op in ("compact_window", "undo_compaction"):
                # NOTE: this compacts the window's injected *context capsule* (blocks we pushed into it).
                # It does NOT touch the agent's live transcript; AgentSession.used_tokens is unchanged.
                import time as _time
                from context_palace.blocks import estimate_tokens

                agent_id = str(payload.get("agent_id") or self.selected_agent_id or "").strip()
                sess = self.lake.get_agent_session(agent_id) if agent_id and hasattr(self.lake, "get_agent_session") else None
                if sess is None:
                    raise KeyError(f"Agent window {agent_id!r} not found.")
                if not isinstance(sess.metadata, dict):
                    sess.metadata = {}

                def _set_tokens(names: List[str]) -> int:
                    total = 0
                    for nm in names:
                        nd = self.lake.get_concept(nm)
                        if nd is not None:
                            total += estimate_tokens(
                                " ".join(x for x in (nd.canonical_name, nd.active_value, getattr(nd, "summary", "")) if x)
                            )
                    return total

                if op == "undo_compaction":
                    undo = sess.metadata.get("compaction_undo")
                    if not isinstance(undo, dict):
                        raise ValueError(f"Nothing to undo for window {agent_id!r}.")
                    tokens_before = _set_tokens(list(sess.metadata.get("injected_concepts") or []))
                    sess.metadata["injected_concepts"] = list(undo.get("previous_injected") or [])
                    repin_names = list(undo.get("unpinned_on_compact") or [])
                    sess.metadata.pop("compaction_undo", None)
                    self.lake.upsert_agent_session(sess)
                    for rnm in repin_names:
                        if hasattr(self.lake, "pin_concept"):
                            try:
                                self.lake.pin_concept(rnm, pinned=True)
                            except Exception:
                                pass
                    self.lake.delete_concept(str(undo.get("capsule") or ""))  # soft delete (tombstone)
                    tokens_after = _set_tokens(sess.metadata["injected_concepts"])
                    try:
                        self.execute_key_action(
                            "p",
                            {
                                "agent_id": agent_id,
                                "query": "undo compaction",
                                "sidecar_path": default_capsule_sidecar_path(agent_id),
                                "reason": "undo_compaction",
                            },
                        )
                    except Exception:
                        pass
                    self.status_message = f"Undid compaction in Window '{agent_id}' (capsule '{undo.get('capsule')}' tombstoned)"
                    return {
                        "status": "ok",
                        "action": "dnd_undo_compaction",
                        "agent_id": agent_id,
                        "capsule": undo.get("capsule"),
                        "injected_concepts": sess.metadata["injected_concepts"],
                        "tokens_before": tokens_before,
                        "tokens_after": tokens_after,
                    }

                injected = list(sess.metadata.get("injected_concepts") or [])
                auto_pinned = set(sess.metadata.get("injection_auto_pinned") or [])  # pinned only by injecting
                pinned_names: List[str] = []
                fuse_nodes: List[Any] = []
                for nm in injected:
                    nd = self.lake.get_concept(nm)
                    if nd is None:
                        continue
                    if nd.pinned and nd.canonical_name not in auto_pinned:
                        pinned_names.append(nd.canonical_name)
                    else:
                        fuse_nodes.append(nd)
                if len(fuse_nodes) < 2:
                    raise ValueError(
                        f"Window {agent_id!r} needs at least 2 non-pinned injected blocks to compact "
                        f"(has {len(fuse_nodes)})."
                    )
                tokens_before = _set_tokens(injected)
                parts = []
                for nd in fuse_nodes:
                    info = summarize_concept(nd.canonical_name, nd.active_value, nd.summary, nd.category)
                    parts.append(f"{nd.canonical_name}: {info['short_topic']}")
                value = f"Compacted context capsule ({len(fuse_nodes)} blocks): " + "; ".join(parts)
                stamp = _time.strftime("%Y%m%d_%H%M%S")
                cname = f"capsule_{re.sub(r'[^A-Za-z0-9]+', '_', agent_id).strip('_')}_{stamp}"
                capsule = self.lake.create_concept(
                    canonical_name=cname,
                    category="architecture",
                    value=value,
                    summary=f"[{agent_id}] fused {len(fuse_nodes)} injected blocks",
                    confidence=0.9,
                    pinned=False,
                    source_agent_id=agent_id,
                    provenance_type="user_explicit",
                )
                new_injected = [*pinned_names, capsule.canonical_name]
                held_elsewhere: set[str] = set()
                if hasattr(self.lake, "list_agent_sessions"):
                    for other in self.lake.list_agent_sessions():
                        if other.agent_id != agent_id and isinstance(other.metadata, dict):
                            held_elsewhere.update(str(x) for x in (other.metadata.get("injected_concepts") or []))
                unpinned_on_compact: List[str] = []
                for nd in fuse_nodes:
                    if nd.pinned and nd.canonical_name in auto_pinned and nd.canonical_name not in held_elsewhere:
                        if hasattr(self.lake, "pin_concept"):
                            try:
                                self.lake.pin_concept(nd.canonical_name, pinned=False)
                                unpinned_on_compact.append(nd.canonical_name)
                            except Exception:
                                pass
                sess.metadata["compaction_undo"] = {
                    "previous_injected": injected,
                    "capsule": capsule.canonical_name,
                    "fused": [n.canonical_name for n in fuse_nodes],
                    "unpinned_on_compact": unpinned_on_compact,
                    "at": _time.time(),
                }
                sess.metadata["injected_concepts"] = new_injected
                # the sidecar refresh below pins the capsule like any injection; mark it so it can be re-fused
                sess.metadata["injection_auto_pinned"] = [*auto_pinned, capsule.canonical_name]
                self.lake.upsert_agent_session(sess)
                tokens_after = _set_tokens(new_injected)
                sidecar_out = default_capsule_sidecar_path(agent_id)
                try:
                    self.execute_key_action(
                        "p",
                        {
                            "node_id_or_name": capsule.canonical_name,
                            "agent_id": agent_id,
                            "query": capsule.canonical_name,
                            "sidecar_path": sidecar_out,
                            "reason": "compact_window",
                        },
                    )
                except Exception:
                    pass  # sidecar refresh is best-effort; metadata is the source of truth
                self.status_message = (
                    f"Compacted {len(fuse_nodes)} blocks in Window '{agent_id}' -> {capsule.canonical_name} "
                    f"(~{tokens_before} -> ~{tokens_after} tok; queued for next turn)"
                )
                return {
                    "status": "ok",
                    "action": "dnd_compact_window",
                    "agent_id": agent_id,
                    "capsule": capsule.canonical_name,
                    "fused": [n.canonical_name for n in fuse_nodes],
                    "fused_count": len(fuse_nodes),
                    "pinned_kept": pinned_names,
                    "injected_concepts": new_injected,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "sidecar_path": sidecar_out,
                }

        if action_key == "compact":
            agent_id = str(payload.get("agent_id") or self.selected_agent_id or "").strip()
            if not agent_id:
                raise ValueError("Missing 'agent_id' in payload for compact action.")
            query = str(payload.get("query") or "context compaction")
            sidecar_out = str(payload.get("sidecar_path") or default_capsule_sidecar_path(agent_id))
            dispatch = bool(payload.get("dispatch", False))
            force_dispatch = bool(payload.get("force_dispatch", False))
            dry_run = bool(payload.get("dry_run", False))

            sess = self.lake.get_agent_session(agent_id) if hasattr(self.lake, "get_agent_session") else None
            res_dict: Optional[Dict[str, Any]] = None
            if sess is not None and isinstance(sess.metadata, dict):
                injected = list(sess.metadata.get("injected_concepts") or [])
                auto_pinned = set(sess.metadata.get("injection_auto_pinned") or [])
                fusible = sum(
                    1
                    for nm in injected
                    for nd in (self.lake.get_concept(nm),)
                    if nd is not None and (not nd.pinned or nd.canonical_name in auto_pinned)
                )
                if fusible >= 2:
                    comp_res = self.execute_key_action("dnd", {"op": "compact_window", "agent_id": agent_id})
                    res_dict = {
                        **comp_res,
                        "action": "compact_and_inject",
                        "queued": True,
                    }

            if res_dict is None:
                cap_res = self.execute_key_action(
                    "p",
                    {
                        "agent_id": agent_id,
                        "query": query,
                        "sidecar_path": sidecar_out,
                        "reason": "compact_inject",
                    },
                )
                self.status_message = f"Injected compact capsule for '{agent_id}' -> {cap_res.get('sidecar_path') or sidecar_out}"
                res_dict = {
                    "status": "ok",
                    "action": "compact_and_inject",
                    "agent_id": agent_id,
                    "fused_count": 0,
                    "capsule": cap_res.get("capsule"),
                    "sidecar_path": cap_res.get("sidecar_path") or sidecar_out,
                    "queued": True,
                }

            if dispatch:
                if sess is not None:
                    dispatch_fn = (
                        dispatch_terminal_compact
                        if dispatch_terminal_compact is not _ORIG_DISPATCH_TERMINAL_COMPACT
                        else _terminal_dispatch.dispatch_terminal_compact
                    )
                    dispatch_res = dispatch_fn(
                        sess,
                        force=force_dispatch,
                        dry_run=dry_run,
                        self_tty=_detect_caller_tty(),
                        self_pid=os.getpid(),
                    )
                else:
                    dispatch_res = {
                        "status": "skipped",
                        "dispatched": False,
                        "backend": "none",
                        "target": "",
                        "command": "/compact",
                        "reason": "session_not_found",
                        "detail": f"Agent session {agent_id!r} not found in lake; capsule queued only.",
                    }
                res_dict["dispatch"] = dispatch_res
                self.status_message = f"{self.status_message}; {_format_dispatch_note(dispatch_res)}"

            return res_dict

        raise ValueError(f"Unsupported key action: {key!r}")

    def run_interactive(self) -> None:
        """
        Render the dashboard and run a terminal command loop.
        """
        while True:
            print(self.render_dashboard())
            try:
                raw = input("context-palace [c/r/u/d/l/a/p/m/t/q]> ").strip()
            except EOFError:
                break
            if not raw or raw.lower() == "q":
                break
            try:
                res = self.handle_command(raw)
                if raw.lower().startswith("a") or raw.lower().startswith("chat"):
                    print(f"Palace: {res.get('answer', '')}")
            except Exception as exc:
                self.status_message = f"Error: {exc}"
