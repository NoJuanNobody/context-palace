"""
Command-Line Interface (CLI) for Context Palace.
Supports TUI dashboard, local agent transcript & model context window discovery,
CRUD operations on the Federated Context Lake, adaptive Context Capsule injection,
bitemporal time-travel snapshots, and MCP stdio server mode.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from context_palace.models import (
    AgentSession,
    BeliefRevision,
    ConceptNode,
    ConflictResolutionEvent,
    ContextCapsule,
    ModelWindowSpec,
    RelationEdge,
    compute_text_embedding,
    estimate_tokens,
)
from context_palace.secrets import (
    check_secret_block,
    exec_with_secret_blocks,
    format_secret_block_line,
    list_secret_blocks,
    register_secret_block,
    sanitize_secret_node_value,
    scrub_metadata,
    scrub_text,
)
from context_palace.tui import MemoryPalaceTUI, _call_compatible, _synthesize_chat_turn

# Optional imports from inventory and conversation with graceful fallback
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


class _FallbackInventoryExporter:
    """Fallback inventory exporter when inventory.py is not yet merged."""

    def __init__(self, lake: Any, registry: Optional[Any] = None) -> None:
        self.lake = lake
        self.registry = registry

    def export_inventory(
        self,
        active_only: bool = False,
        agent_id: Optional[str] = None,
        concept_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        include_tombstoned = not active_only
        nodes = (
            self.lake.list_concepts(include_tombstoned=include_tombstoned)
            if hasattr(self.lake, "list_concepts")
            else []
        )
        if concept_type:
            nodes = [n for n in nodes if getattr(n, "category", "") == concept_type]
        if agent_id:
            nodes = [n for n in nodes if getattr(n, "source_agent_id", "") == agent_id]

        edges = (
            self.lake.list_edges(active_only=active_only)
            if hasattr(self.lake, "list_edges")
            else []
        )
        if agent_id:
            edges = [e for e in edges if getattr(e, "source_agent_id", "") == agent_id]

        sessions = (
            self.lake.list_agent_sessions()
            if hasattr(self.lake, "list_agent_sessions")
            else []
        )
        if agent_id:
            sessions = [s for s in sessions if getattr(s, "agent_id", "") == agent_id]

        watermarks = [
            {
                "agent_id": s.agent_id,
                "last_byte_offset": s.last_byte_offset,
                "last_processed_turn": s.last_processed_turn,
                "transcript_path": s.transcript_path,
                "updated_at": s.updated_at,
            }
            for s in sessions
        ]

        models = [
            {
                "model_id": s.model_id,
                "harness_type": s.harness_type,
                "max_context_tokens": s.max_context_tokens,
                "used_tokens": s.used_tokens,
            }
            for s in sessions
        ]

        return {
            "memory_nodes": [n.to_dict() if hasattr(n, "to_dict") else n for n in nodes],
            "memory_edges": [e.to_dict() if hasattr(e, "to_dict") else e for e in edges],
            "agent_sessions": [s.to_dict() if hasattr(s, "to_dict") else s for s in sessions],
            "extraction_watermarks": watermarks,
            "model_registry": models,
            "counts": {
                "memory_nodes": len(nodes),
                "memory_edges": len(edges),
                "agent_sessions": len(sessions),
                "extraction_watermarks": len(watermarks),
                "model_registry": len(models),
            },
        }


def _fallback_render_list_all_report(inventory: Dict[str, Any], fmt: str = "rich") -> str:
    if fmt == "json":
        return json.dumps(inventory, indent=2)

    if fmt == "markdown":
        lines = [
            "# Context Palace Complete Lake Inventory",
            "",
            f"**Total Records:** {inventory['counts']['memory_nodes']} nodes, "
            f"{inventory['counts']['memory_edges']} edges, "
            f"{inventory['counts']['agent_sessions']} sessions, "
            f"{inventory['counts']['extraction_watermarks']} watermarks",
            "",
            "## 1. Concept Nodes (`memory_nodes`)",
            "| Node ID | Canonical Name | Category | Active Value | Confidence | Pinned | Agent |",
            "|---|---|---|---|---|---|---|",
        ]
        for n in inventory.get("memory_nodes", []):
            lines.append(
                f"| {n.get('node_id', '')} | {n.get('canonical_name', '')} | {n.get('category', '')} | "
                f"{str(n.get('active_value', ''))[:40]} | {n.get('confidence', '')} | {n.get('pinned', '')} | {n.get('source_agent_id', '')} |"
            )
        lines.extend([
            "",
            "## 2. Relation Edges (`memory_edges`)",
            "| Edge ID | Source ID | Target ID | Relation Type | Weight | Agent |",
            "|---|---|---|---|---|---|",
        ])
        for e in inventory.get("memory_edges", []):
            lines.append(
                f"| {e.get('edge_id', '')} | {e.get('source_id', '')} | {e.get('target_id', '')} | "
                f"{e.get('relation_type', '')} | {e.get('weight', '')} | {e.get('source_agent_id', '')} |"
            )
        lines.extend([
            "",
            "## 3. Agent Sessions (`agent_sessions`)",
            "| Agent ID | Harness | Model | Used Tokens | Max Tokens |",
            "|---|---|---|---|---|",
        ])
        for s in inventory.get("agent_sessions", []):
            lines.append(
                f"| {s.get('agent_id', '')} | {s.get('harness_type', '')} | {s.get('model_id', '')} | "
                f"{s.get('used_tokens', 0):,} | {s.get('max_context_tokens', 0):,} |"
            )
        lines.extend([
            "",
            "## 4. Extraction Watermarks (`extraction_watermarks`)",
            "| Agent ID | Offset (Bytes) | Processed Turn | Transcript Path |",
            "|---|---|---|---|",
        ])
        for w in inventory.get("extraction_watermarks", []):
            lines.append(
                f"| {w.get('agent_id', '')} | {w.get('last_byte_offset', 0):,} | {w.get('last_processed_turn', 0)} | "
                f"{w.get('transcript_path', '-')} |"
            )
        lines.extend([
            "",
            "## 5. Model Registry (`model_registry`)",
            "| Model ID | Max Context Tokens | Harness |",
            "|---|---|---|",
        ])
        for m in inventory.get("model_registry", []):
            lines.append(f"| {m.get('model_id', '')} | {m.get('max_context_tokens', 0):,} | {m.get('harness_type', '-')} |")
        return "\n".join(lines)

    # Format: rich / ASCII
    lines = [
        "================================================================================",
        "CONTEXT PALACE — FULL UNTRUNCATED LAKE INVENTORY (5 TABLES)",
        "================================================================================",
        f"Inventory Counts: {inventory['counts']['memory_nodes']} nodes, "
        f"{inventory['counts']['memory_edges']} edges, "
        f"{inventory['counts']['agent_sessions']} sessions, "
        f"{inventory['counts']['extraction_watermarks']} watermarks, "
        f"{inventory['counts']['model_registry']} models",
        "",
        "--- [Table 1: Memory Nodes / Concepts] ---",
    ]
    for n in inventory.get("memory_nodes", []):
        pin = "[PINNED]" if n.get("pinned") else ""
        lines.append(
            f"• {n.get('canonical_name')} [{str(n.get('node_id'))[:8]}] ({n.get('category')}, conf={float(n.get('confidence', 0.9)):.2f}) {pin}: "
            f"{n.get('active_value')}"
        )
    if not inventory.get("memory_nodes"):
        lines.append("  (0 concept nodes)")

    lines.extend(["", "--- [Table 2: Relation Edges] ---"])
    for e in inventory.get("memory_edges", []):
        lines.append(
            f"• {e.get('source_id')} ──[{e.get('relation_type')}]──► {e.get('target_id')} "
            f"(weight={float(e.get('weight', 1.0)):.2f}, via {e.get('source_agent_id')})"
        )
    if not inventory.get("memory_edges"):
        lines.append("  (0 relation edges)")

    lines.extend(["", "--- [Table 3: Agent Sessions] ---"])
    for s in inventory.get("agent_sessions", []):
        meta = s.get("metadata") if isinstance(s.get("metadata"), dict) else {}
        loc = ":".join(x for x in (meta.get("host_short") or meta.get("host"), meta.get("tty")) if x)
        title = meta.get("title") or meta.get("project") or ""
        badge = f" [{title} @{loc}]" if (title and loc) else (f" [@{loc}]" if loc else (f" [{title}]" if title else ""))
        lines.append(
            f"• {s.get('agent_id')}{badge} ({s.get('harness_type')} / {meta.get('model_label') or s.get('model_id')}): "
            f"{s.get('used_tokens', 0):,} / {s.get('max_context_tokens', 0):,} tokens"
        )
    if not inventory.get("agent_sessions"):
        lines.append("  (0 agent sessions)")

    lines.extend(["", "--- [Table 4: Extraction Watermarks] ---"])
    for w in inventory.get("extraction_watermarks", []):
        lines.append(
            f"• {w.get('agent_id')}: offset={w.get('last_byte_offset', 0):,} bytes, turn={w.get('last_processed_turn', 0)}"
        )
    if not inventory.get("extraction_watermarks"):
        lines.append("  (0 extraction watermarks)")

    lines.extend(["", "--- [Table 5: Model Registry] ---"])
    for m in inventory.get("model_registry", []):
        lines.append(f"• {m.get('model_id')}: max_tokens={m.get('max_context_tokens', 0):,}")
    if not inventory.get("model_registry"):
        lines.append("  (0 models registered)")

    lines.append("================================================================================")
    return "\n".join(lines)


class _FallbackSQLiteContextLake:
    """
    Lightweight SQLite-backed fallback ContextLake used only when running inside an
    isolated worktree where `context_palace.lake` has not yet been merged.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(
            str(Path(db_path).expanduser()) if db_path != ":memory:" else ":memory:"
        )
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS agent_sessions (
                agent_id TEXT PRIMARY KEY,
                harness_type TEXT,
                model_id TEXT,
                max_context_tokens INTEGER,
                used_tokens INTEGER,
                transcript_path TEXT,
                last_processed_turn INTEGER,
                last_byte_offset INTEGER,
                updated_at REAL,
                metadata_json TEXT
            );
            CREATE TABLE IF NOT EXISTS concept_nodes (
                node_id TEXT PRIMARY KEY,
                canonical_name TEXT UNIQUE,
                category TEXT,
                active_value TEXT,
                summary TEXT,
                confidence REAL,
                pinned INTEGER,
                embedding_json TEXT,
                source_agent_id TEXT,
                created_at REAL,
                updated_at REAL,
                tombstoned INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS belief_revisions (
                revision_id TEXT PRIMARY KEY,
                node_id TEXT,
                value TEXT,
                confidence REAL,
                source_agent_id TEXT,
                provenance_type TEXT,
                turn_id INTEGER,
                valid_from REAL,
                valid_to REAL,
                superseded_by TEXT
            );
            CREATE TABLE IF NOT EXISTS relation_edges (
                edge_id TEXT PRIMARY KEY,
                source_id TEXT,
                target_id TEXT,
                relation_type TEXT,
                weight REAL,
                source_agent_id TEXT,
                valid_from REAL,
                valid_to REAL
            );
            CREATE TABLE IF NOT EXISTS conflict_events (
                event_id TEXT PRIMARY KEY,
                node_id TEXT,
                winning_revision_id TEXT,
                losing_revision_id TEXT,
                winning_agent_id TEXT,
                losing_agent_id TEXT,
                winning_score REAL,
                losing_score REAL,
                reason TEXT,
                resolved_at REAL
            );
            """
        )
        self.conn.commit()

    def upsert_agent_session(self, session: AgentSession) -> AgentSession:
        now = session.updated_at or time.time()
        session.updated_at = now
        session.metadata = scrub_metadata(session.metadata or {})
        self.conn.execute(
            """
            INSERT INTO agent_sessions (
                agent_id, harness_type, model_id, max_context_tokens, used_tokens,
                transcript_path, last_processed_turn, last_byte_offset, updated_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(agent_id) DO UPDATE SET
                harness_type=excluded.harness_type,
                model_id=excluded.model_id,
                max_context_tokens=excluded.max_context_tokens,
                used_tokens=excluded.used_tokens,
                transcript_path=excluded.transcript_path,
                last_processed_turn=excluded.last_processed_turn,
                last_byte_offset=excluded.last_byte_offset,
                updated_at=excluded.updated_at,
                metadata_json=excluded.metadata_json
            """,
            (
                session.agent_id,
                session.harness_type,
                session.model_id,
                session.max_context_tokens,
                session.used_tokens,
                session.transcript_path,
                session.last_processed_turn,
                session.last_byte_offset,
                session.updated_at,
                json.dumps(session.metadata or {}),
            ),
        )
        self.conn.commit()
        return session

    def get_agent_session(self, agent_id: str) -> Optional[AgentSession]:
        row = self.conn.execute(
            "SELECT * FROM agent_sessions WHERE agent_id = ?", (agent_id,)
        ).fetchone()
        if not row:
            return None
        return AgentSession(
            agent_id=row["agent_id"],
            harness_type=row["harness_type"],
            model_id=row["model_id"],
            max_context_tokens=int(row["max_context_tokens"]),
            used_tokens=int(row["used_tokens"]),
            transcript_path=row["transcript_path"],
            last_processed_turn=int(row["last_processed_turn"]),
            last_byte_offset=int(row["last_byte_offset"]),
            updated_at=float(row["updated_at"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def list_agent_sessions(self) -> List[AgentSession]:
        rows = self.conn.execute(
            "SELECT * FROM agent_sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [
            AgentSession(
                agent_id=row["agent_id"],
                harness_type=row["harness_type"],
                model_id=row["model_id"],
                max_context_tokens=int(row["max_context_tokens"]),
                used_tokens=int(row["used_tokens"]),
                transcript_path=row["transcript_path"],
                last_processed_turn=int(row["last_processed_turn"]),
                last_byte_offset=int(row["last_byte_offset"]),
                updated_at=float(row["updated_at"]),
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            for row in rows
        ]

    def _row_to_node(self, row: sqlite3.Row) -> ConceptNode:
        return ConceptNode(
            node_id=row["node_id"],
            canonical_name=row["canonical_name"],
            category=row["category"],
            active_value=row["active_value"],
            summary=row["summary"] or "",
            confidence=float(row["confidence"]),
            pinned=bool(row["pinned"]),
            embedding=json.loads(row["embedding_json"] or "[]"),
            source_agent_id=row["source_agent_id"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            tombstoned=bool(row["tombstoned"]),
        )

    def create_concept(
        self,
        canonical_name: str,
        category: str,
        value: str,
        summary: str = "",
        confidence: float = 0.9,
        source_agent_id: str = "system",
        provenance_type: str = "operator_crud",
        pinned: bool = False,
        turn_id: int = 0,
        timestamp: Optional[float] = None,
    ) -> ConceptNode:
        ts = float(timestamp) if timestamp is not None else time.time()
        canonical_name = scrub_text(canonical_name.strip())
        category = (category or "").strip() or "entity"
        if category.lower() == "secret":
            category = "secret"
            value, summary = sanitize_secret_node_value(canonical_name, value, summary)
        else:
            value = scrub_text(value)
            summary = scrub_text(summary)
        existing = self.get_concept(canonical_name, include_tombstoned=True)
        if existing is not None:
            return self.update_concept(
                canonical_name,
                new_value=value,
                summary=summary or existing.summary,
                confidence=confidence,
                source_agent_id=source_agent_id,
                provenance_type=provenance_type,
                pinned=pinned,
                turn_id=turn_id,
                timestamp=ts,
            )
        node_id = f"node_{uuid.uuid4().hex[:10]}"
        emb = compute_text_embedding(f"{canonical_name} {category} {value} {summary}")
        self.conn.execute(
            """
            INSERT INTO concept_nodes (
                node_id, canonical_name, category, active_value, summary,
                confidence, pinned, embedding_json, source_agent_id, created_at, updated_at, tombstoned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                node_id,
                canonical_name,
                category,
                value,
                summary,
                confidence,
                1 if pinned else 0,
                json.dumps(emb),
                source_agent_id,
                ts,
                ts,
            ),
        )
        rev_id = f"rev_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            """
            INSERT INTO belief_revisions (
                revision_id, node_id, value, confidence, source_agent_id,
                provenance_type, turn_id, valid_from, valid_to, superseded_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                rev_id,
                node_id,
                value,
                confidence,
                source_agent_id,
                provenance_type,
                turn_id,
                ts,
            ),
        )
        self.conn.commit()
        return self.get_concept(node_id, include_tombstoned=True)  # type: ignore[return-value]

    def get_concept(
        self, node_id_or_name: str, include_tombstoned: bool = False
    ) -> Optional[ConceptNode]:
        clause = "" if include_tombstoned else "AND tombstoned = 0"
        row = self.conn.execute(
            f"SELECT * FROM concept_nodes WHERE (node_id = ? OR canonical_name = ?) {clause}",
            (node_id_or_name, node_id_or_name),
        ).fetchone()
        return self._row_to_node(row) if row else None

    def list_concepts(
        self,
        category: Optional[str] = None,
        pinned_only: bool = False,
        include_tombstoned: bool = False,
    ) -> List[ConceptNode]:
        conds = []
        params: List[Any] = []
        if not include_tombstoned:
            conds.append("tombstoned = 0")
        if category:
            conds.append("category = ?")
            params.append(category)
        if pinned_only:
            conds.append("pinned = 1")
        where_sql = f"WHERE {' AND '.join(conds)}" if conds else ""
        rows = self.conn.execute(
            f"SELECT * FROM concept_nodes {where_sql} ORDER BY pinned DESC, updated_at DESC",
            params,
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def update_concept(
        self,
        node_id_or_name: str,
        new_value: str,
        summary: Optional[str] = None,
        confidence: float = 0.9,
        source_agent_id: str = "system",
        provenance_type: str = "operator_crud",
        pinned: Optional[bool] = None,
        turn_id: int = 0,
        timestamp: Optional[float] = None,
    ) -> ConceptNode:
        node = self.get_concept(node_id_or_name, include_tombstoned=True)
        if node is None:
            raise KeyError(f"Concept {node_id_or_name!r} not found")
        if (node.category or "").strip().lower() == "secret":
            new_value, sec_sum = sanitize_secret_node_value(node.canonical_name, new_value, summary or "")
            summary = sec_sum
        else:
            new_value = scrub_text(new_value)
            if summary is not None:
                summary = scrub_text(summary)
        ts = float(timestamp) if timestamp is not None else time.time()
        new_rev_id = f"rev_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            """
            UPDATE belief_revisions
            SET valid_to = ?, superseded_by = ?
            WHERE node_id = ? AND valid_to IS NULL
            """,
            (ts, new_rev_id, node.node_id),
        )
        self.conn.execute(
            """
            INSERT INTO belief_revisions (
                revision_id, node_id, value, confidence, source_agent_id,
                provenance_type, turn_id, valid_from, valid_to, superseded_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                new_rev_id,
                node.node_id,
                new_value,
                confidence,
                source_agent_id,
                provenance_type,
                turn_id,
                ts,
            ),
        )
        updated_summary = summary if summary is not None else node.summary
        updated_pinned = node.pinned if pinned is None else bool(pinned)
        emb = compute_text_embedding(
            f"{node.canonical_name} {node.category} {new_value} {updated_summary}"
        )
        self.conn.execute(
            """
            UPDATE concept_nodes
            SET active_value = ?, summary = ?, confidence = ?, pinned = ?,
                embedding_json = ?, source_agent_id = ?, updated_at = ?, tombstoned = 0
            WHERE node_id = ?
            """,
            (
                new_value,
                updated_summary,
                confidence,
                1 if updated_pinned else 0,
                json.dumps(emb),
                source_agent_id,
                ts,
                node.node_id,
            ),
        )
        self.conn.commit()
        return self.get_concept(node.node_id, include_tombstoned=True)  # type: ignore[return-value]

    def pin_concept(self, node_id_or_name: str, pinned: bool = True) -> ConceptNode:
        node = self.get_concept(node_id_or_name, include_tombstoned=True)
        if node is None:
            raise KeyError(f"Concept {node_id_or_name!r} not found")
        self.conn.execute(
            "UPDATE concept_nodes SET pinned = ? WHERE node_id = ?",
            (1 if pinned else 0, node.node_id),
        )
        self.conn.commit()
        return self.get_concept(node.node_id, include_tombstoned=True)  # type: ignore[return-value]

    def delete_concept(self, node_id_or_name: str, hard: bool = False, timestamp: Optional[float] = None) -> bool:
        node = self.get_concept(node_id_or_name, include_tombstoned=True)
        if node is None:
            return False
        ts = float(timestamp) if timestamp is not None else time.time()
        if hard:
            self.conn.execute("DELETE FROM belief_revisions WHERE node_id = ?", (node.node_id,))
            self.conn.execute(
                "DELETE FROM relation_edges WHERE source_id = ? OR target_id = ?",
                (node.node_id, node.node_id),
            )
            self.conn.execute("DELETE FROM concept_nodes WHERE node_id = ?", (node.node_id,))
        else:
            self.conn.execute(
                "UPDATE concept_nodes SET tombstoned = 1, updated_at = ? WHERE node_id = ?",
                (ts, node.node_id),
            )
            self.conn.execute(
                "UPDATE belief_revisions SET valid_to = ? WHERE node_id = ? AND valid_to IS NULL",
                (ts, node.node_id),
            )
        self.conn.commit()
        return True

    def get_belief_history(self, node_id_or_name: str) -> List[BeliefRevision]:
        node = self.get_concept(node_id_or_name, include_tombstoned=True)
        target_id = node.node_id if node else node_id_or_name
        rows = self.conn.execute(
            "SELECT * FROM belief_revisions WHERE node_id = ? ORDER BY valid_from ASC",
            (target_id,),
        ).fetchall()
        return [
            BeliefRevision(
                revision_id=r["revision_id"],
                node_id=r["node_id"],
                value=r["value"],
                confidence=float(r["confidence"]),
                source_agent_id=r["source_agent_id"],
                provenance_type=r["provenance_type"],
                turn_id=int(r["turn_id"]),
                valid_from=float(r["valid_from"]),
                valid_to=float(r["valid_to"]) if r["valid_to"] is not None else None,
                superseded_by=r["superseded_by"],
            )
            for r in rows
        ]

    def list_edges(self, active_only: bool = True) -> List[RelationEdge]:
        clause = "WHERE valid_to IS NULL" if active_only else ""
        rows = self.conn.execute(f"SELECT * FROM relation_edges {clause}").fetchall()
        return [
            RelationEdge(
                edge_id=r["edge_id"],
                source_id=r["source_id"],
                target_id=r["target_id"],
                relation_type=r["relation_type"],
                weight=float(r["weight"]),
                source_agent_id=r["source_agent_id"],
                valid_from=float(r["valid_from"]),
                valid_to=float(r["valid_to"]) if r["valid_to"] is not None else None,
            )
            for r in rows
        ]

    def list_conflict_events(self) -> List[ConflictResolutionEvent]:
        rows = self.conn.execute(
            "SELECT * FROM conflict_events ORDER BY resolved_at DESC"
        ).fetchall()
        return [
            ConflictResolutionEvent(
                event_id=r["event_id"],
                node_id=r["node_id"],
                winning_revision_id=r["winning_revision_id"],
                losing_revision_id=r["losing_revision_id"],
                winning_agent_id=r["winning_agent_id"],
                losing_agent_id=r["losing_agent_id"],
                winning_score=float(r["winning_score"]),
                losing_score=float(r["losing_score"]),
                reason=r["reason"],
                resolved_at=float(r["resolved_at"]),
            )
            for r in rows
        ]

    def snapshot(self, as_of: Optional[float] = None) -> Dict[str, Any]:
        if as_of is None:
            nodes = self.list_concepts(include_tombstoned=False)
            edges = self.list_edges(active_only=True)
            return {
                "as_of": None,
                "nodes": [n.to_dict() for n in nodes],
                "edges": [e.to_dict() for e in edges],
            }
        ts = float(as_of)
        rows = self.conn.execute(
            """
            SELECT c.*, b.value AS rev_value, b.confidence AS rev_confidence,
                   b.source_agent_id AS rev_agent, b.valid_from AS rev_from
            FROM concept_nodes c
            JOIN belief_revisions b ON c.node_id = b.node_id
            WHERE b.valid_from <= ? AND (b.valid_to IS NULL OR b.valid_to > ?)
            ORDER BY b.valid_from DESC
            """,
            (ts, ts),
        ).fetchall()
        seen_nodes = set()
        snap_nodes: List[Dict[str, Any]] = []
        for r in rows:
            nid = r["node_id"]
            if nid in seen_nodes:
                continue
            seen_nodes.add(nid)
            node_obj = ConceptNode(
                node_id=nid,
                canonical_name=r["canonical_name"],
                category=r["category"],
                active_value=r["rev_value"],
                summary=r["summary"] or "",
                confidence=float(r["rev_confidence"]),
                pinned=bool(r["pinned"]),
                embedding=json.loads(r["embedding_json"] or "[]"),
                source_agent_id=r["rev_agent"],
                created_at=float(r["created_at"]),
                updated_at=float(r["rev_from"]),
                tombstoned=False,
            )
            snap_nodes.append(node_obj.to_dict())

        edge_rows = self.conn.execute(
            """
            SELECT * FROM relation_edges
            WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
            """,
            (ts, ts),
        ).fetchall()
        snap_edges = [
            RelationEdge(
                edge_id=er["edge_id"],
                source_id=er["source_id"],
                target_id=er["target_id"],
                relation_type=er["relation_type"],
                weight=float(er["weight"]),
                source_agent_id=er["source_agent_id"],
                valid_from=float(er["valid_from"]),
                valid_to=float(er["valid_to"]) if er["valid_to"] is not None else None,
            ).to_dict()
            for er in edge_rows
        ]
        return {
            "as_of": ts,
            "nodes": snap_nodes,
            "edges": snap_edges,
        }


class _FallbackModelRegistry:
    """Fallback ModelContextRegistry when running in an isolated worktree."""

    CATALOG: Dict[str, tuple[str, int, int]] = {
        "claude-3-7-sonnet": ("anthropic", 200_000, 16_384),
        "claude-sonnet-4": ("anthropic", 200_000, 16_384),
        "claude-opus-4": ("anthropic", 200_000, 32_000),
        "gemini-2.5-pro": ("google", 1_048_576, 65_536),
        "gemini-2.5-flash": ("google", 1_048_576, 65_536),
        "gpt-4o": ("openai", 128_000, 16_384),
        "o3-mini": ("openai", 200_000, 100_000),
        "qwen2.5-coder:7b": ("ollama", 32_768, 4_096),
        "llama3.2:3b": ("ollama", 8_192, 2_048),
    }

    def resolve_model_window(
        self,
        model_id: str,
        session_metadata: Optional[Dict[str, Any]] = None,
        allow_live_probe: bool = False,
    ) -> ModelWindowSpec:
        if session_metadata and "max_context_tokens" in session_metadata:
            return ModelWindowSpec(
                model_id=model_id,
                canonical_name=model_id,
                provider=str(session_metadata.get("provider", "session")),
                max_context_tokens=int(session_metadata["max_context_tokens"]),
                source="session_metadata",
            )
        m_lower = model_id.lower()
        for key, (provider, ctx, out) in self.CATALOG.items():
            if key in m_lower:
                return ModelWindowSpec(
                    model_id=model_id,
                    canonical_name=key,
                    provider=provider,
                    max_context_tokens=ctx,
                    max_output_tokens=out,
                    source="builtin_catalog",
                )
        return ModelWindowSpec(
            model_id=model_id,
            canonical_name=model_id,
            provider="unknown",
            max_context_tokens=128_000,
            max_output_tokens=8_192,
            source="builtin_catalog",
        )

    def discover_local_agents(
        self, search_dirs: Optional[List[str]] = None, limit: int = 10
    ) -> List[AgentSession]:
        return []


class _FallbackRetriever:
    """Fallback DualDirectionRetriever when running in an isolated worktree."""

    def __init__(self, lake: Any, registry: Optional[Any] = None) -> None:
        self.lake = lake
        self.registry = registry or _FallbackModelRegistry()

    def build_context_capsule(
        self,
        agent_id: str,
        query: str = "",
        as_of: Optional[float] = None,
        budget_override: Optional[int] = None,
    ) -> ContextCapsule:
        sess = (
            self.lake.get_agent_session(agent_id)
            if hasattr(self.lake, "get_agent_session")
            else None
        )
        if sess is None:
            sess = AgentSession(
                agent_id=agent_id,
                harness_type="custom",
                model_id="claude-sonnet-4",
                max_context_tokens=200_000,
                used_tokens=20_000,
            )
        budget = budget_override or sess.adaptive_capsule_budget()
        nodes = (
            self.lake.list_concepts(include_tombstoned=False)
            if hasattr(self.lake, "list_concepts")
            else []
        )
        lines = [
            f"# Context Palace Capsule for `{agent_id}` (`{sess.model_id}`)",
            f"- Model Window: {sess.used_tokens:,} / {sess.max_context_tokens:,} tokens (Free Headroom: {sess.remaining_headroom:,})",
            f"- Capsule Token Budget: {budget:,}",
            "",
            "## Active Architectural & Project Beliefs",
        ]
        selected_nodes: List[ConceptNode] = []
        for n in nodes:
            display_val = (
                format_secret_block_line(n)
                if (getattr(n, "category", "") == "secret")
                else scrub_text(n.active_value)
            )
            line = f"- **{scrub_text(n.canonical_name)}** ({n.category}, conf={n.confidence:.2f}): {display_val}"
            lines.append(line)
            selected_nodes.append(n)
        md = scrub_text("\n".join(lines))
        cap_tokens = estimate_tokens(md)
        raw_equiv = max(cap_tokens * 5, 2000)
        reduction = round((1.0 - (cap_tokens / max(1, raw_equiv))) * 100.0, 2)
        return ContextCapsule(
            target_agent_id=agent_id,
            target_model_id=sess.model_id,
            max_context_tokens=sess.max_context_tokens,
            remaining_headroom=sess.remaining_headroom,
            allocated_budget_tokens=budget,
            capsule_tokens=cap_tokens,
            raw_history_tokens_equivalent=raw_equiv,
            token_reduction_pct=reduction,
            nodes=selected_nodes,
            edges=[],
            markdown_payload=md,
            as_of_timestamp=as_of,
        )

    def inject_into_sidecar(self, capsule: ContextCapsule, sidecar_path: str | Path) -> Path:
        p = Path(sidecar_path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(scrub_text(capsule.markdown_payload), encoding="utf-8")
        return p


def _load_components(db_path: str) -> Dict[str, Any]:
    """Lazy-load Context Palace components with graceful fallback for isolated worktree testing."""
    try:
        from context_palace.lake import ContextLake  # type: ignore
        lake = ContextLake(db_path=db_path)
    except Exception:
        lake = _FallbackSQLiteContextLake(db_path=db_path)

    try:
        from context_palace.model_registry import ModelContextRegistry  # type: ignore
        registry = ModelContextRegistry()
    except Exception:
        registry = _FallbackModelRegistry()

    try:
        from context_palace.extractor import IncrementalDeltaExtractor  # type: ignore
        extractor = IncrementalDeltaExtractor()
    except Exception:
        extractor = None

    try:
        from context_palace.consensus import ConsensusEngine  # type: ignore
        consensus = _call_compatible(ConsensusEngine, lake=lake)
    except Exception:
        consensus = None

    try:
        from context_palace.retrieval import DualDirectionRetriever  # type: ignore
        retriever = _call_compatible(DualDirectionRetriever, lake=lake, registry=registry)
    except Exception:
        retriever = _FallbackRetriever(lake=lake, registry=registry)

    try:
        from context_palace.mcp_server import ContextPalaceMCPServer  # type: ignore
        mcp_server = _call_compatible(
            ContextPalaceMCPServer,
            lake=lake,
            retriever=retriever,
            registry=registry,
            consensus=consensus,
        )
    except Exception:
        mcp_server = None

    tui = MemoryPalaceTUI(lake=lake, retriever=retriever, registry=registry)
    return {
        "lake": lake,
        "registry": registry,
        "extractor": extractor,
        "consensus": consensus,
        "retriever": retriever,
        "mcp_server": mcp_server,
        "tui": tui,
    }


def _extract_global_db_arg(argv: List[str]) -> tuple[str, List[str]]:
    """Allow `--db PATH` anywhere in argv."""
    default_db = os.environ.get(
        "CONTEXT_PALACE_DB",
        str(Path("~/.context_palace/context_lake.db").expanduser()),
    )
    cleaned: List[str] = []
    db_path = default_db
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--db" and i + 1 < len(argv):
            db_path = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--db="):
            db_path = arg.split("=", 1)[1]
            i += 1
            continue
        cleaned.append(arg)
        i += 1
    return db_path, cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-palace",
        description="Federated Context Lake & TUI CRUD Memory Palace with Auto-Detected Model Context Windows",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to SQLite Context Lake database (default: ~/.context_palace/context_lake.db)",
    )
    subparsers = parser.add_subparsers(dest="subcommand")

    # 1. tui
    p_tui = subparsers.add_parser("tui", help="Launch the Memory Palace TUI (Textual), or render it once (Rich)")
    p_tui.add_argument("--once", action="store_true", help="Render TUI once and exit")
    p_tui.add_argument("--width", type=int, default=120, help="Columns for --once output (>=160 renders the 2x2 grid)")
    p_tui.add_argument("--classic", action="store_true", help="Use the legacy print/prompt loop instead of Textual")
    p_tui.add_argument("--as-of", type=float, default=None, help="Time-travel unix timestamp")
    p_tui.add_argument("--search", type=str, default="", help="Filter concepts by query")
    p_tui.add_argument("--agent-id", type=str, default=None, help="Highlight selected agent")
    p_tui.add_argument("--theme", choices=["dark", "light"], default="dark", help="Color theme mode (dark or light, default: dark)")
    p_tui.add_argument(
        "--idle-screensaver",
        type=float,
        default=None,
        help="Auto-start jellyfish screensaver after N seconds of idle input (default: 0 / OFF; env: CONTEXT_PALACE_IDLE_SCREENSAVER)",
    )

    # 2. scan-agents
    p_scan = subparsers.add_parser(
        "scan-agents",
        help="Discover local agent transcripts, auto-detect model context windows, and optionally ingest deltas",
    )
    p_scan.add_argument("--dir", action="append", default=None, help="Transcript directory to scan")
    p_scan.add_argument("--limit", type=int, default=10, help="Max sessions to scan")
    p_scan.add_argument("--ingest", action="store_true", help="Ingest incremental transcript deltas into the lake")

    # 3. models
    p_models = subparsers.add_parser(
        "models", help="Resolve and display auto-detected model context windows"
    )
    p_models.add_argument("model_ids", nargs="*", help="Model identifiers to resolve")
    p_models.add_argument("--live", action="store_true", help="Allow live local/API probing")

    # 4. crud
    p_crud = subparsers.add_parser("crud", help="Perform CRUD operations on concepts in the Memory Palace")
    p_crud.add_argument(
        "action",
        choices=["create", "read", "update", "delete", "pin", "list"],
        help="CRUD action to execute",
    )
    p_crud.add_argument("--name", "--id", dest="name", type=str, default="", help="Canonical concept name or node ID")
    p_crud.add_argument("--category", type=str, default="architecture", help="Concept category")
    p_crud.add_argument("--value", type=str, default="", help="Belief value")
    p_crud.add_argument("--summary", type=str, default="", help="Optional summary")
    p_crud.add_argument("--confidence", type=float, default=0.9, help="Confidence score [0.0..1.0]")
    p_crud.add_argument("--agent-id", type=str, default="operator_cli", help="Source agent identifier")
    p_crud.add_argument("--hard", action="store_true", help="Hard-delete instead of soft tombstone")
    p_crud.add_argument("--pinned", action="store_true", help="Pin concept for proactive injection")

    # 5. inject
    p_inject = subparsers.add_parser(
        "inject",
        help="Build adaptive Context Capsule fitted to the agent's model context headroom",
    )
    p_inject.add_argument("--agent-id", required=True, help="Target agent ID")
    p_inject.add_argument("--query", default="", help="Reactive query or current task focus")
    p_inject.add_argument("--output", default=None, help="Optional sidecar file path to write capsule")
    p_inject.add_argument(
        "--queue",
        action="store_true",
        help="Write the canonical agent sidecar and queue hook injection for the next turn",
    )

    # 5b. compact
    p_compact = subparsers.add_parser(
        "compact",
        help="Fuse window blocks / build compact capsule and queue live hook delivery for an agent",
    )
    p_compact.add_argument("--agent-id", required=True, help="Target agent ID")
    p_compact.add_argument("--query", default="context compaction", help="Focus query if no fusible blocks exist")
    p_compact.add_argument("--output", default=None, help="Optional sidecar path override")
    p_compact.add_argument(
        "--dispatch",
        action="store_true",
        help="Also dispatch /compact directly to the agent's idle local terminal pane/tab",
    )
    p_compact.add_argument(
        "--force-dispatch",
        action="store_true",
        help="Bypass idle/self-terminal safety guards when dispatching /compact",
    )
    p_compact.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate terminal dispatch target and safety guards without sending /compact",
    )

    # 6. time-travel
    p_tt = subparsers.add_parser(
        "time-travel", help="Inspect knowledge graph snapshot at a specific timestamp"
    )
    p_tt.add_argument("--as-of", type=float, required=True, help="Unix timestamp for bitemporal snapshot")

    # 7. mcp
    subparsers.add_parser("mcp", help="Run stdio JSON-RPC MCP server loop")

    # 8. agy-hook / claude-hook
    subparsers.add_parser(
        "agy-hook",
        help="Handle Antigravity SessionStart/PreInvocation/PostInvocation lifecycle hook stdin JSON",
    )
    subparsers.add_parser(
        "claude-hook",
        help="Handle Claude Code SessionStart/UserPromptSubmit/PreCompact/Stop hook stdin JSON",
    )

    # 9. install-agy-mod / install-claude-mod
    p_mod = subparsers.add_parser(
        "install-agy-mod",
        help="Install Context Palace as an Antigravity Plugin Mod (MCP + Hooks + /context-palace Skill + Rules)",
    )
    p_mod.add_argument(
        "--config-root",
        default=str(Path("~/.gemini/config").expanduser()),
        help="Target Antigravity config directory (default: ~/.gemini/config)",
    )
    p_claude_mod = subparsers.add_parser(
        "install-claude-mod",
        help="Install Context Palace lifecycle hooks into Claude Code settings.json",
    )
    p_claude_mod.add_argument(
        "--settings-path",
        default=str(Path("~/.claude/settings.json").expanduser()),
        help="Target Claude Code settings.json file (default: ~/.claude/settings.json)",
    )

    # 10. list-all (alias ls)
    p_list_all = subparsers.add_parser(
        "list-all",
        aliases=["ls"],
        help="Output complete untruncated inventory of all 5 tables in Context Lake",
    )
    p_list_all.add_argument(
        "--format",
        choices=["rich", "json", "markdown"],
        default="rich",
        help="Output format (rich, json, markdown)",
    )
    p_list_all.add_argument(
        "--active-only",
        action="store_true",
        help="Exclude superseded/tombstoned revisions and nodes",
    )
    p_list_all.add_argument("--agent", default=None, help="Filter by source agent ID")
    p_list_all.add_argument("--type", default=None, help="Filter concepts by category")

    # 11. chat (aliases converse, ask)
    p_chat = subparsers.add_parser(
        "chat",
        aliases=["converse", "ask"],
        help="Conversational Memory Palace natural-language query and REPL",
    )
    p_chat.add_argument(
        "message",
        nargs="*",
        default=None,
        help="Natural language question, instruction, or CRUD statement",
    )
    p_chat.add_argument(
        "--as-of",
        type=float,
        default=None,
        help="Historical timestamp for bitemporal point-in-time belief query",
    )
    p_chat.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Top-K seed concepts to retrieve",
    )
    p_chat.add_argument(
        "--json",
        action="store_true",
        help="Output JSON structured answer and cited nodes",
    )
    p_chat.add_argument(
        "--agent",
        default="context-palace-chat",
        help="Agent session identifier",
    )
    p_chat.add_argument(
        "--model",
        default="gemini-2.5-pro",
        help="Model identifier",
    )

    # 12. secret (in-transit secrets brokered via zero-exposure-secret-gateway)
    p_secret = subparsers.add_parser(
        "secret",
        help="Register non-sensitive secret handle blocks, check receipts, and exec with in-transit secrets",
    )
    secret_sub = p_secret.add_subparsers(dest="secret_action")

    p_sec_add = secret_sub.add_parser(
        "add",
        help="Register a metadata-only secret handle block (never stores raw secret values)",
    )
    p_sec_add.add_argument("--name", dest="canonical_name", default=None, help="Concept block name")
    p_sec_add.add_argument("--env-var", default="", help="Target env var name (e.g. RAILWAY_TOKEN)")
    p_sec_add.add_argument("--service", default="", help="Service label (e.g. railway, stripe)")
    p_sec_add.add_argument("--account", default="", help="Account label (e.g. personal, work)")
    p_sec_add.add_argument(
        "--ref",
        default="",
        help="Secret URI handle (keychain:..., env:..., railway:..., vercel:..., op://...)",
    )
    p_sec_add.add_argument("--project", default="", help="Optional project label")
    p_sec_add.add_argument("--environment", default="", help="Optional environment label")
    p_sec_add.add_argument("--description", default="", help="Optional description")
    p_sec_add.add_argument(
        "--store-keychain",
        "--keychain",
        action="store_true",
        dest="store_keychain",
        help="Collect secret via hidden prompt and save to macOS Keychain via security -i",
    )
    p_sec_add.add_argument("--keychain-service", default="", help="Explicit Keychain service name")
    p_sec_add.add_argument("--pinned", action="store_true", help="Pin secret block in context capsules")
    p_sec_add.add_argument("--no-verify", action="store_true", help="Skip live verification of --ref")
    p_sec_add.add_argument("--json", action="store_true", help="Output JSON")

    p_sec_list = secret_sub.add_parser("list", help="List registered secret handle blocks")
    p_sec_list.add_argument("--json", action="store_true", help="Output JSON")

    p_sec_check = secret_sub.add_parser(
        "check",
        help="Verify a secret block's ref resolves and print only its sha256 receipt",
    )
    p_sec_check.add_argument("name_or_id", help="Secret block canonical_name or node_id")
    p_sec_check.add_argument("--json", action="store_true", help="Output JSON")

    p_sec_exec = secret_sub.add_parser(
        "exec",
        help="Fetch secret block ref(s) in memory, inject into one child process, and scrub stdout/stderr",
    )
    p_sec_exec.add_argument(
        "--secret",
        "-s",
        action="append",
        default=[],
        dest="secrets",
        help="Secret block name or ENV=block_name binding (repeatable)",
    )
    p_sec_exec.add_argument(
        "--bind",
        "-b",
        action="append",
        default=[],
        dest="binds",
        help="Direct ENV=secret_ref binding (repeatable)",
    )
    p_sec_exec.add_argument("--cwd", default=None, help="Working directory for child command")
    p_sec_exec.add_argument("--json", action="store_true", help="Emit JSON result")
    p_sec_exec.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")

    # 13. windows (live machine/TTY/process/project window identification)
    p_windows = subparsers.add_parser(
        "windows",
        aliases=["win"],
        help="Identify all live agent context windows across machines, TTYs, terminal tabs, and projects",
    )
    p_windows.add_argument("--host", default="", help="Filter windows by machine hostname/alias (e.g. MBP, Studio)")
    p_windows.add_argument("--limit", type=int, default=24, help="Maximum local windows to discover")
    p_windows.add_argument("--no-sync", action="store_true", help="Inspect persisted lake sessions without local OS probing")
    p_windows.add_argument("--json", action="store_true", help="Output structured JSON")

    # 14. read-session (Session Context X-Ray & Knowledge Pills)
    p_read_session = subparsers.add_parser(
        "read-session",
        help="Inspect a session context window and decompose X-Ray strata into trackable Knowledge Pills",
    )
    p_read_session.add_argument("--agent-id", default=None, help="Target agent session identifier")
    p_read_session.add_argument("--turn-limit", type=int, default=40, help="Maximum transcript turns to inspect")
    p_read_session.add_argument("--json", action="store_true", help="Output structured JSON")
    p_read_session.add_argument(
        "--pills",
        action="store_true",
        help="Decompose session X-Ray strata into clickable/trackable Knowledge Pills",
    )
    p_read_session.add_argument(
        "--stratum",
        choices=["all", "capsule", "checkpoint", "rules", "files", "turns"],
        default="all",
        help="Filter Knowledge Pills by X-Ray stratum",
    )
    p_read_session.add_argument(
        "--filter",
        choices=["all", "tracked", "ephemeral"],
        default="all",
        help="Filter Knowledge Pills by Lake tracking state",
    )
    p_read_session.add_argument(
        "--track-pill",
        default=None,
        help="Pill ID to promote & track as a first-class ConceptNode block in Context Lake",
    )
    p_read_session.add_argument(
        "--block-name",
        default=None,
        help="Custom block name (supports ~10 words / up to 120 chars) when tracking a pill",
    )
    p_read_session.add_argument(
        "--kind",
        choices=["belief", "idea", "decision", "fact", "conflict"],
        default=None,
        help="Override epistemic kind when tracking a pill",
    )
    p_read_session.add_argument(
        "--pin",
        action="store_true",
        help="Pin the tracked pill block into the capsule",
    )

    # 15. search (BM25 + GraphRAG memory retrieval)
    p_search = subparsers.add_parser(
        "search",
        aliases=["find"],
        help="Search memory using Okapi BM25, SQLite FTS5, and GraphRAG (Personalized PageRank + multi-hop paths)",
    )
    p_search.add_argument("query", nargs="+", help="Search query text or concept keywords")
    p_search.add_argument(
        "--mode",
        choices=["hybrid", "bm25", "graphrag", "fts5", "cosine"],
        default="hybrid",
        help="Retrieval mode (default: hybrid)",
    )
    p_search.add_argument("--top-k", type=int, default=8, help="Maximum seed concepts to retrieve (default: 8)")
    p_search.add_argument(
        "--hops",
        type=int,
        default=None,
        help="Graph expansion depth (default: 0 for bm25/fts5, 1 for hybrid/graphrag)",
    )
    p_search.add_argument("--k1", type=float, default=1.2, help="Okapi BM25 k1 saturation parameter (default: 1.2)")
    p_search.add_argument("--b", type=float, default=0.75, help="Okapi BM25 length normalization b (default: 0.75)")
    p_search.add_argument("--alpha", type=float, default=0.85, help="Personalized PageRank damping alpha (default: 0.85)")
    p_search.add_argument("--category", default=None, help="Filter concepts by category")
    p_search.add_argument("--as-of", type=float, default=None, help="Bitemporal point-in-time Unix timestamp")
    p_search.add_argument("--include-pinned", action="store_true", help="Prioritize pinned concepts in search seeds")
    p_search.add_argument("--include-tombstoned", action="store_true", help="Include soft-deleted concepts")
    p_search.add_argument("--include-turns", action="store_true", help="Also search stored chat_turns via FTS5 BM25")
    p_search.add_argument("--json", action="store_true", help="Output structured JSON")

    # 16. screensaver (deep-sea animated jellyfish terminal screensaver)
    p_screensaver = subparsers.add_parser(
        "screensaver",
        help="Launch the calming deep-sea jellyfish terminal screensaver (any key to exit)",
    )
    p_screensaver.add_argument(
        "--color-mode",
        choices=["auto", "truecolor", "256", "mono"],
        default="auto",
        help="Terminal color mode (default: auto; falls back from truecolor -> 256 -> mono)",
    )
    p_screensaver.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Target animation frame rate, capped at 30 FPS (default: 30)",
    )
    p_screensaver.add_argument(
        "--snapshot",
        action="store_true",
        help="Render a single static frame to stdout and exit",
    )
    p_screensaver.add_argument(
        "--width",
        type=int,
        default=80,
        help="Columns for --snapshot output (default: 80)",
    )
    p_screensaver.add_argument(
        "--height",
        type=int,
        default=24,
        help="Rows for --snapshot output (default: 24)",
    )
    p_screensaver.add_argument(
        "--no-hint",
        action="store_true",
        help="Hide the bottom exit hint text",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    db_path, filtered_argv = _extract_global_db_arg(raw_argv)
    parser = build_parser()
    args = parser.parse_args(filtered_argv)
    if args.db:
        db_path = args.db

    if args.subcommand == "screensaver":
        from context_palace.screensaver import run_screensaver

        return run_screensaver(
            color_mode=args.color_mode,
            fps=float(args.fps),
            snapshot=bool(args.snapshot),
            width=int(args.width),
            height=int(args.height),
            show_hint=not bool(args.no_hint),
        )

    comps = _load_components(db_path)
    lake = comps["lake"]
    registry = comps["registry"]
    extractor = comps["extractor"]
    retriever = comps["retriever"]
    mcp_server = comps["mcp_server"]
    tui: MemoryPalaceTUI = comps["tui"]

    sub = args.subcommand or "tui"

    if sub == "tui":
        once_flag = bool(getattr(args, "once", False))
        as_of_val = getattr(args, "as_of", None)
        agent_id_val = getattr(args, "agent_id", None)
        search_val = getattr(args, "search", "")
        theme_val = getattr(args, "theme", "dark") or "dark"
        tui.theme_mode = theme_val
        if once_flag or not sys.stdin.isatty():
            out = tui.render_dashboard(
                as_of=as_of_val,
                selected_agent_id=agent_id_val,
                search_query=search_val,
                width=int(getattr(args, "width", 120) or 120),
            )
            print(out)
            return 0
        tui.as_of = as_of_val
        tui.selected_agent_id = agent_id_val
        if not getattr(args, "classic", False):
            try:
                from context_palace.tui_app import run_textual_tui
            except ImportError:
                run_textual_tui = None  # type: ignore[assignment]
            if run_textual_tui is not None:
                idle_raw = getattr(args, "idle_screensaver", None)
                if idle_raw is None:
                    env_idle = os.environ.get("CONTEXT_PALACE_IDLE_SCREENSAVER", "").strip()
                    if env_idle:
                        try:
                            idle_raw = float(env_idle)
                        except ValueError:
                            idle_raw = 0.0
                    else:
                        idle_raw = 0.0
                run_textual_tui(
                    tui,
                    search_query=search_val or "",
                    theme_mode=theme_val,
                    idle_screensaver_seconds=max(0.0, float(idle_raw or 0.0)),
                )
                return 0
        tui.run_interactive()
        return 0

    if sub == "scan-agents":
        sessions = _call_compatible(
            registry.discover_local_agents,
            search_dirs=args.dir,
            limit=args.limit,
        )
        ingested_concepts = 0
        from context_palace.transcript_context import parse_transcript_turns

        for sess in sessions:
            prior = lake.get_agent_session(sess.agent_id) if hasattr(lake, "get_agent_session") else None
            if sess.transcript_path:
                parsed_turns = parse_transcript_turns(sess.transcript_path)
                if args.ingest and extractor is not None:
                    sess.last_processed_turn = prior.last_processed_turn if prior is not None else 0
                    if hasattr(extractor, "ingest_turns"):
                        turns_list: List[Dict[str, Any]] = [
                            {**t, "content": str(t.get("content") or "")[:6000]}
                            for t in parsed_turns
                            if t.get("content")
                        ]
                        if turns_list:
                            res = extractor.ingest_turns(lake=lake, session=sess, turns=turns_list)
                            if isinstance(res, dict):
                                ingested_concepts += int(res.get("created_nodes", 0)) + int(
                                    res.get("merged_nodes", 0)
                                )
                    elif hasattr(extractor, "ingest_session_into_lake"):
                        res = _call_compatible(
                            extractor.ingest_session_into_lake,
                            session=sess,
                            lake=lake,
                        )
                        if isinstance(res, dict):
                            ingested_concepts += int(res.get("concepts_created", 0)) + int(
                                res.get("concepts_updated", 0)
                            )
                elif parsed_turns and hasattr(lake, "record_chat_turns"):
                    lake.record_chat_turns(sess.agent_id, parsed_turns[-300:])
            if hasattr(lake, "upsert_agent_session"):
                lake.upsert_agent_session(sess)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "discovered_agents": len(sessions),
                    "ingested_concepts": ingested_concepts,
                    "sessions": [s.to_dict() if hasattr(s, "to_dict") else s for s in sessions],
                },
                indent=2,
            )
        )
        return 0

    if sub == "models":
        model_ids = args.model_ids or [
            "claude-sonnet-4",
            "gemini-2.5-pro",
            "gpt-4o",
            "qwen2.5-coder:7b",
        ]
        specs = [
            _call_compatible(
                registry.resolve_model_window,
                model_id=mid,
                fetch_live=args.live,
                allow_live_probe=args.live,
            ).to_dict()
            for mid in model_ids
        ]
        print(json.dumps({"status": "ok", "models": specs}, indent=2))
        return 0

    if sub == "crud":
        act = args.action
        if act == "create":
            res = tui.execute_key_action(
                "c",
                {
                    "canonical_name": args.name,
                    "category": args.category,
                    "value": args.value,
                    "summary": args.summary,
                    "confidence": args.confidence,
                    "source_agent_id": args.agent_id,
                    "pinned": args.pinned,
                },
            )
            print(json.dumps(res, indent=2))
            return 0
        if act == "read":
            res = tui.execute_key_action("r", {"node_id_or_name": args.name})
            print(json.dumps(res, indent=2))
            return 0
        if act == "update":
            payload: Dict[str, Any] = {
                "node_id_or_name": args.name,
                "new_value": args.value,
                "confidence": args.confidence,
                "source_agent_id": args.agent_id,
            }
            if args.summary:
                payload["summary"] = args.summary
            if args.pinned:
                payload["pinned"] = True
            res = tui.execute_key_action("u", payload)
            print(json.dumps(res, indent=2))
            return 0
        if act == "delete":
            res = tui.execute_key_action(
                "d", {"node_id_or_name": args.name, "hard": args.hard}
            )
            print(json.dumps(res, indent=2))
            return 0
        if act == "pin":
            res = tui.execute_key_action(
                "p", {"node_id_or_name": args.name, "pinned": True}
            )
            print(json.dumps(res, indent=2))
            return 0
        if act == "list":
            nodes = (
                lake.list_concepts(include_tombstoned=False)
                if hasattr(lake, "list_concepts")
                else []
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "count": len(nodes),
                        "concepts": [n.to_dict() if hasattr(n, "to_dict") else n for n in nodes],
                    },
                    indent=2,
                )
            )
            return 0

    if sub == "inject":
        from context_palace.retrieval import default_capsule_sidecar_path, queue_session_capsule_inject

        existing_sess = lake.get_agent_session(args.agent_id) if hasattr(lake, "get_agent_session") else None
        session_obj = existing_sess or AgentSession(
            agent_id=args.agent_id,
            harness_type="antigravity",
            model_id="gemini-4-argon",
            max_context_tokens=1_000_000,
            used_tokens=50_000,
        )
        capsule = _call_compatible(
            retriever.build_context_capsule,
            session=session_obj,
            task_query=args.query,
            agent_id=args.agent_id,
            query=args.query,
        )
        output_path = args.output or (default_capsule_sidecar_path(args.agent_id) if getattr(args, "queue", False) else None)
        if output_path and hasattr(retriever, "inject_into_sidecar"):
            retriever.inject_into_sidecar(capsule, output_path)
            queued = queue_session_capsule_inject(
                lake,
                args.agent_id,
                markdown_payload=capsule.markdown_payload,
                capsule_tokens=capsule.capsule_tokens,
                sidecar_path=str(output_path),
                reason="cli_inject",
                query=args.query,
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "output_path": str(output_path),
                        "queued": queued,
                        "capsule": capsule.to_dict(),
                    },
                    indent=2,
                )
            )
        else:
            print(capsule.markdown_payload)
        return 0

    if sub == "compact":
        payload_c: Dict[str, Any] = {"agent_id": args.agent_id, "query": args.query}
        if args.output:
            payload_c["sidecar_path"] = args.output
        if getattr(args, "dispatch", False):
            payload_c["dispatch"] = True
        if getattr(args, "force_dispatch", False):
            payload_c["force_dispatch"] = True
        if getattr(args, "dry_run", False):
            payload_c["dry_run"] = True
        res = tui.execute_key_action("compact", payload_c)
        print(json.dumps(res, indent=2))
        return 0

    if sub == "time-travel":
        res = tui.execute_key_action("t", {"as_of": args.as_of})
        print(json.dumps(res, indent=2))
        return 0

    if sub == "mcp":
        for line in sys.stdin:
            line_str = line.strip()
            if not line_str:
                continue
            try:
                req = json.loads(line_str)
                if mcp_server is not None and hasattr(mcp_server, "handle_jsonrpc"):
                    resp = mcp_server.handle_jsonrpc(req)
                elif mcp_server is not None and hasattr(mcp_server, "handle_rpc"):
                    resp = mcp_server.handle_rpc(req)
                else:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req.get("id"),
                        "result": {"status": "ok"},
                    }
            except Exception as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32603, "message": str(exc)},
                }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        return 0

    if sub in ("agy-hook", "claude-hook"):
        from context_palace.agy_hook import handle_agy_hook_payload, handle_claude_hook_payload

        handler = handle_agy_hook_payload if sub == "agy-hook" else handle_claude_hook_payload
        raw_stdin = sys.stdin.read().strip()
        if not raw_stdin:
            sys.stdout.write("{}\n")
            return 0
        try:
            payload = json.loads(raw_stdin)
            resp = handler(payload, db_path=db_path) if isinstance(payload, dict) else {}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            return 0
        except Exception:
            sys.stdout.write("{}\n")
            sys.stdout.flush()
            return 0

    if sub == "install-claude-mod":
        settings_path = Path(args.settings_path).expanduser()
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        existing_cfg: Dict[str, Any] = {}
        if settings_path.exists():
            try:
                existing_cfg = json.loads(settings_path.read_text(encoding="utf-8"))
            except Exception:
                existing_cfg = {}
        if not isinstance(existing_cfg, dict):
            existing_cfg = {}
        hooks_cfg = existing_cfg.get("hooks")
        if not isinstance(hooks_cfg, dict):
            hooks_cfg = {}
            existing_cfg["hooks"] = hooks_cfg

        claude_hook_cmd = (
            "/opt/homebrew/bin/context-palace claude-hook"
            if os.path.exists("/opt/homebrew/bin/context-palace")
            else f"{sys.executable} -m context_palace.cli claude-hook"
        )
        hook_events = ["SessionStart", "UserPromptSubmit", "PreCompact", "Stop"]
        for ev in hook_events:
            entries = hooks_cfg.get(ev)
            if not isinstance(entries, list):
                entries = []
            already = False
            for grp in entries:
                if not isinstance(grp, dict):
                    continue
                for item in grp.get("hooks") or []:
                    if isinstance(item, dict) and "context-palace" in str(item.get("command") or "") and "claude-hook" in str(item.get("command") or ""):
                        item["command"] = claude_hook_cmd
                        item.setdefault("timeout", 5)
                        already = True
            if not already:
                entries.append(
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": claude_hook_cmd,
                                "timeout": 5,
                            }
                        ]
                    }
                )
            hooks_cfg[ev] = entries

        settings_path.write_text(json.dumps(existing_cfg, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "ok",
                    "settings_path": str(settings_path),
                    "command": claude_hook_cmd,
                    "hooks_installed": hook_events,
                },
                indent=2,
            )
        )
        return 0

    if sub == "install-agy-mod":
        cfg_root = Path(args.config_root).expanduser()
        plugin_dir = cfg_root / "plugins" / "context-palace"
        skills_dir = plugin_dir / "skills" / "context-palace"
        rules_dir = plugin_dir / "rules"
        global_skill_dir = cfg_root / "skills" / "context-palace"

        skills_dir.mkdir(parents=True, exist_ok=True)
        rules_dir.mkdir(parents=True, exist_ok=True)
        global_skill_dir.mkdir(parents=True, exist_ok=True)

        cli_bin = "/opt/homebrew/bin/context-palace"
        if not os.path.exists(cli_bin):
            cli_bin = f"{sys.executable} -m context_palace.cli"

        # 1. plugin.json
        plugin_manifest = {
            "name": "context-palace",
            "author": {"name": "Alejandro Londono", "url": "https://github.com/NoJuanNobody"},
            "repository": "https://github.com/NoJuanNobody/context-palace",
        }
        (plugin_dir / "plugin.json").write_text(
            json.dumps(plugin_manifest, indent=2) + "\n", encoding="utf-8"
        )

        # 2. Plugin mcp_config.json
        mcp_entry = (
            {"command": "/opt/homebrew/bin/context-palace", "args": ["mcp"]}
            if os.path.exists("/opt/homebrew/bin/context-palace")
            else {
                "command": sys.executable,
                "args": ["-m", "context_palace.cli", "mcp"],
                "env": {"PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
            }
        )
        plugin_mcp = {"mcpServers": {"context_palace": mcp_entry}}
        (plugin_dir / "mcp_config.json").write_text(
            json.dumps(plugin_mcp, indent=2) + "\n", encoding="utf-8"
        )

        # 3. hooks.json (SessionStart, PreInvocation, PostInvocation)
        hook_cmd = (
            "/opt/homebrew/bin/context-palace agy-hook"
            if os.path.exists("/opt/homebrew/bin/context-palace")
            else f"{sys.executable} -m context_palace.cli agy-hook"
        )
        hooks_manifest = {
            "context-palace-lifecycle": {
                "enabled": True,
                "SessionStart": [
                    {
                        "type": "command",
                        "command": hook_cmd,
                        "timeout": 5,
                    }
                ],
                "PreInvocation": [
                    {
                        "type": "command",
                        "command": hook_cmd,
                        "timeout": 5,
                    }
                ],
                "PostInvocation": [
                    {
                        "type": "command",
                        "command": hook_cmd,
                        "timeout": 5,
                    }
                ],
            }
        }
        (plugin_dir / "hooks.json").write_text(
            json.dumps(hooks_manifest, indent=2) + "\n", encoding="utf-8"
        )

        # 4. rules/AGENTS.md
        rules_md = (
            "# Context Palace Antigravity Mod Rules\n\n"
            "- **Context Palace Federated Memory Lake (`~/.context_palace/context_lake.db`)** is active in this workspace.\n"
            "- Use `context-palace` CLI or the `context_palace` MCP tools (`context_query`, `context_inject_capsule`, `context_upsert`, `context_forget`, `context_time_travel`, `context_window_status`) to inspect or edit working memory across local agents.\n"
        )
        (rules_dir / "AGENTS.md").write_text(rules_md, encoding="utf-8")

        # 5. Copy SKILL.md into plugin and global skills directory
        repo_skill = Path(__file__).resolve().parent.parent / "SKILL.md"
        skill_text = (
            repo_skill.read_text(encoding="utf-8")
            if repo_skill.exists()
            else "---\nname: context-palace\ndescription: Federated Context Lake & TUI CRUD Memory Palace\n---\n# Context Palace\n"
        )
        (skills_dir / "SKILL.md").write_text(skill_text, encoding="utf-8")
        (global_skill_dir / "SKILL.md").write_text(skill_text, encoding="utf-8")

        # 6. Merge into global mcp_config.json if present
        global_mcp_path = cfg_root / "mcp_config.json"
        existing_mcp: Dict[str, Any] = {"mcpServers": {}}
        if global_mcp_path.exists():
            try:
                existing_mcp = json.loads(global_mcp_path.read_text(encoding="utf-8"))
            except Exception:
                existing_mcp = {"mcpServers": {}}
        if "mcpServers" not in existing_mcp or not isinstance(existing_mcp["mcpServers"], dict):
            existing_mcp["mcpServers"] = {}
        existing_mcp["mcpServers"]["context_palace"] = mcp_entry
        global_mcp_path.write_text(json.dumps(existing_mcp, indent=2) + "\n", encoding="utf-8")

        print(
            json.dumps(
                {
                    "status": "ok",
                    "plugin_dir": str(plugin_dir),
                    "global_skill": str(global_skill_dir / "SKILL.md"),
                    "global_mcp_config": str(global_mcp_path),
                    "hooks_installed": ["SessionStart", "PreInvocation", "PostInvocation"],
                    "mcp_tools_exposed": [
                        "context_query",
                        "context_inject_capsule",
                        "context_upsert",
                        "context_forget",
                        "context_time_travel",
                        "context_window_status",
                        "context_list_all",
                        "context_chat",
                    ],
                },
                indent=2,
            )
        )
        return 0

    if sub in ("list-all", "ls"):
        fmt = getattr(args, "format", "rich")
        active_only = bool(getattr(args, "active_only", False))
        agent_filter = getattr(args, "agent", None)
        type_filter = getattr(args, "type", None)

        if LakeInventoryExporter is not None and render_list_all_report is not None:
            try:
                exporter = LakeInventoryExporter(lake=lake, registry=registry)
                inv = exporter.export_inventory(
                    active_only=active_only,
                    agent_id=agent_filter,
                    concept_type=type_filter,
                )
                report = render_list_all_report(inv, format=fmt)
                print(report)
                return 0
            except Exception:
                pass

        # Built-in fallback
        exporter = _FallbackInventoryExporter(lake=lake, registry=registry)
        inv = exporter.export_inventory(
            active_only=active_only,
            agent_id=agent_filter,
            concept_type=type_filter,
        )
        report = _fallback_render_list_all_report(inv, fmt=fmt)
        print(report)
        return 0

    if sub in ("chat", "converse", "ask"):
        msg_parts = getattr(args, "message", []) or []
        msg_text = " ".join(msg_parts).strip()
        as_of = getattr(args, "as_of", None)
        top_k = int(getattr(args, "top_k", 8))
        json_mode = bool(getattr(args, "json", False))
        agent_id = getattr(args, "agent", "context-palace-chat")
        model_id = getattr(args, "model", "gemini-2.5-pro")

        if msg_text:
            answer = ""
            cited_nodes: List[str] = []
            intent = "query"

            if ConversationalMemoryPalace is not None:
                try:
                    engine = _call_compatible(
                        ConversationalMemoryPalace,
                        lake=lake,
                        retriever=retriever,
                        registry=registry,
                        default_agent_id=agent_id,
                        default_model_id=model_id,
                    )
                    turn = engine.ask(msg_text, as_of=as_of, top_k=top_k)
                    answer = getattr(turn, "answer", str(turn.get("answer", "")))
                    raw_cited = getattr(turn, "cited_nodes", list(turn.get("cited_nodes", [])))
                    cited_nodes = [
                        str(c.get("canonical_name") or c.get("node_id") or "")
                        if isinstance(c, dict)
                        else str(c)
                        for c in raw_cited
                    ]
                    raw_intent = getattr(turn, "intent", str(turn.get("intent", "query")))
                    intent = "create" if raw_intent == "remember" else ("delete" if raw_intent == "forget" else raw_intent)
                except Exception:
                    turn = _synthesize_chat_turn(lake, retriever, msg_text, as_of=as_of, top_k=top_k)
                    answer = turn["answer"]
                    cited_nodes = turn["cited_nodes"]
                    intent = turn["intent"]
            else:
                turn = _synthesize_chat_turn(lake, retriever, msg_text, as_of=as_of, top_k=top_k)
                answer = turn["answer"]
                cited_nodes = turn["cited_nodes"]
                intent = turn["intent"]

            msg_text = scrub_text(msg_text)
            answer = scrub_text(answer)
            if json_mode:
                print(
                    json.dumps(
                        {
                            "status": "ok",
                            "query": msg_text,
                            "answer": answer,
                            "intent": intent,
                            "cited_nodes": cited_nodes,
                            "as_of": as_of,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Palace: {answer}")
                if cited_nodes:
                    print(f"(Cited concepts: {', '.join(cited_nodes)})")
            return 0

        # Multi-turn interactive REPL
        if ConversationalMemoryPalace is not None and hasattr(ConversationalMemoryPalace, "run_repl"):
            try:
                engine = _call_compatible(
                    ConversationalMemoryPalace,
                    lake=lake,
                    retriever=retriever,
                    registry=registry,
                    default_agent_id=agent_id,
                    default_model_id=model_id,
                )
                engine.run_repl()
                return 0
            except Exception:
                pass

        print("Context Palace Conversational REPL (type 'exit' or 'quit' to exit)")
        while True:
            try:
                line = input("palace> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("exit", "quit", "q"):
                break
            res = _synthesize_chat_turn(lake, retriever, line, as_of=as_of, top_k=top_k)
            print(f"Palace: {res['answer']}")
            if res.get("cited_nodes"):
                print(f"  └─► cited: {', '.join(res['cited_nodes'])}")
        return 0

    if args.subcommand == "secret":
        action = getattr(args, "secret_action", None)
        if action == "add":
            try:
                res = register_secret_block(
                    lake,
                    canonical_name=args.canonical_name,
                    env_var=args.env_var,
                    service=args.service,
                    account=args.account,
                    ref=args.ref,
                    project=args.project,
                    environment=args.environment,
                    description=args.description,
                    store_in_keychain=bool(args.store_keychain),
                    keychain_service=args.keychain_service,
                    verify=not bool(args.no_verify),
                    pinned=bool(args.pinned),
                )
            except Exception as exc:
                print(scrub_text(f"error: {exc}"), file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Registered secret block '{res['canonical_name']}': {res['summary']}")
            return 0

        if action == "list":
            rows = list_secret_blocks(lake)
            if args.json:
                print(json.dumps({"secrets": rows}, indent=2))
            else:
                if not rows:
                    print("No secret handle blocks registered.")
                for r in rows:
                    print(f"- {r['canonical_name']}: {r['env_var']} | ref={r['ref'] or '-'} | fp={r['fingerprint'] or '-'}")
            return 0

        if action == "check":
            try:
                res = check_secret_block(lake, args.name_or_id)
            except Exception as exc:
                print(scrub_text(f"error: {exc}"), file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                status = "OK" if res.get("ok") else "FAIL"
                fp = res.get("fingerprint") or res.get("error") or ""
                print(f"[{status}] {res.get('canonical_name')} ({res.get('env_var') or '-'}) -> {fp}")
            return 0 if res.get("ok") else 1

        if action == "exec":
            cmd = list(args.command or [])
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                print("error: missing command after --", file=sys.stderr)
                return 2
            direct_bindings: Dict[str, str] = {}
            for item in args.binds:
                if "=" not in item:
                    print(f"error: --bind expects ENV=secret_ref, got {item!r}", file=sys.stderr)
                    return 2
                k, v = item.split("=", 1)
                direct_bindings[k.strip()] = v.strip()
            try:
                res = exec_with_secret_blocks(
                    lake,
                    cmd,
                    secret_specs=list(args.secrets),
                    bindings=direct_bindings,
                    cwd=args.cwd,
                )
            except Exception as exc:
                print(scrub_text(f"error: {exc}"), file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                if res["stdout"]:
                    sys.stdout.write(res["stdout"])
                    if not res["stdout"].endswith("\n"):
                        sys.stdout.write("\n")
                if res["stderr"]:
                    sys.stderr.write(res["stderr"])
                    if not res["stderr"].endswith("\n"):
                        sys.stderr.write("\n")
            return int(res["returncode"])

        parser.parse_args(["secret", "--help"])
        return 0

    if sub in ("windows", "win"):
        from context_palace.model_registry import sync_live_agent_sessions
        from context_palace.window_identity import describe_window, get_machine_identity

        mach = get_machine_identity()
        limit_val = int(getattr(args, "limit", 24) or 24)
        if getattr(args, "no_sync", False):
            sessions = list(lake.list_agent_sessions()) if hasattr(lake, "list_agent_sessions") else []
        else:
            sessions = sync_live_agent_sessions(lake, registry, limit=limit_val)
            if not sessions:
                sessions = registry.discover_local_agents(limit=limit_val)

        host_q = str(getattr(args, "host", "") or "").strip().lower()
        rows: List[Dict[str, Any]] = []
        for s in sessions:
            desc = describe_window(s)
            if host_q:
                hay = f"{desc['host']} {desc['host_short']} {desc['compact_location']}".lower()
                if host_q not in hay:
                    continue
            d = s.to_dict() if hasattr(s, "to_dict") else dict(s)
            d["window"] = desc
            rows.append(d)

        machines = sorted({r["window"]["host"] or mach["host"] for r in rows}) or [mach["host"]]
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "local_machine": mach,
                        "machines": machines,
                        "window_count": len(rows),
                        "windows": rows,
                    },
                    indent=2,
                )
            )
            return 0

        if not rows:
            print(f"No live agent context windows found on {mach['host']}.")
            return 0

        print(f"Live Context Windows ({len(rows)} across {len(machines)} machine(s): {', '.join(machines)})")
        print("-" * 132)
        print(f"{'WINDOW':<28} {'MACHINE · TTY · SLOT · PID':<52} {'HARNESS':<11} {'MODEL':<18} {'USED / MAX':<17} {'ID'}")
        print("-" * 132)
        for r in rows:
            w = r["window"]
            name = (w["name"] or w["agent_id"])[:27]
            loc = (w["full_location"] or w["compact_location"] or w["host"] or "-")[:51]
            har = str(r.get("harness_type", "-"))[:11]
            mdl = str(w["model_label"] or r.get("model_id", "-"))[:18]
            usage = f"{r.get('used_tokens', 0):,}/{r.get('max_context_tokens', 0):,}"
            if w["cwd_short"] and w["cwd_short"] not in ("~", w["name"]):
                name = f"{name[:18]} ({w['cwd_short'][:7]})" if len(name) > 18 else name
            print(f"{name:<28} {loc:<48} {har:<11} {mdl:<18} {usage:<17} {r.get('agent_id', '')}")
        return 0

    if sub == "read-session":
        return _handle_read_session(lake, args)

    if sub in ("search", "find"):
        query_text = " ".join(args.query).strip()
        result = retriever.search_memory(
            query=query_text,
            top_k=args.top_k,
            hops=args.hops,
            as_of=args.as_of,
            include_pinned=bool(args.include_pinned),
            mode=args.mode,
            k1=args.k1,
            b=args.b,
            alpha=args.alpha,
            include_turns=bool(args.include_turns),
            category=args.category,
            include_tombstoned=bool(args.include_tombstoned),
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
            return 0

        print(
            f"Context Palace Search ({result.mode}, k1={result.k1}, b={result.b}, alpha={result.alpha}) "
            f"— {len(result.hits)} concept(s), {len(result.edges)} edge(s)"
        )
        print("-" * 116)
        if result.hits:
            print(f"{'NODE':<26} {'CAT':<13} {'HOP':<6} {'SCORE':>7} {'BM25':>7} {'COS':>6} {'PPR':>6}  {'VALUE'}")
            print("-" * 116)
            for hit in result.hits:
                hop_label = "seed" if hit.is_seed else (f"{hit.hop_distance}h" if hit.hop_distance is not None else "-")
                val = (hit.node.active_value or "").replace("\n", " ").strip()
                if len(val) > 48:
                    val = val[:45] + "..."
                print(
                    f"{hit.node.canonical_name[:25]:<26} {hit.node.category[:12]:<13} {hop_label:<6} "
                    f"{hit.score:>7.3f} {hit.bm25_score:>7.3f} {hit.cosine_score:>6.3f} {hit.ppr_score:>6.3f}  {val}"
                )
        else:
            print(f"No matching concepts for query: {query_text!r}")

        if result.paths:
            print("\nGraph Paths:")
            for p in result.paths[:8]:
                print(f"  - {p.path_description} (hops={p.hops}, w={p.weight:.2f})")

        if result.communities:
            print("\nGraph Communities:")
            for c in result.communities[:5]:
                print(f"  - [{c.community_id}] {c.summary}")

        if result.chat_turns:
            print(f"\nMatching Session Turns ({len(result.chat_turns)}):")
            for t in result.chat_turns[:5]:
                snippet = str(t.get("content") or "").replace("\n", " ").strip()[:80]
                print(f"  - {t.get('agent_id')}#t{t.get('turn_id')} (bm25={t.get('bm25_score', 0.0):.3f}): {snippet}")
        return 0

    return 0


_PILL_KIND_GLYPHS: Dict[str, str] = {
    "belief": "◆",
    "idea": "✦",
    "decision": "▲",
    "fact": "■",
    "conflict": "✕",
}
_XRAY_STRATA_ORDER = ("capsule", "checkpoint", "rules", "files", "turns")


def _is_pill_tracked(pill: Any) -> bool:
    return bool(
        getattr(pill, "tracked", False)
        or getattr(pill, "tracked_node_id", None)
        or getattr(pill, "tracked_name", None)
    )


def _serialize_pill(pill: Any) -> Dict[str, Any]:
    """Serialize a KnowledgePill into a JSON-ready dict including explicit `tracked`."""
    tracked_node_id = getattr(pill, "tracked_node_id", None)
    tracked_name = getattr(pill, "tracked_name", None)
    return {
        "pill_id": str(getattr(pill, "pill_id", "")),
        "stratum": str(getattr(pill, "stratum", "")),
        "group": str(getattr(pill, "group", "")),
        "kind": str(getattr(pill, "kind", "fact")),
        "title": scrub_text(str(getattr(pill, "title", ""))),
        "summary": scrub_text(str(getattr(pill, "summary", ""))),
        "content": scrub_text(str(getattr(pill, "content", ""))),
        "what_it_is": scrub_text(str(getattr(pill, "what_it_is", ""))),
        "tokens": int(getattr(pill, "tokens", 1) or 1),
        "origin": scrub_text(str(getattr(pill, "origin", ""))),
        "suggested_slug": str(getattr(pill, "suggested_slug", "")),
        "tracked": _is_pill_tracked(pill),
        "tracked_node_id": tracked_node_id,
        "tracked_name": tracked_name,
        "pinned": bool(getattr(pill, "pinned", False)),
        "turn_id": getattr(pill, "turn_id", None),
        "fidelity": str(getattr(pill, "fidelity", "full")),
        "source_meta": dict(getattr(pill, "source_meta", None) or {}),
    }


def _concept_node_to_dict(node: Any) -> Dict[str, Any]:
    """Convert a ConceptNode or dict into a ConceptNode dictionary."""
    if hasattr(node, "to_dict"):
        return dict(node.to_dict())
    if isinstance(node, dict):
        return dict(node)
    return {
        "node_id": getattr(node, "node_id", ""),
        "canonical_name": getattr(node, "canonical_name", ""),
        "category": getattr(node, "category", "architecture"),
        "active_value": getattr(node, "active_value", ""),
        "summary": getattr(node, "summary", ""),
        "confidence": float(getattr(node, "confidence", 0.9)),
        "pinned": bool(getattr(node, "pinned", False)),
        "source_agent_id": getattr(node, "source_agent_id", "operator"),
        "created_at": float(getattr(node, "created_at", 0.0)),
        "updated_at": float(getattr(node, "updated_at", 0.0)),
        "tombstoned": bool(getattr(node, "tombstoned", False)),
    }


def _build_pills_counts(pills_by_stratum: Dict[str, List[Any]]) -> Dict[str, Any]:
    """Compute total, tracked, ephemeral, and per-stratum pill tracking counts."""
    from context_palace.xray_pills import pill_tracking_counts

    pill_tracking_counts(pills_by_stratum)
    by_stratum: Dict[str, Dict[str, int]] = {}
    for stratum_key in _XRAY_STRATA_ORDER:
        items = list(pills_by_stratum.get(stratum_key) or [])
        total = len(items)
        tracked = sum(1 for p in items if _is_pill_tracked(p))
        by_stratum[stratum_key] = {
            "total": total,
            "tracked": tracked,
            "ephemeral": total - tracked,
        }
    total_pills = sum(v["total"] for v in by_stratum.values())
    tracked_pills = sum(v["tracked"] for v in by_stratum.values())
    return {
        "total_pills": total_pills,
        "tracked_pills": tracked_pills,
        "ephemeral_pills": total_pills - tracked_pills,
        "by_stratum": by_stratum,
    }


def _render_pills_text(
    agent_id: str,
    stratum: str,
    filter_mode: str,
    counts: Dict[str, Any],
    pills: List[Any],
    tracked_block: Optional[Dict[str, Any]] = None,
) -> str:
    """Format grouped Knowledge Pills into a scannable CLI summary."""
    from context_palace.xray_pills import group_pills

    lines: List[str] = [
        f"Session X-Ray Pills: {agent_id} "
        f"({counts['tracked_pills']}/{counts['total_pills']} ● tracked · "
        f"stratum={stratum} · filter={filter_mode})"
    ]
    if tracked_block:
        lines.append(
            f"Tracked block: {tracked_block.get('canonical_name')} "
            f"[{tracked_block.get('category')}] "
            f"(node_id={tracked_block.get('node_id')}, pinned={bool(tracked_block.get('pinned'))})"
        )
    groups = group_pills(pills, filter_mode=filter_mode)
    if not groups:
        lines.append(f"(no pills matching stratum={stratum}, filter={filter_mode})")
        return "\n".join(lines)

    for grp in groups:
        lines.append("")
        lines.append(f"## {grp.title}")
        for pill in grp.pills:
            dot = "●" if _is_pill_tracked(pill) else "○"
            glyph = _PILL_KIND_GLYPHS.get(str(getattr(pill, "kind", "fact")), "■")
            pin_tag = " [PINNED]" if getattr(pill, "pinned", False) else ""
            tname = getattr(pill, "tracked_name", None)
            tracked_tag = f" -> {tname}" if tname else ""
            lines.append(
                f"  {dot} {glyph} {scrub_text(str(pill.title))} "
                f"({pill.pill_id}) · {int(pill.tokens)}t · {scrub_text(str(pill.origin))}"
                f"{pin_tag}{tracked_tag}"
            )
            lines.append(f"      {scrub_text(str(pill.what_it_is))}")
    return "\n".join(lines)


def _handle_read_session(lake: Any, args: argparse.Namespace) -> int:
    """Execute the `read-session` CLI subcommand."""
    from context_palace.transcript_context import (
        format_session_context_markdown,
        inspect_session_context,
    )

    target_agent_id = getattr(args, "agent_id", None)
    if not target_agent_id:
        sessions = list(lake.list_agent_sessions()) if hasattr(lake, "list_agent_sessions") else []
        target_agent_id = sessions[0].agent_id if sessions else "operator"

    turn_limit = int(getattr(args, "turn_limit", 40) or 40)
    report = inspect_session_context(lake, target_agent_id, turn_limit=turn_limit)
    use_pills = bool(getattr(args, "pills", False)) or bool(getattr(args, "track_pill", None))
    json_mode = bool(getattr(args, "json", False))

    if not use_pills:
        if json_mode:
            print(json.dumps(report, indent=2))
        else:
            print(format_session_context_markdown(report))
        return 0

    from context_palace.xray_pills import (
        build_all_xray_pills,
        build_stratum_pills,
        normalize_block_name,
        track_pill_as_block,
    )

    pills_by_stratum = build_all_xray_pills(report, lake=lake)
    tracked_block_dict: Optional[Dict[str, Any]] = None
    track_pill_id = getattr(args, "track_pill", None)
    if track_pill_id:
        all_pills = [p for s in _XRAY_STRATA_ORDER for p in (pills_by_stratum.get(s) or [])]
        target_pill = next((p for p in all_pills if p.pill_id == track_pill_id), None)
        if target_pill is None:
            err_msg = f"Pill ID not found: {track_pill_id}"
            if json_mode:
                print(json.dumps({"status": "error", "error": err_msg, "agent_id": target_agent_id}, indent=2))
            else:
                print(f"error: {err_msg}", file=sys.stderr)
            return 1

        custom_name = getattr(args, "block_name", None)
        if custom_name is not None:
            custom_name = normalize_block_name(str(custom_name), max_words=12, max_chars=120, allow_spaces=True)

        node = track_pill_as_block(
            lake,
            target_pill,
            kind_override=getattr(args, "kind", None),
            custom_name=custom_name,
            pin=bool(getattr(args, "pin", False)),
            agent_id=args.agent_id or "operator",
        )
        tracked_block_dict = _concept_node_to_dict(node)
        pills_by_stratum = build_all_xray_pills(report, lake=lake)

    stratum = str(getattr(args, "stratum", "all") or "all")
    filter_mode = str(getattr(args, "filter", "all") or "all")
    if stratum == "all":
        selected_pills = [p for s in _XRAY_STRATA_ORDER for p in (pills_by_stratum.get(s) or [])]
    else:
        selected_pills = list(build_stratum_pills(report, stratum, lake=lake))

    if filter_mode == "tracked":
        filtered_pills = [p for p in selected_pills if _is_pill_tracked(p)]
    elif filter_mode == "ephemeral":
        filtered_pills = [p for p in selected_pills if not _is_pill_tracked(p)]
    else:
        filtered_pills = list(selected_pills)

    counts = _build_pills_counts(pills_by_stratum)
    if json_mode:
        payload: Dict[str, Any] = {
            "status": "ok",
            "agent_id": target_agent_id,
            "stratum": stratum,
            "filter": filter_mode,
            "counts": counts,
            "pills": [_serialize_pill(p) for p in filtered_pills],
        }
        if tracked_block_dict is not None:
            payload["tracked_block"] = tracked_block_dict
        print(json.dumps(payload, indent=2))
    else:
        print(
            _render_pills_text(
                target_agent_id,
                stratum,
                filter_mode,
                counts,
                filtered_pills,
                tracked_block=tracked_block_dict,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
