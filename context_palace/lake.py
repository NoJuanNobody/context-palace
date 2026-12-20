"""
Federated Context Lake (SQLite Bitemporal Knowledge Graph + Vector Store).
Provides full ACID CRUD for ConceptNodes, immutable bitemporal BeliefRevisions,
RelationEdges, AgentSessions, ConflictResolutionEvents, and time-travel snapshots.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from context_palace.models import (
    AgentSession,
    BeliefRevision,
    ConceptNode,
    ConflictResolutionEvent,
    RelationEdge,
    compute_text_embedding,
)
from context_palace.secrets import (
    sanitize_secret_node_value,
    scrub_metadata,
    scrub_text,
)


class ContextLake:
    """
    SQLite-backed Bitemporal Knowledge Graph and Federated Context Lake.
    Supports both in-memory (`:memory:`) and persistent file-backed databases.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            p = Path(db_path).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(p)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled: bool = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS agent_sessions (
                agent_id TEXT PRIMARY KEY,
                harness_type TEXT NOT NULL,
                model_id TEXT NOT NULL,
                max_context_tokens INTEGER NOT NULL,
                used_tokens INTEGER NOT NULL DEFAULT 0,
                transcript_path TEXT,
                last_processed_turn INTEGER NOT NULL DEFAULT 0,
                last_byte_offset INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL DEFAULT 0.0,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS concept_nodes (
                node_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL,
                category TEXT NOT NULL,
                active_value TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.9,
                pinned INTEGER NOT NULL DEFAULT 0,
                embedding_json TEXT NOT NULL DEFAULT '[]',
                source_agent_id TEXT NOT NULL DEFAULT 'system',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                tombstoned INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_concept_nodes_name
                ON concept_nodes(LOWER(canonical_name));

            CREATE TABLE IF NOT EXISTS belief_revisions (
                revision_id TEXT PRIMARY KEY,
                node_id TEXT NOT NULL,
                value TEXT NOT NULL,
                confidence REAL NOT NULL,
                source_agent_id TEXT NOT NULL,
                provenance_type TEXT NOT NULL DEFAULT 'agent_turn',
                turn_id INTEGER NOT NULL DEFAULT 0,
                valid_from REAL NOT NULL,
                valid_to REAL,
                superseded_by TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_belief_revisions_node
                ON belief_revisions(node_id, valid_from);

            CREATE INDEX IF NOT EXISTS idx_belief_revisions_node_valid_to
                ON belief_revisions(node_id, valid_to);

            CREATE TABLE IF NOT EXISTS relation_edges (
                edge_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                source_agent_id TEXT NOT NULL DEFAULT 'system',
                valid_from REAL NOT NULL,
                valid_to REAL
            );

            CREATE INDEX IF NOT EXISTS idx_relation_edges_src_tgt
                ON relation_edges(source_id, target_id);

            CREATE TABLE IF NOT EXISTS conflict_events (
                event_id TEXT PRIMARY KEY,
                node_id TEXT NOT NULL,
                winning_revision_id TEXT NOT NULL,
                losing_revision_id TEXT NOT NULL,
                winning_agent_id TEXT NOT NULL,
                losing_agent_id TEXT NOT NULL,
                winning_score REAL NOT NULL,
                losing_score REAL NOT NULL,
                reason TEXT NOT NULL,
                resolved_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_turns (
                agent_id TEXT NOT NULL,
                turn_id INTEGER NOT NULL,
                role TEXT NOT NULL DEFAULT 'assistant',
                content TEXT NOT NULL,
                timestamp REAL NOT NULL DEFAULT 0.0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (agent_id, turn_id)
            );
            CREATE INDEX IF NOT EXISTS idx_chat_turns_agent_turn ON chat_turns(agent_id, turn_id);
            """
            )
            self._conn.commit()
            self._init_fts()

    def _init_fts(self) -> None:
        """Initialize SQLite FTS5 virtual tables, sync triggers, and backfill pre-existing rows."""
        with self._lock:
            try:
                self._conn.executescript(
                    """
                CREATE VIRTUAL TABLE IF NOT EXISTS concept_nodes_fts USING fts5(
                    canonical_name,
                    category,
                    active_value,
                    summary,
                    content='concept_nodes',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS trg_concept_nodes_fts_ai
                AFTER INSERT ON concept_nodes BEGIN
                    INSERT INTO concept_nodes_fts(rowid, canonical_name, category, active_value, summary)
                    VALUES (new.rowid, new.canonical_name, new.category, new.active_value, new.summary);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_concept_nodes_fts_ad
                AFTER DELETE ON concept_nodes BEGIN
                    INSERT INTO concept_nodes_fts(concept_nodes_fts, rowid, canonical_name, category, active_value, summary)
                    VALUES ('delete', old.rowid, old.canonical_name, old.category, old.active_value, old.summary);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_concept_nodes_fts_au
                AFTER UPDATE OF canonical_name, category, active_value, summary ON concept_nodes BEGIN
                    INSERT INTO concept_nodes_fts(concept_nodes_fts, rowid, canonical_name, category, active_value, summary)
                    VALUES ('delete', old.rowid, old.canonical_name, old.category, old.active_value, old.summary);
                    INSERT INTO concept_nodes_fts(rowid, canonical_name, category, active_value, summary)
                    VALUES (new.rowid, new.canonical_name, new.category, new.active_value, new.summary);
                END;

                CREATE VIRTUAL TABLE IF NOT EXISTS chat_turns_fts USING fts5(
                    content,
                    content='chat_turns',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS trg_chat_turns_fts_ai
                AFTER INSERT ON chat_turns BEGIN
                    INSERT INTO chat_turns_fts(rowid, content)
                    VALUES (new.rowid, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_chat_turns_fts_ad
                AFTER DELETE ON chat_turns BEGIN
                    INSERT INTO chat_turns_fts(chat_turns_fts, rowid, content)
                    VALUES ('delete', old.rowid, old.content);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_chat_turns_fts_au
                AFTER UPDATE OF content ON chat_turns BEGIN
                    INSERT INTO chat_turns_fts(chat_turns_fts, rowid, content)
                    VALUES ('delete', old.rowid, old.content);
                    INSERT INTO chat_turns_fts(rowid, content)
                    VALUES (new.rowid, new.content);
                END;
                """
                )
                node_count = int(self._conn.execute("SELECT COUNT(*) FROM concept_nodes").fetchone()[0])
                fts_node_count = int(self._conn.execute("SELECT COUNT(*) FROM concept_nodes_fts_docsize").fetchone()[0])
                if node_count != fts_node_count:
                    self._conn.execute("INSERT INTO concept_nodes_fts(concept_nodes_fts) VALUES ('rebuild')")

                turn_count = int(self._conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0])
                fts_turn_count = int(self._conn.execute("SELECT COUNT(*) FROM chat_turns_fts_docsize").fetchone()[0])
                if turn_count != fts_turn_count:
                    self._conn.execute("INSERT INTO chat_turns_fts(chat_turns_fts) VALUES ('rebuild')")

                self._conn.commit()
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False

    def rebuild_fts_index(self) -> Dict[str, int]:
        """Rebuild SQLite FTS5 indexes for concept_nodes and chat_turns."""
        with self._lock:
            if not self._fts_enabled:
                return {"concepts": 0, "turns": 0}
            self._conn.execute("INSERT INTO concept_nodes_fts(concept_nodes_fts) VALUES ('rebuild')")
            self._conn.execute("INSERT INTO chat_turns_fts(chat_turns_fts) VALUES ('rebuild')")
            self._conn.commit()
            concepts = int(self._conn.execute("SELECT COUNT(*) FROM concept_nodes_fts_docsize").fetchone()[0])
            turns = int(self._conn.execute("SELECT COUNT(*) FROM chat_turns_fts_docsize").fetchone()[0])
            return {"concepts": concepts, "turns": turns}

    @staticmethod
    def _fts_match_expression(query: str) -> str:
        """Build a safe FTS5 MATCH query string from arbitrary natural-language or identifier input."""
        raw = (query or "").strip()
        if not raw:
            return ""
        # Split on non-alphanumeric separators (including underscore) plus CamelCase boundaries.
        parts = re.findall(r"[A-Za-z0-9]+", raw)
        tokens: List[str] = []
        seen: set[str] = set()
        for part in parts:
            spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part)
            spaced = re.sub(r"([A-Z]{2,})([A-Z][a-z])", r"\1 \2", spaced)
            subparts = spaced.split() or [part]
            candidates = [part.lower()] + [sp.lower() for sp in subparts]
            for tok in candidates:
                if tok and tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
        if not tokens:
            return ""
        # Use prefix expansion on tokens >= 3 chars so partial identifier stems still recall.
        exprs = [f'"{tok}"*' if len(tok) >= 3 else f'"{tok}"' for tok in tokens]
        return " OR ".join(exprs)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -------------------------------------------------------------------------
    # AgentSession CRUD
    # -------------------------------------------------------------------------

    def upsert_agent_session(self, session: AgentSession) -> AgentSession:
        now = session.updated_at if session.updated_at > 0 else time.time()
        session.updated_at = now
        session.metadata = scrub_metadata(session.metadata or {})
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_sessions (
                    agent_id, harness_type, model_id, max_context_tokens,
                    used_tokens, transcript_path, last_processed_turn,
                    last_byte_offset, updated_at, metadata_json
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
            self._conn.commit()
        return session

    def get_agent_session(self, agent_id: str) -> Optional[AgentSession]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agent_sessions WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        if not row:
            return None
        return self._row_to_agent_session(row)

    def list_agent_sessions(self) -> List[AgentSession]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agent_sessions ORDER BY updated_at DESC, agent_id ASC"
            ).fetchall()
        return [self._row_to_agent_session(r) for r in rows]

    def delete_agent_session(self, agent_id: str) -> bool:
        if not agent_id:
            return False
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM agent_sessions WHERE agent_id = ?", (agent_id.strip(),)
            )
            self._conn.commit()
        return (cur.rowcount or 0) > 0

    @staticmethod
    def _row_to_agent_session(row: sqlite3.Row) -> AgentSession:
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except Exception:
            meta = {}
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
            metadata=meta,
        )

    # -------------------------------------------------------------------------
    # ConceptNode & BeliefRevision CRUD
    # -------------------------------------------------------------------------

    def create_concept(
        self,
        canonical_name: str,
        category: str,
        value: str,
        summary: str = "",
        confidence: float = 0.9,
        source_agent_id: str = "system",
        provenance_type: str = "operator_crud",
        turn_id: int = 0,
        pinned: bool = False,
        timestamp: Optional[float] = None,
        node_id: Optional[str] = None,
    ) -> ConceptNode:
        ts = timestamp if timestamp is not None else time.time()
        nid = node_id or f"node-{uuid.uuid4().hex[:10]}"
        clean_name = scrub_text(canonical_name.strip())
        clean_category = category.strip() or "entity"
        if clean_category.lower() == "secret":
            clean_category = "secret"
            clean_value, summary_text = sanitize_secret_node_value(clean_name, value, summary)
        else:
            clean_value = scrub_text(value)
            summary_text = scrub_text(summary) if summary else scrub_text(f"{clean_name}: {clean_value[:120]}")
        emb = compute_text_embedding(f"{clean_name} {clean_value} {summary_text}")

        node = ConceptNode(
            node_id=nid,
            canonical_name=clean_name,
            category=clean_category,
            active_value=clean_value,
            summary=summary_text,
            confidence=confidence,
            pinned=bool(pinned),
            embedding=emb,
            source_agent_id=source_agent_id,
            created_at=ts,
            updated_at=ts,
            tombstoned=False,
        )

        rev = BeliefRevision(
            revision_id=f"rev-{uuid.uuid4().hex[:10]}",
            node_id=nid,
            value=clean_value,
            confidence=confidence,
            source_agent_id=source_agent_id,
            provenance_type=provenance_type,
            turn_id=turn_id,
            valid_from=ts,
            valid_to=None,
            superseded_by=None,
        )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO concept_nodes (
                    node_id, canonical_name, category, active_value, summary,
                    confidence, pinned, embedding_json, source_agent_id,
                    created_at, updated_at, tombstoned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    node.node_id,
                    node.canonical_name,
                    node.category,
                    node.active_value,
                    node.summary,
                    node.confidence,
                    1 if node.pinned else 0,
                    json.dumps(node.embedding),
                    node.source_agent_id,
                    node.created_at,
                    node.updated_at,
                ),
            )
            self.record_belief_revision(rev)
            self._conn.commit()
        return node

    def get_concept(self, node_id_or_name: str, include_tombstoned: bool = False) -> Optional[ConceptNode]:
        if not node_id_or_name:
            return None
        key = node_id_or_name.strip()
        tomb_clause = "" if include_tombstoned else "AND tombstoned = 0"
        with self._lock:
            row = self._conn.execute(
                f"""
                SELECT * FROM concept_nodes
                WHERE (node_id = ? OR LOWER(canonical_name) = LOWER(?))
                {tomb_clause}
                ORDER BY tombstoned ASC, updated_at DESC
                LIMIT 1
                """,
                (key, key),
            ).fetchone()
        if not row:
            return None
        return self._row_to_concept(row)

    def list_concepts(
        self,
        include_tombstoned: bool = False,
        category: Optional[str] = None,
        pinned_only: bool = False,
    ) -> List[ConceptNode]:
        clauses: List[str] = []
        params: List[Any] = []
        if not include_tombstoned:
            clauses.append("tombstoned = 0")
        if category:
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if pinned_only:
            clauses.append("pinned = 1")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM concept_nodes {where_sql} ORDER BY pinned DESC, updated_at DESC, canonical_name ASC",
                tuple(params),
            ).fetchall()
        return [self._row_to_concept(r) for r in rows]

    def search_concepts_with_scores(
        self,
        query: str,
        limit: int = 20,
        include_tombstoned: bool = False,
        category: Optional[str] = None,
    ) -> List[Tuple[ConceptNode, float]]:
        """Search ConceptNodes using SQLite FTS5 BM25 ranking, returning (ConceptNode, bm25_score)."""
        q = (query or "").strip()
        lim = max(1, int(limit))
        with self._lock:
            if not q:
                return [
                    (n, 1.0 if n.pinned else 0.5)
                    for n in self.list_concepts(include_tombstoned=include_tombstoned, category=category)[:lim]
                ]

            fts_expr = self._fts_match_expression(q)
            if self._fts_enabled and fts_expr:
                clauses = ["concept_nodes_fts MATCH ?"]
                params: List[Any] = [fts_expr]
                if not include_tombstoned:
                    clauses.append("c.tombstoned = 0")
                if category:
                    clauses.append("LOWER(c.category) = LOWER(?)")
                    params.append(category.strip())
                params.append(lim)
                where_sql = " AND ".join(clauses)
                try:
                    rows = self._conn.execute(
                        f"""
                        SELECT c.*, bm25(concept_nodes_fts, 4.0, 1.5, 2.0, 1.0) AS fts_bm25
                        FROM concept_nodes_fts
                        JOIN concept_nodes AS c ON c.rowid = concept_nodes_fts.rowid
                        WHERE {where_sql}
                        ORDER BY fts_bm25 ASC, c.pinned DESC, c.confidence DESC, c.updated_at DESC
                        LIMIT ?
                        """,
                        tuple(params),
                    ).fetchall()
                    if rows:
                        q_lower = q.lower()
                        results: List[Tuple[ConceptNode, float]] = []
                        for r in rows:
                            node = self._row_to_concept(r)
                            raw_bm25 = float(r["fts_bm25"])
                            score = max(1e-6, -raw_bm25)
                            if q_lower == node.canonical_name.lower():
                                score += 0.25
                            results.append((node, round(score, 6)))
                        return results
                except sqlite3.OperationalError:
                    pass

            # Substring fallback (also handles pure-punctuation queries or FTS-disabled builds)
            q_lower = q.lower()
            candidates = self.list_concepts(include_tombstoned=include_tombstoned, category=category)
        scored_fallback: List[Tuple[ConceptNode, float]] = []
        for node in candidates:
            if (
                q_lower in node.canonical_name.lower()
                or q_lower in node.category.lower()
                or q_lower in node.active_value.lower()
                or q_lower in node.summary.lower()
                or q_lower in node.node_id.lower()
            ):
                bonus = 2.0 if q_lower in node.canonical_name.lower() else 1.0
                scored_fallback.append((node, bonus))
        scored_fallback.sort(key=lambda item: (item[1], item[0].pinned, item[0].updated_at), reverse=True)
        return scored_fallback[:lim]

    def search_concepts(
        self,
        query: str,
        limit: int = 20,
        include_tombstoned: bool = False,
        category: Optional[str] = None,
    ) -> List[ConceptNode]:
        """Search ConceptNodes via SQLite FTS5 BM25 ranking."""
        return [
            node
            for node, _ in self.search_concepts_with_scores(
                query=query,
                limit=limit,
                include_tombstoned=include_tombstoned,
                category=category,
            )
        ]

    def update_concept(
        self,
        node_id_or_name: str,
        new_value: str,
        summary: Optional[str] = None,
        confidence: float = 0.95,
        source_agent_id: str = "operator",
        provenance_type: str = "operator_crud",
        turn_id: int = 0,
        pinned: Optional[bool] = None,
        timestamp: Optional[float] = None,
        category: Optional[str] = None,
        canonical_name: Optional[str] = None,
    ) -> ConceptNode:
        with self._lock:
            existing = self.get_concept(node_id_or_name, include_tombstoned=True)
            if existing is None:
                raise KeyError(f"Concept not found: {node_id_or_name}")

            ts = timestamp if timestamp is not None else time.time()
            new_name = scrub_text(canonical_name.strip()) if (canonical_name and canonical_name.strip()) else existing.canonical_name
            new_category = (category.strip() if category and category.strip() else existing.category)
            if new_category.lower() == "secret":
                new_category = "secret"
                clean_value, new_summary = sanitize_secret_node_value(
                    new_name,
                    new_value,
                    summary if summary is not None else "",
                )
            else:
                clean_value = scrub_text(new_value)
                new_summary = scrub_text(summary) if summary is not None else scrub_text(f"{new_name}: {clean_value[:120]}")
            new_pinned = existing.pinned if pinned is None else bool(pinned)
            new_emb = compute_text_embedding(f"{new_name} {clean_value} {new_summary}")

            new_rev = BeliefRevision(
                revision_id=f"rev-{uuid.uuid4().hex[:10]}",
                node_id=existing.node_id,
                value=clean_value,
                confidence=confidence,
                source_agent_id=source_agent_id,
                provenance_type=provenance_type,
                turn_id=turn_id,
                valid_from=ts,
                valid_to=None,
                superseded_by=None,
            )

            # Find active revision(s) for this node and supersede them
            active_rows = self._conn.execute(
                "SELECT revision_id FROM belief_revisions WHERE node_id = ? AND valid_to IS NULL",
                (existing.node_id,),
            ).fetchall()

            if active_rows:
                for r in active_rows:
                    self._conn.execute(
                        """
                        UPDATE belief_revisions
                        SET valid_to = ?, superseded_by = ?
                        WHERE revision_id = ?
                        """,
                        (ts, new_rev.revision_id, r["revision_id"]),
                    )
            self.record_belief_revision(new_rev)

            self._conn.execute(
                """
                UPDATE concept_nodes
                SET canonical_name = ?,
                    category = ?,
                    active_value = ?,
                    summary = ?,
                    confidence = ?,
                    pinned = ?,
                    embedding_json = ?,
                    source_agent_id = ?,
                    updated_at = ?,
                    tombstoned = 0
                WHERE node_id = ?
                """,
                (
                    new_name,
                    new_category,
                    clean_value,
                    new_summary,
                    confidence,
                    1 if new_pinned else 0,
                    json.dumps(new_emb),
                    source_agent_id,
                    ts,
                    existing.node_id,
                ),
            )
            self._conn.commit()
            updated = self.get_concept(existing.node_id, include_tombstoned=True)
            assert updated is not None
            return updated

    def delete_concept(
        self,
        node_id_or_name: str,
        hard: bool = False,
        timestamp: Optional[float] = None,
    ) -> bool:
        with self._lock:
            existing = self.get_concept(node_id_or_name, include_tombstoned=True)
            if existing is None:
                return False

            ts = timestamp if timestamp is not None else time.time()
            if hard:
                self._conn.execute("DELETE FROM belief_revisions WHERE node_id = ?", (existing.node_id,))
                self._conn.execute(
                    "DELETE FROM relation_edges WHERE source_id = ? OR target_id = ?",
                    (existing.node_id, existing.node_id),
                )
                self._conn.execute("DELETE FROM conflict_events WHERE node_id = ?", (existing.node_id,))
                self._conn.execute("DELETE FROM concept_nodes WHERE node_id = ?", (existing.node_id,))
            else:
                self._conn.execute(
                    "UPDATE concept_nodes SET tombstoned = 1, updated_at = ? WHERE node_id = ?",
                    (ts, existing.node_id),
                )
                self._conn.execute(
                    "UPDATE belief_revisions SET valid_to = ? WHERE node_id = ? AND valid_to IS NULL",
                    (ts, existing.node_id),
                )
                self._conn.execute(
                    """
                    UPDATE relation_edges
                    SET valid_to = ?
                    WHERE (source_id = ? OR target_id = ?) AND valid_to IS NULL
                    """,
                    (ts, existing.node_id, existing.node_id),
                )
            self._conn.commit()
            return True

    def pin_concept(self, node_id_or_name: str, pinned: bool = True) -> Optional[ConceptNode]:
        with self._lock:
            existing = self.get_concept(node_id_or_name, include_tombstoned=True)
            if existing is None:
                return None
            self._conn.execute(
                "UPDATE concept_nodes SET pinned = ? WHERE node_id = ?",
                (1 if pinned else 0, existing.node_id),
            )
            self._conn.commit()
            return self.get_concept(existing.node_id, include_tombstoned=True)

    @staticmethod
    def _row_to_concept(row: sqlite3.Row) -> ConceptNode:
        try:
            emb = json.loads(row["embedding_json"] or "[]")
        except Exception:
            emb = []
        return ConceptNode(
            node_id=row["node_id"],
            canonical_name=row["canonical_name"],
            category=row["category"],
            active_value=row["active_value"],
            summary=row["summary"],
            confidence=float(row["confidence"]),
            pinned=bool(row["pinned"]),
            embedding=emb,
            source_agent_id=row["source_agent_id"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            tombstoned=bool(row["tombstoned"]),
        )

    # -------------------------------------------------------------------------
    # Edges
    # -------------------------------------------------------------------------

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
        source_agent_id: str = "system",
        timestamp: Optional[float] = None,
    ) -> RelationEdge:
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            # Allow passing canonical names or node_ids
            src_node = self.get_concept(source_id, include_tombstoned=True)
            tgt_node = self.get_concept(target_id, include_tombstoned=True)
            resolved_src = src_node.node_id if src_node else source_id
            resolved_tgt = tgt_node.node_id if tgt_node else target_id

            edge = RelationEdge(
                edge_id=f"edge-{uuid.uuid4().hex[:10]}",
                source_id=resolved_src,
                target_id=resolved_tgt,
                relation_type=relation_type,
                weight=weight,
                source_agent_id=source_agent_id,
                valid_from=ts,
                valid_to=None,
            )
            self._conn.execute(
                """
                INSERT INTO relation_edges (
                    edge_id, source_id, target_id, relation_type,
                    weight, source_agent_id, valid_from, valid_to
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.edge_id,
                    edge.source_id,
                    edge.target_id,
                    edge.relation_type,
                    edge.weight,
                    edge.source_agent_id,
                    edge.valid_from,
                    edge.valid_to,
                ),
            )
            self._conn.commit()
        return edge

    def list_edges(
        self,
        node_id: Optional[str] = None,
        active_only: bool = True,
    ) -> List[RelationEdge]:
        clauses: List[str] = []
        params: List[Any] = []
        if active_only:
            clauses.append("valid_to IS NULL")
        with self._lock:
            if node_id:
                concept = self.get_concept(node_id, include_tombstoned=True)
                resolved_id = concept.node_id if concept else node_id
                clauses.append("(source_id = ? OR target_id = ?)")
                params.extend([resolved_id, resolved_id])

            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"SELECT * FROM relation_edges {where_sql} ORDER BY valid_from ASC",
                tuple(params),
            ).fetchall()
        return [self._row_to_edge(r) for r in rows]

    def delete_edge(self, edge_id: str, hard: bool = False, timestamp: Optional[float] = None) -> bool:
        if not edge_id:
            return False
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            if hard:
                cur = self._conn.execute("DELETE FROM relation_edges WHERE edge_id = ?", (edge_id.strip(),))
            else:
                cur = self._conn.execute(
                    "UPDATE relation_edges SET valid_to = ? WHERE edge_id = ? AND valid_to IS NULL",
                    (ts, edge_id.strip()),
                )
            self._conn.commit()
        return (cur.rowcount or 0) > 0

    @staticmethod
    def _row_to_edge(row: sqlite3.Row) -> RelationEdge:
        return RelationEdge(
            edge_id=row["edge_id"],
            source_id=row["source_id"],
            target_id=row["target_id"],
            relation_type=row["relation_type"],
            weight=float(row["weight"]),
            source_agent_id=row["source_agent_id"],
            valid_from=float(row["valid_from"]),
            valid_to=float(row["valid_to"]) if row["valid_to"] is not None else None,
        )

    # -------------------------------------------------------------------------
    # Belief Revisions & Conflict Events
    # -------------------------------------------------------------------------

    def get_belief_history(self, node_id: str) -> List[BeliefRevision]:
        with self._lock:
            concept = self.get_concept(node_id, include_tombstoned=True)
            resolved_id = concept.node_id if concept else node_id
            rows = self._conn.execute(
                "SELECT * FROM belief_revisions WHERE node_id = ? ORDER BY valid_from ASC, rowid ASC",
                (resolved_id,),
            ).fetchall()
        return [self._row_to_revision(r) for r in rows]

    def list_revision_timestamps(self, since: Optional[float] = None) -> List[float]:
        """Return ``valid_from`` of every BeliefRevision (optionally since a timestamp), ascending.
        Used by the TUI LAKE pane for the revision count and ingest sparkline."""
        with self._lock:
            if since is None:
                rows = self._conn.execute("SELECT valid_from FROM belief_revisions ORDER BY valid_from ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT valid_from FROM belief_revisions WHERE valid_from >= ? ORDER BY valid_from ASC",
                    (float(since),),
                ).fetchall()
        return [float(r[0]) for r in rows]

    def record_belief_revision(self, revision: BeliefRevision) -> None:
        revision.value = scrub_text(revision.value)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO belief_revisions (
                    revision_id, node_id, value, confidence,
                    source_agent_id, provenance_type, turn_id,
                    valid_from, valid_to, superseded_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision.revision_id,
                    revision.node_id,
                    revision.value,
                    revision.confidence,
                    revision.source_agent_id,
                    revision.provenance_type,
                    revision.turn_id,
                    revision.valid_from,
                    revision.valid_to,
                    revision.superseded_by,
                ),
            )
            self._conn.commit()

    def supersede_revision(
        self,
        old_revision_id: str,
        new_revision: BeliefRevision,
        valid_to: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE belief_revisions
                SET valid_to = ?, superseded_by = ?
                WHERE revision_id = ?
                """,
                (valid_to, new_revision.revision_id, old_revision_id),
            )
            self.record_belief_revision(new_revision)
            self._conn.commit()

    @staticmethod
    def _row_to_revision(row: sqlite3.Row) -> BeliefRevision:
        return BeliefRevision(
            revision_id=row["revision_id"],
            node_id=row["node_id"],
            value=row["value"],
            confidence=float(row["confidence"]),
            source_agent_id=row["source_agent_id"],
            provenance_type=row["provenance_type"],
            turn_id=int(row["turn_id"]),
            valid_from=float(row["valid_from"]),
            valid_to=float(row["valid_to"]) if row["valid_to"] is not None else None,
            superseded_by=row["superseded_by"],
        )

    def record_conflict_event(self, event: ConflictResolutionEvent) -> None:
        event.reason = scrub_text(event.reason)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO conflict_events (
                    event_id, node_id, winning_revision_id, losing_revision_id,
                    winning_agent_id, losing_agent_id, winning_score, losing_score,
                    reason, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.node_id,
                    event.winning_revision_id,
                    event.losing_revision_id,
                    event.winning_agent_id,
                    event.losing_agent_id,
                    event.winning_score,
                    event.losing_score,
                    event.reason,
                    event.resolved_at,
                ),
            )
            self._conn.commit()

    def list_conflict_events(self, node_id: Optional[str] = None) -> List[ConflictResolutionEvent]:
        with self._lock:
            if node_id:
                concept = self.get_concept(node_id, include_tombstoned=True)
                resolved_id = concept.node_id if concept else node_id
                rows = self._conn.execute(
                    "SELECT * FROM conflict_events WHERE node_id = ? ORDER BY resolved_at DESC",
                    (resolved_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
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

    # -------------------------------------------------------------------------
    # Bitemporal Time-Travel Snapshot
    # -------------------------------------------------------------------------

    def snapshot(self, as_of: float) -> Dict[str, Any]:
        """
        Reconstruct the exact knowledge graph state at timestamp `as_of`.
        Finds all BeliefRevision rows where `valid_from <= as_of AND (valid_to IS NULL OR valid_to > as_of)`,
        reconstructs the corresponding ConceptNode states at that timestamp, and includes all
        RelationEdge rows valid at `as_of`.
        """
        with self._lock:
            rev_rows = self._conn.execute(
                """
                SELECT * FROM belief_revisions
                WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                ORDER BY valid_from ASC, rowid ASC
                """,
                (as_of, as_of),
            ).fetchall()

            active_revisions = [self._row_to_revision(r) for r in rev_rows]
            latest_rev_by_node: Dict[str, BeliefRevision] = {}
            for rev in active_revisions:
                latest_rev_by_node[rev.node_id] = rev

            reconstructed_nodes: List[ConceptNode] = []
            for nid, rev in latest_rev_by_node.items():
                base_node = self.get_concept(nid, include_tombstoned=True)
                if base_node is None:
                    continue
                summary_at_ts = f"{base_node.canonical_name}: {rev.value[:120]}"
                emb_at_ts = compute_text_embedding(f"{base_node.canonical_name} {rev.value} {summary_at_ts}")
                reconstructed_nodes.append(
                    ConceptNode(
                        node_id=base_node.node_id,
                        canonical_name=base_node.canonical_name,
                        category=base_node.category,
                        active_value=rev.value,
                        summary=summary_at_ts,
                        confidence=rev.confidence,
                        pinned=base_node.pinned,
                        embedding=emb_at_ts,
                        source_agent_id=rev.source_agent_id,
                        created_at=base_node.created_at,
                        updated_at=rev.valid_from,
                        tombstoned=False,
                    )
                )

            edge_rows = self._conn.execute(
                """
                SELECT * FROM relation_edges
                WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                ORDER BY valid_from ASC
                """,
                (as_of, as_of),
            ).fetchall()
        active_edges = [self._row_to_edge(r) for r in edge_rows]

        return {
            "as_of": as_of,
            "nodes": reconstructed_nodes,
            "concepts": reconstructed_nodes,
            "revisions": active_revisions,
            "edges": active_edges,
        }

    # -------------------------------------------------------------------------
    # Surrounding Chat Log & Session Turn Storage
    # -------------------------------------------------------------------------

    def record_chat_turns(self, agent_id: str, turns: Sequence[Dict[str, Any]]) -> int:
        """
        Persist secret-scrubbed conversational turns (`chat_turns`) for `agent_id`
        so inspecting any BeliefRevision or ConceptNode can show surrounding chat context.
        """
        if not agent_id or not turns:
            return 0

        stored = 0
        now_ts = time.time()
        with self._lock:
            for idx, item in enumerate(turns, start=1):
                if not isinstance(item, dict):
                    continue
                raw_content = str(item.get("content") or item.get("text") or item.get("message") or "").strip()
                if not raw_content:
                    continue
                cleaned = scrub_text(raw_content).strip()
                if not cleaned:
                    continue
                raw_tid = item.get("turn_id")
                if raw_tid is None:
                    raw_tid = item.get("step_index")
                try:
                    turn_id = int(raw_tid) if raw_tid is not None and int(raw_tid) > 0 else idx
                except (TypeError, ValueError):
                    turn_id = idx
                role = str(item.get("role") or "assistant").strip().lower()[:32] or "assistant"
                raw_ts = item.get("timestamp")
                try:
                    ts = float(raw_ts) if raw_ts is not None else now_ts
                except (TypeError, ValueError):
                    ts = now_ts
                meta_raw = {
                    k: v
                    for k, v in item.items()
                    if k not in ("turn_id", "step_index", "role", "content", "text", "message", "timestamp")
                }
                meta_json = json.dumps(scrub_metadata(meta_raw) if meta_raw else {})
                self._conn.execute(
                    """
                    INSERT INTO chat_turns (agent_id, turn_id, role, content, timestamp, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(agent_id, turn_id) DO UPDATE SET
                        role = excluded.role,
                        content = excluded.content,
                        timestamp = excluded.timestamp,
                        metadata_json = excluded.metadata_json
                    """,
                    (agent_id, turn_id, role, cleaned, ts, meta_json),
                )
                stored += 1

            if stored:
                self._conn.commit()
        return stored

    @staticmethod
    def _row_to_chat_turn(row: sqlite3.Row) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except Exception:
            meta = {}
        return {
            "agent_id": row["agent_id"],
            "turn_id": int(row["turn_id"]),
            "role": row["role"],
            "content": row["content"],
            "timestamp": float(row["timestamp"]),
            "step_type": str(meta.get("step_type") or ""),
            "metadata": meta,
        }

    def get_turn_context(self, agent_id: str, turn_id: int, window: int = 2) -> List[Dict[str, Any]]:
        """Return up to `window` turns before and after `turn_id` for `agent_id`, sorted ascending."""
        if not agent_id:
            return []
        w = max(0, int(window))
        tid = int(turn_id or 0)
        with self._lock:
            if tid <= 0:
                rows = self._conn.execute(
                    """
                    SELECT * FROM chat_turns
                    WHERE agent_id = ?
                    ORDER BY turn_id DESC
                    LIMIT ?
                    """,
                    (agent_id, w * 2 + 1),
                ).fetchall()
                return [self._row_to_chat_turn(r) for r in reversed(rows)]

            before_rows = self._conn.execute(
                """
                SELECT * FROM chat_turns
                WHERE agent_id = ? AND turn_id <= ?
                ORDER BY turn_id DESC
                LIMIT ?
                """,
                (agent_id, tid, w + 1),
            ).fetchall()
            after_rows = self._conn.execute(
                """
                SELECT * FROM chat_turns
                WHERE agent_id = ? AND turn_id > ?
                ORDER BY turn_id ASC
                LIMIT ?
                """,
                (agent_id, tid, w),
            ).fetchall()
        merged = list(reversed(before_rows)) + list(after_rows)
        return [self._row_to_chat_turn(r) for r in merged]

    def list_chat_turns(self, agent_id: str, after_turn: int = 0, limit: int = 200) -> List[Dict[str, Any]]:
        """List stored conversational turns for `agent_id` ordered ascending by `turn_id`."""
        if not agent_id:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM chat_turns
                WHERE agent_id = ? AND turn_id > ?
                ORDER BY turn_id ASC
                LIMIT ?
                """,
                (agent_id, max(0, int(after_turn)), max(1, int(limit))),
            ).fetchall()
        return [self._row_to_chat_turn(r) for r in rows]

    def list_turn_concepts(self, agent_id: str) -> Dict[int, List[str]]:
        """Map `turn_id -> [canonical_name, ...]` for concepts revised by `agent_id`."""
        if not agent_id:
            return {}
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT r.turn_id, n.canonical_name
                FROM belief_revisions r
                JOIN concept_nodes n ON r.node_id = n.node_id
                WHERE r.source_agent_id = ? AND n.tombstoned = 0
                ORDER BY r.turn_id ASC, r.rowid ASC
                """,
                (agent_id,),
            ).fetchall()
        mapping: Dict[int, List[str]] = {}
        for row in rows:
            tid = int(row["turn_id"])
            cname = str(row["canonical_name"])
            bucket = mapping.setdefault(tid, [])
            if cname not in bucket:
                bucket.append(cname)
        return mapping

    def list_agent_turn_revisions(
        self, agent_id: str, around_turn: int = 0, window: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Return nearby `belief_revisions` authored by `agent_id` as labeled `memory` trajectory
        entries when raw chat turns or transcript files are unavailable.
        """
        if not agent_id:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT r.turn_id, r.value, r.valid_from, n.canonical_name
                FROM belief_revisions r
                JOIN concept_nodes n ON r.node_id = n.node_id
                WHERE r.source_agent_id = ? AND n.tombstoned = 0
                ORDER BY r.turn_id ASC, r.rowid ASC
                """,
                (agent_id,),
            ).fetchall()
        if not rows:
            return []
        entries = [
            {
                "turn_id": int(r["turn_id"]),
                "role": "memory",
                "content": scrub_text(f"[{r['canonical_name']}] {r['value']}"),
                "timestamp": float(r["valid_from"]),
                "step_type": "belief_revision",
            }
            for r in rows
        ]
        if around_turn > 0 and len(entries) > window * 2 + 1:
            focus_i = min(range(len(entries)), key=lambda i: abs(entries[i]["turn_id"] - int(around_turn)))
            lo = max(0, focus_i - window)
            hi = min(len(entries), focus_i + window + 1)
            return entries[lo:hi]
        return entries

    def search_chat_turns(
        self,
        query: str,
        limit: int = 20,
        agent_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search stored conversational turns using SQLite FTS5 BM25 ranking."""
        q = (query or "").strip()
        if not q:
            return []
        lim = max(1, int(limit))
        with self._lock:
            fts_expr = self._fts_match_expression(q)
            if self._fts_enabled and fts_expr:
                clauses = ["chat_turns_fts MATCH ?"]
                params: List[Any] = [fts_expr]
                if agent_id:
                    clauses.append("ct.agent_id = ?")
                    params.append(agent_id.strip())
                params.append(lim)
                where_sql = " AND ".join(clauses)
                try:
                    rows = self._conn.execute(
                        f"""
                        SELECT ct.*, bm25(chat_turns_fts) AS fts_bm25
                        FROM chat_turns_fts
                        JOIN chat_turns AS ct ON ct.rowid = chat_turns_fts.rowid
                        WHERE {where_sql}
                        ORDER BY fts_bm25 ASC, ct.timestamp DESC
                        LIMIT ?
                        """,
                        tuple(params),
                    ).fetchall()
                    if rows:
                        out: List[Dict[str, Any]] = []
                        for r in rows:
                            item = self._row_to_chat_turn(r)
                            item["bm25_score"] = round(max(1e-6, -float(r["fts_bm25"])), 6)
                            out.append(item)
                        return out
                except sqlite3.OperationalError:
                    pass

            # Fallback scan if FTS5 is unavailable or pure punctuation query
            clauses = ["LOWER(content) LIKE ?"]
            params = [f"%{q.lower()}%"]
            if agent_id:
                clauses.append("agent_id = ?")
                params.append(agent_id.strip())
            params.append(lim)
            rows = self._conn.execute(
                f"SELECT * FROM chat_turns WHERE {' AND '.join(clauses)} ORDER BY timestamp DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        out = []
        for r in rows:
            item = self._row_to_chat_turn(r)
            item["bm25_score"] = 1.0
            out.append(item)
        return out
