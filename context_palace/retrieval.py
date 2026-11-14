"""
Dual-Direction Retrieval (Proactive Pull + Reactive Push) and Sidecar Capsule Injection
for the Federated Context Lake (context-palace).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import hashlib
import os
import re
import time

from context_palace.models import (
    AgentSession,
    ConceptNode,
    ContextCapsule,
    RelationEdge,
    compute_text_embedding,
    cosine_similarity,
    estimate_tokens,
)
from context_palace.secrets import (
    format_secret_block_line,
    parse_secret_block_value,
    scrub_text,
)

CAPSULE_START_MARKER = "<!-- CONTEXT_PALACE_CAPSULE_START -->"
CAPSULE_END_MARKER = "<!-- CONTEXT_PALACE_CAPSULE_END -->"


def default_capsule_dir() -> Path:
    """Return the canonical directory for per-agent Context Capsule sidecars."""
    override = os.environ.get("CONTEXT_PALACE_CAPSULE_DIR")
    if override:
        return Path(override).expanduser()
    return Path("~/.context_palace/capsules").expanduser()


def default_capsule_sidecar_path(agent_id: str) -> str:
    """Return the canonical sidecar Markdown path for `agent_id`."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", (agent_id or "default_agent").strip()).strip("._-") or "default_agent"
    return str(default_capsule_dir() / f"{safe}.md")


def extract_sidecar_capsule_block(target_path: str | Path) -> Optional[str]:
    """Return the `CONTEXT_PALACE_CAPSULE_START..END` block from `target_path`, or None if absent."""
    p = Path(target_path).expanduser()
    if not p.is_file():
        return None
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return None
    start_idx = raw.find(CAPSULE_START_MARKER)
    end_idx = raw.find(CAPSULE_END_MARKER)
    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        return raw[start_idx : end_idx + len(CAPSULE_END_MARKER)].strip()
    stripped = raw.strip()
    return stripped or None


def compute_capsule_digest(markdown_payload: str) -> str:
    """Hash a capsule's facts and relations, ignoring the volatile token-usage line."""
    text = (markdown_payload or "").strip()
    marker = "- **Active Facts"
    idx = text.find(marker)
    body = text[idx:] if idx != -1 else text
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def queue_session_capsule_inject(
    lake: Any,
    agent_id: str,
    *,
    markdown_payload: str,
    capsule_tokens: int,
    sidecar_path: Optional[str],
    reason: str,
    query: str = "",
) -> bool:
    """Persist pending capsule delivery metadata onto an existing session in `lake`."""
    if not agent_id or not hasattr(lake, "get_agent_session") or not hasattr(lake, "upsert_agent_session"):
        return False
    sess = lake.get_agent_session(agent_id)
    if sess is None:
        return False
    if not isinstance(sess.metadata, dict):
        sess.metadata = {}
    if sidecar_path:
        sess.metadata["capsule_sidecar_path"] = str(sidecar_path)
    sess.metadata["pending_capsule_inject"] = {
        "reason": reason,
        "query": query,
        "capsule_tokens": int(capsule_tokens),
        "digest": compute_capsule_digest(markdown_payload),
        "updated_at": time.time(),
    }
    lake.upsert_agent_session(sess)
    return True


def _coerce_node(raw: Any) -> ConceptNode:
    if isinstance(raw, ConceptNode):
        return raw
    if isinstance(raw, dict):
        return ConceptNode(
            node_id=str(raw.get("node_id", raw.get("id", ""))),
            canonical_name=str(raw.get("canonical_name", "")),
            category=str(raw.get("category", "entity")),
            active_value=str(raw.get("active_value", raw.get("value", ""))),
            summary=str(raw.get("summary", "")),
            confidence=float(raw.get("confidence", 0.9)),
            pinned=bool(raw.get("pinned", False)),
            embedding=list(raw.get("embedding", [])),
            source_agent_id=str(raw.get("source_agent_id", "system")),
            created_at=float(raw.get("created_at", 0.0)),
            updated_at=float(raw.get("updated_at", 0.0)),
            tombstoned=bool(raw.get("tombstoned", False)),
        )
    raise TypeError(f"Cannot coerce {type(raw)} to ConceptNode")


def _coerce_edge(raw: Any) -> RelationEdge:
    if isinstance(raw, RelationEdge):
        return raw
    if isinstance(raw, dict):
        return RelationEdge(
            edge_id=str(raw.get("edge_id", raw.get("id", ""))),
            source_id=str(raw.get("source_id", "")),
            target_id=str(raw.get("target_id", "")),
            relation_type=str(raw.get("relation_type", "depends_on")),
            weight=float(raw.get("weight", 1.0)),
            source_agent_id=str(raw.get("source_agent_id", "system")),
            valid_from=float(raw.get("valid_from", 0.0)),
            valid_to=raw.get("valid_to"),
        )
    raise TypeError(f"Cannot coerce {type(raw)} to RelationEdge")


class DualDirectionRetriever:
    """
    Executes both:
    1. Proactive Pull (Agent -> Lake): Subgraph retrieval with vector similarity, keyword matching,
       confidence weighting, pinned priority, and multi-hop graph traversal.
    2. Reactive Push (Lake -> Agent): Model-Window Adaptive Context Capsule construction and
       sidecar file injection.
    """

    def __init__(self, lake: Any) -> None:
        self.lake = lake

    def _load_graph(self, as_of: Optional[float] = None) -> Tuple[List[ConceptNode], List[RelationEdge]]:
        if as_of is not None and hasattr(self.lake, "snapshot"):
            snap = self.lake.snapshot(as_of=as_of)
            if isinstance(snap, dict):
                raw_nodes = snap.get("nodes", snap.get("concepts", []))
                raw_edges = snap.get("edges", snap.get("relations", []))
            elif isinstance(snap, (tuple, list)) and len(snap) == 2:
                raw_nodes, raw_edges = snap[0], snap[1]
            else:
                raw_nodes, raw_edges = [], []
            nodes = [_coerce_node(n) for n in raw_nodes]
            edges = [_coerce_edge(e) for e in raw_edges]
            nodes = [n for n in nodes if not n.tombstoned]
            edges = [e for e in edges if e.valid_to is None or e.valid_to > as_of]
            return nodes, edges

        raw_nodes = self.lake.list_concepts(include_tombstoned=False) if hasattr(self.lake, "list_concepts") else []
        raw_edges = self.lake.list_edges(active_only=True) if hasattr(self.lake, "list_edges") else []
        nodes = [_coerce_node(n) for n in raw_nodes if not getattr(n, "tombstoned", False)]
        edges = [_coerce_edge(e) for e in raw_edges]
        return nodes, edges

    def score_node(self, node: ConceptNode, query: str, query_vec: List[float], include_pinned: bool = True) -> float:
        """Compute composite relevance score for a ConceptNode against a query."""
        score = 0.0

        # 1. Pinned priority
        if include_pinned and node.pinned:
            score += 1.0

        # 2. Confidence weight
        score += float(node.confidence) * 0.1

        if query and query.strip():
            # 3. Cosine similarity
            node_text = f"{node.canonical_name} {node.category} {node.active_value} {node.summary}".strip()
            node_vec = node.embedding if node.embedding else compute_text_embedding(node_text)
            sim = cosine_similarity(query_vec, node_vec)
            score += max(0.0, sim)

            # 4. Keyword / substring match bonus
            q_lower = query.lower().strip()
            q_tokens = [t for t in re.split(r"\W+", q_lower) if len(t) >= 2]
            name_lower = node.canonical_name.lower()
            val_lower = node.active_value.lower()
            cat_lower = node.category.lower()
            sum_lower = node.summary.lower()

            if q_lower in name_lower:
                score += 0.65
            if q_lower in val_lower or q_lower in sum_lower:
                score += 0.45
            if q_lower in cat_lower:
                score += 0.30

            if q_tokens:
                matched_tokens = 0
                for tok in q_tokens:
                    if tok in name_lower:
                        score += 0.25
                        matched_tokens += 1
                    elif tok in val_lower or tok in sum_lower:
                        score += 0.15
                        matched_tokens += 1
                    elif tok in cat_lower:
                        score += 0.10
                        matched_tokens += 1
                score += (matched_tokens / len(q_tokens)) * 0.25

        return round(score, 6)

    def query_subgraph(
        self,
        query: str,
        top_k: int = 8,
        hops: int = 1,
        as_of: Optional[float] = None,
        include_pinned: bool = True,
    ) -> Tuple[List[ConceptNode], List[RelationEdge]]:
        """
        Proactive Pull (Agent -> Lake):
        Scores concepts by vector similarity, keyword match, confidence, and pinned flag,
        selects top_k seeds, and expands `hops` along incident edges.
        """
        nodes, edges = self._load_graph(as_of=as_of)
        if not nodes:
            return [], []

        node_by_id: Dict[str, ConceptNode] = {n.node_id: n for n in nodes}
        query_vec = compute_text_embedding(query) if query else []

        scored: List[Tuple[float, ConceptNode]] = [
            (self.score_node(n, query, query_vec, include_pinned=include_pinned), n)
            for n in nodes
        ]
        scored.sort(key=lambda pair: (pair[0], pair[1].confidence, pair[1].updated_at), reverse=True)

        seed_count = max(1, top_k) if top_k > 0 else 0
        seed_nodes = [n for _, n in scored[:seed_count]]
        selected_ids: Set[str] = {n.node_id for n in seed_nodes}

        # Multi-hop graph expansion along incident edges
        frontier: Set[str] = set(selected_ids)
        for _ in range(max(0, hops)):
            if not frontier:
                break
            next_frontier: Set[str] = set()
            for edge in edges:
                if edge.source_id in frontier and edge.target_id in node_by_id and edge.target_id not in selected_ids:
                    selected_ids.add(edge.target_id)
                    next_frontier.add(edge.target_id)
                elif edge.target_id in frontier and edge.source_id in node_by_id and edge.source_id not in selected_ids:
                    selected_ids.add(edge.source_id)
                    next_frontier.add(edge.source_id)
            frontier = next_frontier

        # Preserve relevance ordering: seeds first in score order, then expanded neighbors by score
        score_map: Dict[str, float] = {n.node_id: sc for sc, n in scored}
        seed_id_set = {n.node_id for n in seed_nodes}
        selected_nodes = sorted(
            [node_by_id[nid] for nid in selected_ids if nid in node_by_id],
            key=lambda n: (
                1 if (include_pinned and n.pinned) else 0,
                1 if n.node_id in seed_id_set else 0,
                score_map.get(n.node_id, 0.0),
                n.confidence,
            ),
            reverse=True,
        )

        induced_edges = [
            e for e in edges if e.source_id in selected_ids and e.target_id in selected_ids
        ]

        return selected_nodes, induced_edges

    def _render_capsule_markdown(
        self,
        session: AgentSession,
        packed_nodes: List[ConceptNode],
        packed_edges: List[RelationEdge],
        node_name_by_id: Dict[str, str],
    ) -> str:
        lines = [
            CAPSULE_START_MARKER,
            f"### Federated Context Capsule (`{session.agent_id}` | Model: `{session.model_id}`)",
            (
                f"- **Model Window:** `{session.used_tokens:,} / {session.max_context_tokens:,} tokens "
                f"({session.utilization_pct:.1f}%)` | **Headroom:** `{session.remaining_headroom:,} tokens`"
            ),
            f"- **Active Facts ({len(packed_nodes)} nodes, {len(packed_edges)} edges):**",
        ]
        meta = session.metadata if isinstance(getattr(session, "metadata", None), dict) else {}
        fidelity = meta.get("injected_fidelity") if isinstance(meta.get("injected_fidelity"), dict) else {}
        for n in packed_nodes:
            pin_badge = "[PINNED] " if n.pinned else ""
            if n.category == "secret" or parse_secret_block_value(n.active_value) is not None:
                handle_line = format_secret_block_line(n)
                lines.append(
                    f"  - {pin_badge}**{n.canonical_name}** [`secret`]: {handle_line} "
                    f"*(conf={n.confidence:.2f}, src={n.source_agent_id})*"
                )
                continue
            if fidelity.get(n.canonical_name) == "summary":
                # Summary-fidelity drop: only the short topic + plain-English line, never the full value.
                from context_palace.summarizer import summarize_concept

                info = summarize_concept(n.canonical_name, n.active_value, n.summary, n.category)
                lines.append(
                    f"  - {pin_badge}**{n.canonical_name}** [`{n.category}`] (summary): "
                    f"{info['short_topic']} — {info['plain_english']} "
                    f"*(conf={n.confidence:.2f}, src={n.source_agent_id})*"
                )
                continue
            clean_val = scrub_text(n.active_value)
            clean_sum = scrub_text(n.summary) if n.summary else ""
            summary_suffix = f" ({clean_sum})" if clean_sum and clean_sum != clean_val else ""
            lines.append(
                f"  - {pin_badge}**{n.canonical_name}** [`{n.category}`]: {clean_val}{summary_suffix} "
                f"*(conf={n.confidence:.2f}, src={n.source_agent_id})*"
            )
        if packed_edges:
            lines.append("- **Relations:**")
            for e in packed_edges:
                src_name = node_name_by_id.get(e.source_id, e.source_id)
                tgt_name = node_name_by_id.get(e.target_id, e.target_id)
                lines.append(f"  - `{src_name}` --[{e.relation_type}]--> `{tgt_name}`")
        lines.append(CAPSULE_END_MARKER)
        return scrub_text("\n".join(lines))

    def build_context_capsule(
        self,
        session: AgentSession,
        task_query: str = "",
        budget_tokens: Optional[int] = None,
        raw_history_tokens: Optional[int] = None,
        as_of: Optional[float] = None,
    ) -> ContextCapsule:
        """
        Reactive Push (Lake -> Agent) with Model-Window Adaptive Budgeting.
        Packs pinned and highest-relevance concepts + induced edges within `allocated_budget` tokens.
        """
        allocated_budget = (
            budget_tokens if budget_tokens is not None else session.adaptive_capsule_budget()
        )
        candidate_nodes, candidate_edges = self.query_subgraph(
            query=task_query,
            top_k=20,
            hops=1,
            as_of=as_of,
            include_pinned=True,
        )

        meta = session.metadata if isinstance(getattr(session, "metadata", None), dict) else {}
        injected_names = [str(x).strip() for x in (meta.get("injected_concepts") or []) if str(x).strip()]
        injected_nodes: List[ConceptNode] = []
        seen_injected: Set[str] = set()
        if injected_names:
            for name in injected_names:
                raw_node = None
                if hasattr(self.lake, "get_concept"):
                    try:
                        raw_node = self.lake.get_concept(name)
                    except TypeError:
                        raw_node = self.lake.get_concept(name)
                if raw_node is None:
                    continue
                coerced = _coerce_node(raw_node)
                if coerced.tombstoned or coerced.node_id in seen_injected:
                    continue
                seen_injected.add(coerced.node_id)
                injected_nodes.append(coerced)

        query_vec = compute_text_embedding(task_query) if task_query else []
        ranked_subgraph = sorted(
            [n for n in candidate_nodes if n.node_id not in seen_injected],
            key=lambda n: (
                1 if n.pinned else 0,
                self.score_node(n, task_query, query_vec, include_pinned=True),
                n.confidence,
            ),
            reverse=True,
        )
        ordered_candidates = [*injected_nodes, *ranked_subgraph]

        if injected_nodes:
            _, all_edges = self._load_graph(as_of=as_of)
            cand_ids = {n.node_id for n in ordered_candidates}
            edge_by_id = {e.edge_id: e for e in candidate_edges}
            for e in all_edges:
                if e.source_id in cand_ids and e.target_id in cand_ids and e.edge_id not in edge_by_id:
                    edge_by_id[e.edge_id] = e
            candidate_edges = list(edge_by_id.values())

        node_name_by_id: Dict[str, str] = {n.node_id: n.canonical_name for n in ordered_candidates}
        packed_nodes: List[ConceptNode] = []
        packed_edges: List[RelationEdge] = []
        packed_ids: Set[str] = set()

        for node in ordered_candidates:
            trial_nodes = packed_nodes + [node]
            trial_ids = packed_ids | {node.node_id}
            trial_edges = [
                e for e in candidate_edges if e.source_id in trial_ids and e.target_id in trial_ids
            ]
            trial_md = self._render_capsule_markdown(session, trial_nodes, trial_edges, node_name_by_id)
            trial_tokens = estimate_tokens(trial_md)

            if trial_tokens <= allocated_budget or not packed_nodes:
                # Always allow at least the first highest-priority node if budget > 0 and it fits or is minimal
                if trial_tokens > allocated_budget and packed_nodes:
                    break
                if trial_tokens <= allocated_budget:
                    packed_nodes = trial_nodes
                    packed_ids = trial_ids
                    packed_edges = trial_edges
                else:
                    # Try adding the node without edges if edges pushed it over budget
                    trial_md_no_edges = self._render_capsule_markdown(
                        session, trial_nodes, packed_edges, node_name_by_id
                    )
                    if estimate_tokens(trial_md_no_edges) <= allocated_budget:
                        packed_nodes = trial_nodes
                        packed_ids = trial_ids
                    elif not packed_nodes:
                        # Truncate active_value to fit tight budget so capsule is still valid
                        truncated_node = ConceptNode(
                            node_id=node.node_id,
                            canonical_name=node.canonical_name,
                            category=node.category,
                            active_value=node.active_value[:64],
                            summary="",
                            confidence=node.confidence,
                            pinned=node.pinned,
                            embedding=node.embedding,
                            source_agent_id=node.source_agent_id,
                            created_at=node.created_at,
                            updated_at=node.updated_at,
                            tombstoned=node.tombstoned,
                        )
                        packed_nodes = [truncated_node]
                        packed_ids = {truncated_node.node_id}
                        break
                    else:
                        break

        markdown_payload = scrub_text(
            self._render_capsule_markdown(
                session, packed_nodes, packed_edges, node_name_by_id
            )
        )
        capsule_tokens = estimate_tokens(markdown_payload)
        raw_equiv = (
            raw_history_tokens
            if raw_history_tokens is not None
            else max(session.used_tokens, capsule_tokens * 12, 2000)
        )
        token_reduction_pct = round(
            max(0.0, (1.0 - (capsule_tokens / max(1, raw_equiv))) * 100.0), 2
        )

        return ContextCapsule(
            target_agent_id=session.agent_id,
            target_model_id=session.model_id,
            max_context_tokens=session.max_context_tokens,
            remaining_headroom=session.remaining_headroom,
            allocated_budget_tokens=allocated_budget,
            capsule_tokens=capsule_tokens,
            raw_history_tokens_equivalent=raw_equiv,
            token_reduction_pct=token_reduction_pct,
            nodes=packed_nodes,
            edges=packed_edges,
            markdown_payload=markdown_payload,
            as_of_timestamp=as_of,
        )

    def inject_into_sidecar(self, capsule: ContextCapsule, target_path: str) -> str:
        """
        Idempotently creates or updates `target_path` (e.g. `.context_capsule.md` or `AGENTS.md`).
        If `<!-- CONTEXT_PALACE_CAPSULE_START -->` ... `<!-- CONTEXT_PALACE_CAPSULE_END -->`
        already exists in the file, replaces that block in-place; otherwise appends it cleanly.
        """
        path = Path(target_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = scrub_text(capsule.markdown_payload.strip())

        if path.exists():
            existing = path.read_text(encoding="utf-8")
            start_idx = existing.find(CAPSULE_START_MARKER)
            end_idx = existing.find(CAPSULE_END_MARKER)
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                end_pos = end_idx + len(CAPSULE_END_MARKER)
                updated = existing[:start_idx] + payload + existing[end_pos:]
            else:
                sep = "\n\n" if existing and not existing.endswith("\n\n") else ""
                if existing and existing.endswith("\n") and not existing.endswith("\n\n"):
                    sep = "\n"
                updated = f"{existing}{sep}{payload}\n"
        else:
            updated = f"{payload}\n"

        path.write_text(updated, encoding="utf-8")
        return updated
