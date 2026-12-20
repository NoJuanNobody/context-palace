"""
Dual-Direction Retrieval (Proactive Pull + Reactive Push) and Sidecar Capsule Injection
for the Federated Context Lake (context-palace).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import hashlib
import math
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


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize identifiers, CamelCase words, alphanumeric codes, and prose for Okapi BM25."""
    if not text:
        return []
    tokens: List[str] = []
    for chunk in re.findall(r"[A-Za-z0-9]+", text):
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", chunk)
        spaced = re.sub(r"([A-Z]{2,})([A-Z][a-z])", r"\1 \2", spaced)
        for part in spaced.split():
            low = part.lower()
            if len(low) >= 2 or low.isdigit():
                tokens.append(low)
    return tokens


class BM25Index:
    """
    Okapi BM25 ranker supporting field-weighted ConceptNodes and generic text documents.

    Uses standard Robertson-Sparck Jones IDF with Lucene +1 stabilization and dynamic
    document-length normalization `K(d) = k1 * (1 - b + b * |d| / avgdl)`.
    """

    DEFAULT_FIELD_WEIGHTS: Dict[str, float] = {
        "canonical_name": 2.5,
        "category": 1.2,
        "active_value": 1.5,
        "summary": 1.0,
    }

    def __init__(
        self,
        corpus: Sequence[Tuple[str, Sequence[Tuple[str, float]]]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_tf: Dict[str, Dict[str, float]] = {}
        self.doc_lengths: Dict[str, float] = {}
        self.df: Dict[str, int] = {}

        total_length = 0.0
        for doc_id, weighted_fields in corpus:
            tf_map: Dict[str, float] = {}
            doc_len = 0.0
            seen_terms: Set[str] = set()
            for field_text, weight in weighted_fields:
                w = float(weight)
                if w <= 0.0 or not field_text:
                    continue
                toks = tokenize_for_bm25(field_text)
                if not toks:
                    continue
                counts = Counter(toks)
                doc_len += len(toks) * w
                for term, cnt in counts.items():
                    tf_map[term] = tf_map.get(term, 0.0) + (cnt * w)
                    seen_terms.add(term)
            self.doc_tf[doc_id] = tf_map
            self.doc_lengths[doc_id] = doc_len
            total_length += doc_len
            for term in seen_terms:
                self.df[term] = self.df.get(term, 0) + 1

        self.num_docs = len(self.doc_tf)
        self.avgdl = (total_length / self.num_docs) if self.num_docs > 0 else 1.0
        if self.avgdl <= 0.0:
            self.avgdl = 1.0

    @classmethod
    def from_nodes(
        cls,
        nodes: Sequence[ConceptNode],
        k1: float = 1.2,
        b: float = 0.75,
        field_weights: Optional[Dict[str, float]] = None,
    ) -> "BM25Index":
        """Build an Okapi BM25 index over a sequence of `ConceptNode` objects."""
        weights = field_weights or cls.DEFAULT_FIELD_WEIGHTS
        corpus: List[Tuple[str, List[Tuple[str, float]]]] = []
        for node in nodes:
            corpus.append(
                (
                    node.node_id,
                    [
                        (node.canonical_name, weights.get("canonical_name", 2.5)),
                        (node.category, weights.get("category", 1.2)),
                        (node.active_value, weights.get("active_value", 1.5)),
                        (node.summary, weights.get("summary", 1.0)),
                    ],
                )
            )
        return cls(corpus=corpus, k1=k1, b=b)

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[Tuple[str, str]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> "BM25Index":
        """Build an Okapi BM25 index over `(doc_id, text)` pairs."""
        corpus = [(doc_id, [(text, 1.0)]) for doc_id, text in documents]
        return cls(corpus=corpus, k1=k1, b=b)

    def idf(self, term: str) -> float:
        """Compute non-negative Robertson-Sparck Jones BM25 IDF."""
        df = self.df.get(term, 0)
        if self.num_docs <= 0 or df <= 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score_breakdown(
        self,
        query: str,
        doc_id: str,
        k1: Optional[float] = None,
        b: Optional[float] = None,
    ) -> Tuple[float, List[str]]:
        """Return `(bm25_score, matched_terms)` for `doc_id` against `query`."""
        tf_map = self.doc_tf.get(doc_id)
        if not tf_map or not query:
            return 0.0, []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return 0.0, []

        k1_val = self.k1 if k1 is None else float(k1)
        b_val = self.b if b is None else float(b)
        dl = self.doc_lengths.get(doc_id, 0.0)
        norm_len = k1_val * (1.0 - b_val + b_val * (dl / self.avgdl)) if self.avgdl > 0.0 else k1_val

        score = 0.0
        matched: List[str] = []
        seen_matched: Set[str] = set()
        for q_term in q_tokens:
            tf = tf_map.get(q_term, 0.0)
            if tf <= 0.0:
                continue
            idf_val = self.idf(q_term)
            if idf_val <= 0.0:
                continue
            denom = tf + norm_len
            if denom > 0.0:
                score += idf_val * ((tf * (k1_val + 1.0)) / denom)
            if q_term not in seen_matched:
                seen_matched.add(q_term)
                matched.append(q_term)

        return round(score, 6), matched

    def score(
        self,
        query: str,
        doc_id: str,
        k1: Optional[float] = None,
        b: Optional[float] = None,
    ) -> float:
        """Compute scalar Okapi BM25 score for `doc_id` against `query`."""
        val, _ = self.score_breakdown(query, doc_id, k1=k1, b=b)
        return val

    def search(
        self,
        query: str,
        top_k: int = 20,
        k1: Optional[float] = None,
        b: Optional[float] = None,
    ) -> List[Tuple[str, float, List[str]]]:
        """Rank indexed documents by BM25 score descending."""
        results: List[Tuple[str, float, List[str]]] = []
        for doc_id in self.doc_tf:
            val, terms = self.score_breakdown(query, doc_id, k1=k1, b=b)
            if val > 0.0:
                results.append((doc_id, val, terms))
        results.sort(key=lambda item: item[1], reverse=True)
        return results[: max(0, int(top_k))]


@dataclass
class RetrievalHit:
    """Single scored ConceptNode returned by BM25 / GraphRAG search."""

    node: ConceptNode
    score: float
    bm25_score: float = 0.0
    cosine_score: float = 0.0
    ppr_score: float = 0.0
    matched_terms: List[str] = field(default_factory=list)
    is_seed: bool = False
    hop_distance: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node.node_id,
            "canonical_name": self.node.canonical_name,
            "category": self.node.category,
            "active_value": self.node.active_value,
            "summary": self.node.summary,
            "confidence": self.node.confidence,
            "pinned": self.node.pinned,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 6),
            "cosine_score": round(self.cosine_score, 6),
            "ppr_score": round(self.ppr_score, 6),
            "matched_terms": list(self.matched_terms),
            "is_seed": self.is_seed,
            "hop_distance": self.hop_distance,
        }


@dataclass
class GraphCommunity:
    """Local subgraph community extracted around an anchor seed node."""

    community_id: str
    anchor_node_id: str
    anchor_name: str
    node_ids: List[str]
    edge_ids: List[str]
    score: float
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "community_id": self.community_id,
            "anchor_node_id": self.anchor_node_id,
            "anchor_name": self.anchor_name,
            "node_ids": list(self.node_ids),
            "edge_ids": list(self.edge_ids),
            "score": round(self.score, 6),
            "summary": self.summary,
        }


@dataclass
class GraphPath:
    """Weighted relational path connecting a matched seed node to a graph neighbor."""

    source_id: str
    target_id: str
    hops: int
    weight: float
    path_description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "hops": self.hops,
            "weight": round(self.weight, 6),
            "path_description": self.path_description,
        }


@dataclass
class GraphRAGResult:
    """Structured output of a BM25 + GraphRAG memory retrieval query."""

    query: str
    mode: str
    k1: float
    b: float
    alpha: float
    hits: List[RetrievalHit]
    nodes: List[ConceptNode]
    edges: List[RelationEdge]
    communities: List[GraphCommunity] = field(default_factory=list)
    paths: List[GraphPath] = field(default_factory=list)
    chat_turns: List[Dict[str, Any]] = field(default_factory=list)
    context_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "k1": self.k1,
            "b": self.b,
            "alpha": self.alpha,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "turn_count": len(self.chat_turns),
            "hits": [h.to_dict() for h in self.hits],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "communities": [c.to_dict() for c in self.communities],
            "paths": [p.to_dict() for p in self.paths],
            "chat_turns": list(self.chat_turns),
            "context_text": self.context_text,
        }


class DualDirectionRetriever:
    """
    Executes both:
    1. Proactive Pull (Agent -> Lake): Subgraph retrieval with vector similarity, keyword matching,
       confidence weighting, pinned priority, and multi-hop graph traversal.
    2. Reactive Push (Lake -> Agent): Model-Window Adaptive Context Capsule construction and
       sidecar file injection.
    """

    DEFAULT_BM25_K1: float = 1.2
    DEFAULT_BM25_B: float = 0.75
    DEFAULT_PPR_ALPHA: float = 0.85

    def __init__(self, lake: Any) -> None:
        self.lake = lake

    def _load_graph(
        self,
        as_of: Optional[float] = None,
        include_tombstoned: bool = False,
        category: Optional[str] = None,
    ) -> Tuple[List[ConceptNode], List[RelationEdge]]:
        cat_filter = category.strip().lower() if category else None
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
            if not include_tombstoned:
                nodes = [n for n in nodes if not n.tombstoned]
            if cat_filter:
                nodes = [n for n in nodes if n.category.lower() == cat_filter]
            edges = [e for e in edges if e.valid_to is None or e.valid_to > as_of]
            return nodes, edges

        if hasattr(self.lake, "list_concepts"):
            try:
                raw_nodes = self.lake.list_concepts(include_tombstoned=include_tombstoned)
            except TypeError:
                raw_nodes = self.lake.list_concepts()
        else:
            raw_nodes = []
        raw_edges = self.lake.list_edges(active_only=True) if hasattr(self.lake, "list_edges") else []
        nodes = [
            _coerce_node(n)
            for n in raw_nodes
            if (include_tombstoned or not getattr(n, "tombstoned", False))
        ]
        if cat_filter:
            nodes = [n for n in nodes if n.category.lower() == cat_filter]
        edges = [_coerce_edge(e) for e in raw_edges]
        return nodes, edges

    @staticmethod
    def _keyword_match_bonus(node: ConceptNode, query: str) -> float:
        """Compute exact phrase and token containment bonus."""
        q_lower = (query or "").lower().strip()
        if not q_lower:
            return 0.0
        q_tokens = tokenize_for_bm25(q_lower)
        name_lower = node.canonical_name.lower()
        val_lower = node.active_value.lower()
        cat_lower = node.category.lower()
        sum_lower = node.summary.lower()

        bonus = 0.0
        if q_lower in name_lower:
            bonus += 0.65
        if q_lower in val_lower or q_lower in sum_lower:
            bonus += 0.45
        if q_lower in cat_lower:
            bonus += 0.30

        if q_tokens:
            matched_tokens = 0
            for tok in q_tokens:
                if tok in name_lower:
                    bonus += 0.20
                    matched_tokens += 1
                elif tok in val_lower or tok in sum_lower:
                    bonus += 0.12
                    matched_tokens += 1
                elif tok in cat_lower:
                    bonus += 0.08
                    matched_tokens += 1
            bonus += (matched_tokens / len(q_tokens)) * 0.20
        return bonus

    def score_node(
        self,
        node: ConceptNode,
        query: str,
        query_vec: List[float],
        include_pinned: bool = True,
        *,
        bm25_score: float = 0.0,
        bm25_max: float = 0.0,
        ppr_score: float = 0.0,
        mode: str = "hybrid",
    ) -> float:
        """Compute composite relevance score (BM25 + 64d cosine + PPR + confidence + pinned)."""
        mode_norm = (mode or "hybrid").strip().lower()
        bm25_norm = (bm25_score / bm25_max) if bm25_max > 0.0 else (math.tanh(bm25_score / 2.5) if bm25_score > 0.0 else 0.0)

        if mode_norm == "bm25":
            pin_bonus = 0.05 if (include_pinned and node.pinned) else 0.0
            conf_bonus = float(node.confidence) * 0.01
            return round(bm25_score + pin_bonus + conf_bonus, 6)

        score = 0.0
        if include_pinned and node.pinned:
            score += 2.0
        score += float(node.confidence) * 0.1

        if query and query.strip():
            node_text = f"{node.canonical_name} {node.category} {node.active_value} {node.summary}".strip()
            node_vec = node.embedding if node.embedding else compute_text_embedding(node_text)
            sim = cosine_similarity(query_vec, node_vec) if query_vec else 0.0
            cos_pos = max(0.0, sim)

            if mode_norm == "cosine":
                score += cos_pos
            else:
                score += cos_pos * 0.85
                score += bm25_norm * 1.15
                score += self._keyword_match_bonus(node, query) * 0.75

        if ppr_score > 0.0 and mode_norm in ("hybrid", "graphrag"):
            score += ppr_score * 1.25

        return round(score, 6)

    @staticmethod
    def _build_adjacency(
        nodes: Sequence[ConceptNode],
        edges: Sequence[RelationEdge],
    ) -> Dict[str, List[Tuple[str, float, RelationEdge]]]:
        """Build undirected weighted adjacency list restricted to active node IDs."""
        valid_ids: Set[str] = {n.node_id for n in nodes}
        adj: Dict[str, List[Tuple[str, float, RelationEdge]]] = {nid: [] for nid in valid_ids}
        for edge in edges:
            if edge.source_id in valid_ids and edge.target_id in valid_ids and edge.source_id != edge.target_id:
                w = max(0.01, float(edge.weight))
                adj[edge.source_id].append((edge.target_id, w, edge))
                adj[edge.target_id].append((edge.source_id, w, edge))
        return adj

    @classmethod
    def _personalized_pagerank(
        cls,
        nodes: Sequence[ConceptNode],
        edges: Sequence[RelationEdge],
        personalization: Dict[str, float],
        alpha: float = 0.85,
        iterations: int = 25,
    ) -> Dict[str, float]:
        """
        Compute weighted Personalized PageRank over active ConceptNodes and RelationEdges.
        With damping `alpha`, each step transitions along weighted edges with probability `alpha`
        and teleports back to the seed personalization distribution with probability `(1 - alpha)`.
        """
        if not nodes:
            return {}
        adj = cls._build_adjacency(nodes, edges)
        node_ids = [n.node_id for n in nodes]
        total_p = sum(max(0.0, float(personalization.get(nid, 0.0))) for nid in node_ids)
        if total_p <= 0.0:
            uniform = 1.0 / len(node_ids)
            p_vec = {nid: uniform for nid in node_ids}
        else:
            p_vec = {nid: max(0.0, float(personalization.get(nid, 0.0))) / total_p for nid in node_ids}

        out_weight: Dict[str, float] = {
            nid: sum(w for _, w, _ in adj[nid]) for nid in node_ids
        }

        alpha_clamped = min(0.99, max(0.0, float(alpha)))
        ranks = dict(p_vec)
        for _ in range(max(1, int(iterations))):
            new_ranks = {nid: (1.0 - alpha_clamped) * p_vec[nid] for nid in node_ids}
            dangling_mass = 0.0
            for u in node_ids:
                ru = ranks[u]
                if ru <= 0.0:
                    continue
                total_w = out_weight[u]
                if total_w <= 0.0:
                    dangling_mass += ru
                else:
                    share = alpha_clamped * ru / total_w
                    for v, w, _ in adj[u]:
                        new_ranks[v] += share * w
            if dangling_mass > 0.0:
                for nid in node_ids:
                    new_ranks[nid] += alpha_clamped * dangling_mass * p_vec[nid]
            ranks = new_ranks

        return ranks

    @classmethod
    def _hop_distances_and_paths(
        cls,
        nodes: Sequence[ConceptNode],
        edges: Sequence[RelationEdge],
        seed_ids: Sequence[str],
        hops: int,
    ) -> Tuple[Dict[str, int], List[GraphPath]]:
        """Run weighted multi-hop BFS from seeds, recording minimum hop distance and GraphPaths."""
        node_by_id = {n.node_id: n for n in nodes}
        adj = cls._build_adjacency(nodes, edges)
        distances: Dict[str, int] = {}
        parent_edge: Dict[str, Tuple[str, RelationEdge]] = {}
        queue: deque[str] = deque()

        for sid in seed_ids:
            if sid in node_by_id and sid not in distances:
                distances[sid] = 0
                queue.append(sid)

        max_hops = max(0, int(hops))
        while queue:
            u = queue.popleft()
            dist = distances[u]
            if dist >= max_hops:
                continue
            neighbors = sorted(adj.get(u, []), key=lambda item: item[1], reverse=True)
            for v, _, edge in neighbors:
                if v not in distances:
                    distances[v] = dist + 1
                    parent_edge[v] = (u, edge)
                    queue.append(v)

        paths: List[GraphPath] = []
        for target_id, dist in distances.items():
            if dist <= 0:
                continue
            chain: List[Tuple[str, RelationEdge, str]] = []
            cur = target_id
            while cur in parent_edge:
                prev, edge = parent_edge[cur]
                chain.append((prev, edge, cur))
                cur = prev
            chain.reverse()
            source_id = chain[0][0]
            min_w = min(max(0.0, e.weight) for _, e, _ in chain)
            segs: List[str] = [node_by_id[source_id].canonical_name]
            for _, edge, nxt in chain:
                segs.append(f"-[{edge.relation_type}]-> {node_by_id[nxt].canonical_name}")
            paths.append(
                GraphPath(
                    source_id=source_id,
                    target_id=target_id,
                    hops=dist,
                    weight=min_w,
                    path_description=" ".join(segs),
                )
            )
        paths.sort(key=lambda p: (p.hops, -p.weight))
        return distances, paths

    @classmethod
    def _extract_communities(
        cls,
        nodes: Sequence[ConceptNode],
        edges: Sequence[RelationEdge],
        score_map: Dict[str, float],
    ) -> List[GraphCommunity]:
        """Group retrieved nodes into connected subgraph communities anchored by top-scoring node."""
        if not nodes:
            return []
        node_by_id = {n.node_id: n for n in nodes}
        adj = cls._build_adjacency(nodes, edges)
        visited: Set[str] = set()
        communities: List[GraphCommunity] = []

        ordered = sorted(nodes, key=lambda n: score_map.get(n.node_id, 0.0), reverse=True)
        for root in ordered:
            if root.node_id in visited:
                continue
            comp_ids: List[str] = []
            stack = [root.node_id]
            visited.add(root.node_id)
            while stack:
                cur = stack.pop()
                comp_ids.append(cur)
                for nbr, _, _ in adj.get(cur, []):
                    if nbr not in visited:
                        visited.add(nbr)
                        stack.append(nbr)
            comp_set = set(comp_ids)
            comp_edges = [e for e in edges if e.source_id in comp_set and e.target_id in comp_set]
            anchor = max(
                (node_by_id[nid] for nid in comp_ids),
                key=lambda n: score_map.get(n.node_id, 0.0),
            )
            member_names = [
                node_by_id[nid].canonical_name
                for nid in sorted(comp_ids, key=lambda i: score_map.get(i, 0.0), reverse=True)
            ]
            rel_labels = sorted({e.relation_type for e in comp_edges})
            rel_note = f" via {', '.join(rel_labels)}" if rel_labels else ""
            communities.append(
                GraphCommunity(
                    community_id=f"comm-{len(communities) + 1}",
                    anchor_node_id=anchor.node_id,
                    anchor_name=anchor.canonical_name,
                    node_ids=comp_ids,
                    edge_ids=[e.edge_id for e in comp_edges],
                    score=score_map.get(anchor.node_id, 0.0),
                    summary=f"{anchor.canonical_name} ({len(comp_ids)} concepts{rel_note}): {', '.join(member_names[:5])}",
                )
            )
        communities.sort(key=lambda c: c.score, reverse=True)
        return communities

    @staticmethod
    def _synthesize_graphrag_context(
        query: str,
        hits: Sequence[RetrievalHit],
        communities: Sequence[GraphCommunity],
        paths: Sequence[GraphPath],
        chat_turns: Sequence[Dict[str, Any]],
    ) -> str:
        """Build a concise, deterministic GraphRAG context synthesis block."""
        if not hits and not chat_turns:
            return f"No memory matches found for query: {query!r}."
        lines: List[str] = []
        if hits:
            lines.append(f"Matched {len(hits)} concept(s) for {query!r}:")
            for h in hits[:8]:
                hop_tag = "seed" if h.is_seed else (f"{h.hop_distance}-hop" if h.hop_distance is not None else "match")
                val = (h.node.active_value or "").strip()
                if len(val) > 100:
                    val = val[:97] + "..."
                lines.append(
                    f"- [{hop_tag}] {h.node.canonical_name} ({h.node.category}, score={h.score:.3f}, "
                    f"bm25={h.bm25_score:.3f}, ppr={h.ppr_score:.3f}): {val}"
                )
        if paths:
            lines.append("Graph paths:")
            for p in paths[:6]:
                lines.append(f"- {p.path_description} (w={p.weight:.2f})")
        if communities:
            lines.append("Communities:")
            for c in communities[:4]:
                lines.append(f"- {c.summary}")
        if chat_turns:
            lines.append(f"Matching session turns ({len(chat_turns)}):")
            for t in chat_turns[:3]:
                snippet = str(t.get("content") or "").replace("\n", " ").strip()[:110]
                lines.append(f"- {t.get('agent_id')}#t{t.get('turn_id')}: {snippet}")
        return scrub_text("\n".join(lines))

    def _run_retrieval(
        self,
        query: str,
        top_k: int = 8,
        hops: int = 1,
        as_of: Optional[float] = None,
        include_pinned: bool = True,
        *,
        mode: str = "hybrid",
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        alpha: float = DEFAULT_PPR_ALPHA,
        require_match_for_seeds: bool = False,
        include_tombstoned: bool = False,
        category: Optional[str] = None,
    ) -> Tuple[
        List[ConceptNode],
        List[RelationEdge],
        List[RetrievalHit],
        List[GraphCommunity],
        List[GraphPath],
    ]:
        mode_norm = (mode or "hybrid").strip().lower()
        nodes, edges = self._load_graph(
            as_of=as_of,
            include_tombstoned=include_tombstoned,
            category=category,
        )
        if not nodes:
            return [], [], [], [], []

        node_by_id: Dict[str, ConceptNode] = {n.node_id: n for n in nodes}
        query_str = (query or "").strip()
        query_vec = compute_text_embedding(query_str) if query_str else []

        bm25_index = BM25Index.from_nodes(nodes, k1=k1, b=b)
        bm25_raw: Dict[str, float] = {}
        bm25_terms: Dict[str, List[str]] = {}
        cosine_scores: Dict[str, float] = {}
        sub_bonuses: Dict[str, float] = {}

        for n in nodes:
            if query_str:
                raw_val, terms = bm25_index.score_breakdown(query_str, n.node_id, k1=k1, b=b)
                node_text = f"{n.canonical_name} {n.category} {n.active_value} {n.summary}".strip()
                node_vec = n.embedding if n.embedding else compute_text_embedding(node_text)
                cos_val = max(0.0, cosine_similarity(query_vec, node_vec)) if query_vec else 0.0
                sub_val = self._keyword_match_bonus(n, query_str)
            else:
                raw_val, terms, cos_val, sub_val = 0.0, [], 0.0, 0.0
            bm25_raw[n.node_id] = raw_val
            bm25_terms[n.node_id] = terms
            cosine_scores[n.node_id] = cos_val
            sub_bonuses[n.node_id] = sub_val

        bm25_max = max(bm25_raw.values()) if bm25_raw else 0.0

        # Build Personalized PageRank seed distribution over query-relevant nodes
        personalization: Dict[str, float] = {}
        for n in nodes:
            b_norm = (bm25_raw[n.node_id] / bm25_max) if bm25_max > 0.0 else 0.0
            mass = b_norm * 2.0 + sub_bonuses[n.node_id]
            if mode_norm != "bm25":
                mass += cosine_scores[n.node_id] * 0.5
            if not query_str and include_pinned and n.pinned:
                mass += 1.0
            elif include_pinned and n.pinned and mode_norm == "hybrid":
                mass += 0.25
            personalization[n.node_id] = mass

        ppr_scores = (
            self._personalized_pagerank(nodes, edges, personalization, alpha=alpha)
            if (mode_norm in ("hybrid", "graphrag") and edges)
            else {n.node_id: 0.0 for n in nodes}
        )
        max_ppr = max(ppr_scores.values()) if ppr_scores else 0.0

        composite_scores: Dict[str, float] = {}
        for n in nodes:
            norm_ppr = (ppr_scores.get(n.node_id, 0.0) / max_ppr) if max_ppr > 0.0 else 0.0
            composite_scores[n.node_id] = self.score_node(
                n,
                query_str,
                query_vec,
                include_pinned=include_pinned,
                bm25_score=bm25_raw[n.node_id],
                bm25_max=bm25_max,
                ppr_score=norm_ppr,
                mode=mode_norm,
            )

        # Rank candidate seeds
        if require_match_for_seeds and query_str:
            matching_nodes: List[ConceptNode] = []
            for n in nodes:
                is_bm25_hit = bm25_raw[n.node_id] > 0.0
                is_sub_hit = sub_bonuses[n.node_id] > 0.0
                is_cos_hit = mode_norm in ("cosine", "hybrid", "graphrag") and cosine_scores[n.node_id] >= 0.40
                is_pin_hit = include_pinned and n.pinned
                if mode_norm == "bm25":
                    if is_bm25_hit or (bm25_max == 0.0 and is_sub_hit):
                        matching_nodes.append(n)
                elif mode_norm == "cosine":
                    if cosine_scores[n.node_id] >= 0.15 or is_pin_hit:
                        matching_nodes.append(n)
                elif is_bm25_hit or is_sub_hit or is_cos_hit or is_pin_hit:
                    matching_nodes.append(n)
            candidate_pool = matching_nodes
        else:
            candidate_pool = list(nodes)

        candidate_pool.sort(
            key=lambda n: (
                composite_scores[n.node_id],
                bm25_raw[n.node_id],
                ppr_scores.get(n.node_id, 0.0),
                n.confidence,
                n.updated_at,
            ),
            reverse=True,
        )

        seed_count = max(1, int(top_k)) if int(top_k) > 0 else 0
        seed_nodes = candidate_pool[:seed_count]
        seed_ids = [n.node_id for n in seed_nodes]
        seed_id_set = set(seed_ids)

        hop_distances, paths = self._hop_distances_and_paths(nodes, edges, seed_ids, hops=hops)
        selected_ids: Set[str] = set(hop_distances.keys()) | seed_id_set

        # In GraphRAG mode with edges and non-empty seeds, also surface high-PPR nodes reachable within the component
        if mode_norm == "graphrag" and hops > 0 and seed_ids:
            # Reachable within hops are already in hop_distances; re-rank by PPR affinity cleanly
            pass

        selected_nodes = sorted(
            [node_by_id[nid] for nid in selected_ids if nid in node_by_id],
            key=lambda n: (
                1 if (include_pinned and n.pinned) else 0,
                1 if n.node_id in seed_id_set else 0,
                composite_scores.get(n.node_id, 0.0),
                ppr_scores.get(n.node_id, 0.0),
                n.confidence,
            ),
            reverse=True,
        )

        induced_edges = [
            e for e in edges if e.source_id in selected_ids and e.target_id in selected_ids
        ]
        hits = [
            RetrievalHit(
                node=n,
                score=composite_scores.get(n.node_id, 0.0),
                bm25_score=bm25_raw.get(n.node_id, 0.0),
                cosine_score=round(cosine_scores.get(n.node_id, 0.0), 6),
                ppr_score=round(ppr_scores.get(n.node_id, 0.0), 6),
                matched_terms=bm25_terms.get(n.node_id, []),
                is_seed=n.node_id in seed_id_set,
                hop_distance=hop_distances.get(n.node_id),
            )
            for n in selected_nodes
        ]
        communities = self._extract_communities(selected_nodes, induced_edges, composite_scores)
        return selected_nodes, induced_edges, hits, communities, paths

    def query_subgraph(
        self,
        query: str,
        top_k: int = 8,
        hops: int = 1,
        as_of: Optional[float] = None,
        include_pinned: bool = True,
        *,
        mode: str = "hybrid",
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        alpha: float = DEFAULT_PPR_ALPHA,
    ) -> Tuple[List[ConceptNode], List[RelationEdge]]:
        """
        Proactive Pull (Agent -> Lake):
        Scores concepts via Okapi BM25 + 64d cosine similarity + Personalized PageRank,
        selects top_k seeds, and expands `hops` along incident RelationEdges.
        """
        selected_nodes, induced_edges, _, _, _ = self._run_retrieval(
            query=query,
            top_k=top_k,
            hops=hops,
            as_of=as_of,
            include_pinned=include_pinned,
            mode=mode,
            k1=k1,
            b=b,
            alpha=alpha,
            require_match_for_seeds=False,
        )
        return selected_nodes, induced_edges

    def search_memory(
        self,
        query: str,
        top_k: int = 8,
        hops: Optional[int] = None,
        as_of: Optional[float] = None,
        include_pinned: bool = False,
        *,
        mode: str = "hybrid",
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
        alpha: float = DEFAULT_PPR_ALPHA,
        include_turns: bool = False,
        category: Optional[str] = None,
        include_tombstoned: bool = False,
    ) -> GraphRAGResult:
        """
        Execute BM25 and/or GraphRAG memory search across ConceptNodes, RelationEdges,
        and optional conversational chat turns.
        """
        mode_norm = (mode or "hybrid").strip().lower()
        effective_hops = (0 if mode_norm in ("bm25", "fts5") else 1) if hops is None else max(0, int(hops))

        if mode_norm == "fts5" and as_of is None and hasattr(self.lake, "search_concepts_with_scores"):
            fts_pairs = self.lake.search_concepts_with_scores(
                query=query,
                limit=max(1, int(top_k)),
                include_tombstoned=include_tombstoned,
                category=category,
            )
            nodes = [_coerce_node(n) for n, _ in fts_pairs]
            all_edges = (
                [_coerce_edge(e) for e in self.lake.list_edges(active_only=True)]
                if hasattr(self.lake, "list_edges")
                else []
            )
            if effective_hops > 0 and nodes:
                full_nodes, full_edges = self._load_graph(
                    include_tombstoned=include_tombstoned, category=category
                )
                hop_distances, paths = self._hop_distances_and_paths(
                    full_nodes, full_edges, [n.node_id for n in nodes], hops=effective_hops
                )
                node_by_id = {n.node_id: n for n in full_nodes}
                score_by_id = {n.node_id: float(sc) for n, sc in fts_pairs}
                selected_ids = set(hop_distances.keys()) | set(score_by_id.keys())
                selected_nodes = sorted(
                    [node_by_id[nid] for nid in selected_ids if nid in node_by_id],
                    key=lambda n: (1 if n.node_id in score_by_id else 0, score_by_id.get(n.node_id, 0.0)),
                    reverse=True,
                )
                induced_edges = [e for e in full_edges if e.source_id in selected_ids and e.target_id in selected_ids]
            else:
                selected_nodes = nodes
                selected_ids = {n.node_id for n in nodes}
                induced_edges = [e for e in all_edges if e.source_id in selected_ids and e.target_id in selected_ids]
                score_by_id = {n.node_id: float(sc) for n, sc in fts_pairs}
                hop_distances = {n.node_id: 0 for n in nodes}
                paths = []
            q_terms = tokenize_for_bm25(query)
            hits = [
                RetrievalHit(
                    node=n,
                    score=score_by_id.get(n.node_id, 0.0),
                    bm25_score=score_by_id.get(n.node_id, 0.0),
                    matched_terms=q_terms if n.node_id in score_by_id else [],
                    is_seed=n.node_id in score_by_id,
                    hop_distance=hop_distances.get(n.node_id),
                )
                for n in selected_nodes
            ]
            communities = self._extract_communities(selected_nodes, induced_edges, score_by_id)
        else:
            selected_nodes, induced_edges, hits, communities, paths = self._run_retrieval(
                query=query,
                top_k=top_k,
                hops=effective_hops,
                as_of=as_of,
                include_pinned=include_pinned,
                mode=mode_norm,
                k1=k1,
                b=b,
                alpha=alpha,
                require_match_for_seeds=True,
                include_tombstoned=include_tombstoned,
                category=category,
            )

        chat_turns: List[Dict[str, Any]] = []
        if include_turns and query and query.strip() and as_of is None:
            if hasattr(self.lake, "search_chat_turns"):
                chat_turns = list(self.lake.search_chat_turns(query=query, limit=min(10, max(1, int(top_k)))))

        context_text = self._synthesize_graphrag_context(
            query=query,
            hits=hits,
            communities=communities,
            paths=paths,
            chat_turns=chat_turns,
        )
        return GraphRAGResult(
            query=query,
            mode=mode_norm,
            k1=float(k1),
            b=float(b),
            alpha=float(alpha),
            hits=hits,
            nodes=selected_nodes,
            edges=induced_edges,
            communities=communities,
            paths=paths,
            chat_turns=chat_turns,
            context_text=context_text,
        )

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
