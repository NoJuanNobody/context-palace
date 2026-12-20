"""
MCP (Model Context Protocol) JSON-RPC Bridge for the Federated Context Lake (context-palace).
Exposes 6 MCP tools for proactive subgraph queries, model-window-adaptive reactive capsules,
concept CRUD, soft/hard deletion, bitemporal time-travel snapshots, and live context window telemetry.
"""

from __future__ import annotations

import inspect
import json
import time
import uuid
from typing import Any, Dict, List, Optional

from context_palace.models import (
    AgentSession,
    ConceptNode,
    RelationEdge,
    compute_text_embedding,
)
from context_palace.retrieval import (
    DualDirectionRetriever,
    _coerce_edge,
    _coerce_node,
    queue_session_capsule_inject,
)
from context_palace.secrets import (
    check_secret_block,
    register_secret_block,
    sanitize_secret_node_value,
    scrub_text,
)


class ContextPalaceMCPServer:
    """
    MCP Server exposing the Federated Context Lake to Antigravity, Claude Code, Codex,
    and local Ollama coding agents.
    """

    def __init__(
        self,
        lake: Any,
        retriever: Optional[DualDirectionRetriever] = None,
        registry: Optional[Any] = None,
    ) -> None:
        self.lake = lake
        self.retriever = retriever or DualDirectionRetriever(lake)
        self.registry = registry

    def list_tools(self, include_v2: bool = False) -> List[Dict[str, Any]]:
        """Return MCP tool definitions with JSON schemas for Context Palace tools."""
        tools = [
            {
                "name": "context_query",
                "description": (
                    "Proactive pull subgraph query across the Federated Context Lake. "
                    "Scores concepts using Okapi BM25, 64-dim cosine similarity, Personalized PageRank "
                    "(GraphRAG), confidence, and pinned priority, then expands multi-hop edges."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query or task description to match against concepts.",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Maximum number of seed concepts to retrieve before hop expansion.",
                            "default": 8,
                        },
                        "hops": {
                            "type": "integer",
                            "description": "Number of graph hops to expand along incident edges.",
                            "default": 1,
                        },
                        "as_of": {
                            "type": ["number", "null"],
                            "description": "Optional historical Unix timestamp for bitemporal point-in-time query.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["hybrid", "bm25", "graphrag", "fts5", "cosine"],
                            "description": "Retrieval scoring mode (hybrid, bm25, graphrag, fts5, or cosine).",
                            "default": "hybrid",
                        },
                        "k1": {
                            "type": "number",
                            "description": "BM25 term-frequency saturation parameter k1 (default 1.2).",
                            "default": 1.2,
                        },
                        "b": {
                            "type": "number",
                            "description": "BM25 length normalization parameter b (default 0.75).",
                            "default": 0.75,
                        },
                        "include_pinned": {
                            "type": "boolean",
                            "description": "Whether pinned invariant concepts receive priority.",
                            "default": True,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "context_inject_capsule",
                "description": (
                    "Reactive push capsule builder fitted to an agent's auto-detected model context window headroom. "
                    "Optionally writes the capsule idempotently into a sidecar Markdown file."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": {
                            "type": "string",
                            "description": "Target agent session identifier.",
                        },
                        "task_query": {
                            "type": "string",
                            "description": "Current task or focus query for prioritizing relevant concepts.",
                            "default": "",
                        },
                        "budget_tokens": {
                            "type": ["integer", "null"],
                            "description": "Optional explicit token budget override; defaults to adaptive model headroom budget.",
                        },
                        "sidecar_path": {
                            "type": ["string", "null"],
                            "description": "Optional file path (e.g. .context_capsule.md or AGENTS.md) to inject the capsule into.",
                        },
                    },
                    "required": ["agent_id"],
                },
            },
            {
                "name": "context_upsert",
                "description": "Create or update a concept in the Federated Context Lake.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "canonical_name": {
                            "type": "string",
                            "description": "Canonical unique name of the concept or architectural fact.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Concept category (e.g. architecture, config, constraint, entity, decision, task).",
                            "default": "architecture",
                        },
                        "value": {
                            "type": "string",
                            "description": "Active belief value or specification for the concept.",
                        },
                        "summary": {
                            "type": "string",
                            "description": "Optional short summary of the concept.",
                            "default": "",
                        },
                        "pinned": {
                            "type": "boolean",
                            "description": "Whether this concept should be pinned into all reactive Context Capsules.",
                            "default": False,
                        },
                        "source_agent_id": {
                            "type": "string",
                            "description": "Identifier of the agent or operator asserting this belief.",
                            "default": "mcp_client",
                        },
                    },
                    "required": ["canonical_name", "value"],
                },
            },
            {
                "name": "context_forget",
                "description": "Soft-tombstone or hard-delete a concept from the Federated Context Lake.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "node_id_or_name": {
                            "type": "string",
                            "description": "Node ID or canonical name of the concept to forget.",
                        },
                        "hard": {
                            "type": "boolean",
                            "description": "If true, permanently delete; if false (default), soft-tombstone.",
                            "default": False,
                        },
                    },
                    "required": ["node_id_or_name"],
                },
            },
            {
                "name": "context_time_travel",
                "description": "Reconstruct the belief graph at a historical Unix timestamp.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "as_of": {
                            "type": "number",
                            "description": "Historical Unix timestamp (seconds) at which to reconstruct the belief graph.",
                        },
                    },
                    "required": ["as_of"],
                },
            },
            {
                "name": "context_window_status",
                "description": (
                    "Return auto-detected model context window capacities, token usage, headroom, "
                    "and compaction alerts for connected agents."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": {
                            "type": ["string", "null"],
                            "description": "Optional agent ID to filter status for a single connected session.",
                        },
                        "host": {
                            "type": ["string", "null"],
                            "description": "Optional machine/host name filter (e.g. MBP, mac-studio).",
                        },
                    },
                },
            },
        ]
        if include_v2:
            tools.extend(
                [
                    {
                        "name": "context_list_all",
                        "description": (
                            "Return the complete untruncated inventory across all 5 tables: "
                            "memory_nodes, memory_edges, agent_sessions, extraction_watermarks, model_registry."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "active_only": {
                                    "type": "boolean",
                                    "description": "If true, exclude tombstoned nodes and inactive edges.",
                                    "default": False,
                                },
                                "agent_id": {
                                    "type": ["string", "null"],
                                    "description": "Optional filter by source agent ID.",
                                },
                                "category": {
                                    "type": ["string", "null"],
                                    "description": "Optional filter by concept category.",
                                },
                            },
                        },
                    },
                    {
                        "name": "context_chat",
                        "description": (
                            "Execute a natural-language conversational query or memory command against the "
                            "Federated Context Lake and return the grounded answer, intent, and cited nodes."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "message": {
                                    "type": "string",
                                    "description": "Natural-language query, question, or CRUD instruction.",
                                },
                                "as_of": {
                                    "type": ["number", "null"],
                                    "description": "Optional historical Unix timestamp for bitemporal point-in-time query.",
                                },
                                "top_k": {
                                    "type": "integer",
                                    "description": "Maximum number of seed concepts to retrieve.",
                                    "default": 8,
                                },
                            },
                            "required": ["message"],
                        },
                    },
                    {
                        "name": "context_secret_register",
                        "description": (
                            "Register a non-sensitive in-transit secret locator block (env var, service, account, "
                            "ref URI, sha256 fingerprint). Never accepts raw secret values."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "canonical_name": {"type": ["string", "null"], "description": "Concept node name (e.g. 'railway_token')."},
                                "env_var": {"type": "string", "description": "Target environment variable name (e.g. 'RAILWAY_TOKEN')."},
                                "service": {"type": "string", "description": "Service name (e.g. 'railway', 'stripe')."},
                                "account": {"type": "string", "description": "Account identifier (e.g. 'personal', 'work')."},
                                "ref": {"type": "string", "description": "Secret URI handle ('keychain:...', 'env:...', 'railway:...', 'vercel:...', 'op://...')."},
                                "verify": {"type": "boolean", "default": True, "description": "Verify ref in memory and record sha256 fingerprint."},
                                "pinned": {"type": "boolean", "default": False, "description": "Pin secret handle in capsules."},
                            },
                            "required": ["ref"],
                        },
                    },
                    {
                        "name": "context_secret_check",
                        "description": (
                            "Verify a registered secret block resolves in memory and return only its sha256 receipt."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "name_or_id": {"type": "string", "description": "Secret block canonical_name or node_id."},
                            },
                            "required": ["name_or_id"],
                        },
                    },
                    {
                        "name": "context_session_pills",
                        "description": (
                            "Decompose an agent session's Context X-Ray strata (capsule, checkpoint, rules, files, turns) "
                            "into trackable Knowledge Pill items with Lake tracking counts."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "agent_id": {
                                    "type": "string",
                                    "description": "Target agent session identifier.",
                                },
                                "stratum": {
                                    "type": "string",
                                    "enum": ["all", "capsule", "checkpoint", "rules", "files", "turns"],
                                    "default": "all",
                                    "description": "X-Ray stratum to inspect ('all' or one specific stratum).",
                                },
                                "filter_mode": {
                                    "type": "string",
                                    "enum": ["all", "tracked", "ephemeral"],
                                    "default": "all",
                                    "description": "Filter pills by Lake tracking status ('all', 'tracked', 'ephemeral').",
                                },
                                "turn_limit": {
                                    "type": "integer",
                                    "default": 40,
                                    "description": "Maximum number of recent transcript turns to inspect.",
                                },
                            },
                            "required": ["agent_id"],
                        },
                    },
                    {
                        "name": "context_track_xray_pill",
                        "description": (
                            "Promote and track a session X-Ray Knowledge Pill as a persistent ConceptNode block "
                            "in the Federated Context Lake. Supports ~10-word descriptive block names up to 120 chars."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "agent_id": {
                                    "type": "string",
                                    "description": "Target agent session identifier.",
                                },
                                "pill_id": {
                                    "type": "string",
                                    "description": "KnowledgePill ID from context_session_pills.",
                                },
                                "block_name": {
                                    "type": ["string", "null"],
                                    "description": (
                                        "Optional custom block name; supports ~10-word descriptive names up to 120 chars."
                                    ),
                                },
                                "kind": {
                                    "type": ["string", "null"],
                                    "enum": ["belief", "idea", "decision", "fact", "conflict", None],
                                    "description": "Optional epistemic kind override when tracking the pill.",
                                },
                                "pin": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": "Whether to pin the tracked block into reactive Context Capsules.",
                                },
                            },
                            "required": ["agent_id", "pill_id"],
                        },
                    },
                    {
                        "name": "context_search",
                        "description": (
                            "Search Context Palace memory using Okapi BM25 (SQLite FTS5 or in-memory BM25) "
                            "and GraphRAG (Personalized PageRank, multi-hop paths, community clustering, "
                            "and optional chat_turns search)."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Search query text."},
                                "mode": {
                                    "type": "string",
                                    "enum": ["hybrid", "bm25", "graphrag", "fts5", "cosine"],
                                    "default": "hybrid",
                                    "description": "Retrieval strategy: hybrid, bm25, graphrag, fts5, or cosine.",
                                },
                                "top_k": {"type": "integer", "default": 8, "description": "Maximum seed results."},
                                "hops": {
                                    "type": ["integer", "null"],
                                    "default": None,
                                    "description": "Graph traversal depth (default: 0 for bm25/fts5, 1 otherwise).",
                                },
                                "k1": {"type": "number", "default": 1.2, "description": "Okapi BM25 k1 parameter."},
                                "b": {"type": "number", "default": 0.75, "description": "Okapi BM25 b parameter."},
                                "alpha": {
                                    "type": "number",
                                    "default": 0.85,
                                    "description": "Personalized PageRank damping factor.",
                                },
                                "category": {"type": ["string", "null"], "description": "Optional category filter."},
                                "as_of": {"type": ["number", "null"], "description": "Optional bitemporal timestamp."},
                                "include_pinned": {"type": "boolean", "default": False},
                                "include_turns": {"type": "boolean", "default": False},
                                "include_tombstoned": {"type": "boolean", "default": False},
                            },
                            "required": ["query"],
                        },
                    },
                ]
            )
        return tools

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Return MCP tool definitions with JSON schemas for all Context Palace tools including v2."""
        return self.list_tools(include_v2=True)

    def _dispatch_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch an MCP tool execution (alias for call_tool)."""
        return self.call_tool(name, arguments)

    def _resolve_session(self, agent_id: str) -> AgentSession:
        # 1. Try lake.get_session / get_agent_session
        for target in (self.lake, self.registry):
            if target is None:
                continue
            for method_name in ("get_session", "get_agent_session"):
                if hasattr(target, method_name):
                    sess = getattr(target, method_name)(agent_id)
                    if isinstance(sess, AgentSession):
                        return sess
                    if isinstance(sess, dict):
                        return AgentSession(
                            agent_id=str(sess.get("agent_id", agent_id)),
                            harness_type=str(sess.get("harness_type", "antigravity")),
                            model_id=str(sess.get("model_id", "gemini-2.5-pro")),
                            max_context_tokens=int(sess.get("max_context_tokens", 1_048_576)),
                            used_tokens=int(sess.get("used_tokens", 0)),
                            transcript_path=sess.get("transcript_path"),
                            last_processed_turn=int(sess.get("last_processed_turn", 0)),
                            last_byte_offset=int(sess.get("last_byte_offset", 0)),
                            updated_at=float(sess.get("updated_at", time.time())),
                            metadata=dict(sess.get("metadata", {})),
                        )
            for list_name in ("list_sessions", "list_agent_sessions"):
                if hasattr(target, list_name):
                    for s in getattr(target, list_name)():
                        s_id = s.agent_id if isinstance(s, AgentSession) else s.get("agent_id")
                        if s_id == agent_id:
                            if isinstance(s, AgentSession):
                                return s
                            return AgentSession(
                                agent_id=str(s.get("agent_id", agent_id)),
                                harness_type=str(s.get("harness_type", "antigravity")),
                                model_id=str(s.get("model_id", "gemini-2.5-pro")),
                                max_context_tokens=int(s.get("max_context_tokens", 1_048_576)),
                                used_tokens=int(s.get("used_tokens", 0)),
                            )

        # Fallback default session (auto-resolved via registry if available)
        max_ctx = 200_000
        model_id = "claude-3-7-sonnet"
        if self.registry is not None and hasattr(self.registry, "resolve"):
            spec = self.registry.resolve(model_id)
            max_ctx = getattr(spec, "max_context_tokens", max_ctx)
        return AgentSession(
            agent_id=agent_id,
            harness_type="custom",
            model_id=model_id,
            max_context_tokens=max_ctx,
            used_tokens=24_000,
            updated_at=time.time(),
        )

    def _list_all_sessions(self, agent_id: Optional[str] = None) -> List[AgentSession]:
        sessions: List[AgentSession] = []
        seen: set[str] = set()
        for target in (self.lake, self.registry):
            if target is None:
                continue
            for list_name in ("list_sessions", "list_agent_sessions"):
                if hasattr(target, list_name):
                    for s in getattr(target, list_name)():
                        sess = s if isinstance(s, AgentSession) else self._resolve_session(s.get("agent_id", "default"))
                        if sess.agent_id not in seen:
                            seen.add(sess.agent_id)
                            sessions.append(sess)
        if agent_id:
            filtered = [s for s in sessions if s.agent_id == agent_id]
            if not filtered:
                filtered = [self._resolve_session(agent_id)]
            return filtered
        return sessions

    def _invoke_upsert(self, args: Dict[str, Any]) -> ConceptNode:
        canonical_name = scrub_text(str(args["canonical_name"]))
        category = str(args.get("category", "architecture")).strip() or "architecture"
        value = str(args["value"])
        summary = str(args.get("summary", ""))
        if category.lower() == "secret":
            category = "secret"
            value, summary = sanitize_secret_node_value(canonical_name, value, summary)
        else:
            value = scrub_text(value)
            summary = scrub_text(summary)
        pinned = bool(args.get("pinned", False))
        source_agent_id = str(args.get("source_agent_id", "mcp_client"))
        confidence = float(args.get("confidence", 0.95))

        if hasattr(self.lake, "upsert_concept"):
            fn = self.lake.upsert_concept
            sig = inspect.signature(fn)
            params = sig.parameters
            call_kwargs: Dict[str, Any] = {}
            mapping = {
                "canonical_name": canonical_name,
                "name": canonical_name,
                "category": category,
                "value": value,
                "active_value": value,
                "summary": summary,
                "pinned": pinned,
                "source_agent_id": source_agent_id,
                "confidence": confidence,
                "provenance_type": str(args.get("provenance_type", "operator_crud")),
            }
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            for k, v in mapping.items():
                if k in params:
                    call_kwargs[k] = v
            if accepts_var_kw and not call_kwargs:
                call_kwargs = {
                    "canonical_name": canonical_name,
                    "category": category,
                    "value": value,
                    "summary": summary,
                    "pinned": pinned,
                    "source_agent_id": source_agent_id,
                    "confidence": confidence,
                }
            res = fn(**call_kwargs)
            if isinstance(res, tuple):
                res = res[0]
            return _coerce_node(res)

        if hasattr(self.lake, "create_concept") and hasattr(self.lake, "update_concept"):
            existing = self.lake.get_concept(canonical_name, include_tombstoned=True) if hasattr(self.lake, "get_concept") else None
            prov = str(args.get("provenance_type", "operator_crud"))
            if existing is not None:
                res = self.lake.update_concept(
                    existing.node_id,
                    value,
                    summary=summary or None,
                    confidence=confidence,
                    source_agent_id=source_agent_id,
                    provenance_type=prov,
                    pinned=pinned,
                    category=category,
                    canonical_name=canonical_name,
                )
            else:
                res = self.lake.create_concept(
                    canonical_name=canonical_name,
                    category=category,
                    value=value,
                    summary=summary,
                    confidence=confidence,
                    source_agent_id=source_agent_id,
                    provenance_type=prov,
                    pinned=pinned,
                )
            return _coerce_node(res)

        now = time.time()
        node = ConceptNode(
            node_id=f"node_{uuid.uuid4().hex[:10]}",
            canonical_name=canonical_name,
            category=category,
            active_value=value,
            summary=summary,
            confidence=confidence,
            pinned=pinned,
            embedding=compute_text_embedding(f"{canonical_name} {category} {value} {summary}"),
            source_agent_id=source_agent_id,
            created_at=now,
            updated_at=now,
            tombstoned=False,
        )
        return node

    def _invoke_forget(self, node_id_or_name: str, hard: bool = False) -> bool:
        for method_name in ("forget_concept", "delete_concept", "remove_concept"):
            if hasattr(self.lake, method_name):
                fn = getattr(self.lake, method_name)
                sig = inspect.signature(fn)
                params = list(sig.parameters.keys())
                try:
                    if "hard" in params:
                        return bool(fn(node_id_or_name, hard=hard))
                    return bool(fn(node_id_or_name))
                except TypeError:
                    return bool(fn(node_id_or_name))
        return False

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one of the 6 Context Palace MCP tools and return its structured result."""
        args = arguments or {}

        if name == "context_query":
            query = str(args.get("query", ""))
            top_k = int(args.get("top_k", 8))
            hops = int(args.get("hops", 1))
            as_of = float(args["as_of"]) if args.get("as_of") is not None else None
            mode = str(args.get("mode", "hybrid"))
            k1 = float(args.get("k1", 1.2))
            b = float(args.get("b", 0.75))
            nodes, edges = self.retriever.query_subgraph(
                query=query,
                top_k=top_k,
                hops=hops,
                as_of=as_of,
                include_pinned=bool(args.get("include_pinned", True)),
                mode=mode,
                k1=k1,
                b=b,
            )
            return {
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "hops": hops,
                "as_of": as_of,
                "node_count": len(nodes),
                "edge_count": len(edges),
                "nodes": [n.to_dict() for n in nodes],
                "edges": [e.to_dict() for e in edges],
            }

        if name == "context_search":
            query = str(args.get("query", ""))
            mode = str(args.get("mode", "hybrid"))
            top_k = int(args.get("top_k", 8))
            hops = int(args["hops"]) if args.get("hops") is not None else None
            as_of = float(args["as_of"]) if args.get("as_of") is not None else None
            k1 = float(args.get("k1", 1.2))
            b = float(args.get("b", 0.75))
            alpha = float(args.get("alpha", 0.85))
            res = self.retriever.search_memory(
                query=query,
                top_k=top_k,
                hops=hops,
                as_of=as_of,
                include_pinned=bool(args.get("include_pinned", False)),
                mode=mode,
                k1=k1,
                b=b,
                alpha=alpha,
                include_turns=bool(args.get("include_turns", False)),
                category=args.get("category"),
                include_tombstoned=bool(args.get("include_tombstoned", False)),
            )
            return res.to_dict()

        if name == "context_inject_capsule":
            agent_id = str(args.get("agent_id", "default_agent"))
            task_query = str(args.get("task_query", ""))
            budget_tokens = (
                int(args["budget_tokens"]) if args.get("budget_tokens") is not None else None
            )
            sidecar_path = args.get("sidecar_path")
            as_of = float(args["as_of"]) if args.get("as_of") is not None else None

            session = self._resolve_session(agent_id)
            capsule = self.retriever.build_context_capsule(
                session=session,
                task_query=task_query,
                budget_tokens=budget_tokens,
                as_of=as_of,
            )
            result = capsule.to_dict()
            if sidecar_path:
                self.retriever.inject_into_sidecar(capsule, str(sidecar_path))
                result["sidecar_path"] = str(sidecar_path)
                result["sidecar_injected"] = True
                if queue_session_capsule_inject(
                    self.lake,
                    agent_id,
                    markdown_payload=capsule.markdown_payload,
                    capsule_tokens=capsule.capsule_tokens,
                    sidecar_path=str(sidecar_path),
                    reason="mcp_inject_capsule",
                    query=task_query,
                ):
                    result["queued"] = True
            else:
                result["sidecar_injected"] = False
            return result

        if name == "context_upsert":
            node = self._invoke_upsert(args)
            return {
                "status": "upserted",
                "node": node.to_dict(),
            }

        if name == "context_forget":
            target = str(args["node_id_or_name"])
            hard = bool(args.get("hard", False))
            forgotten = self._invoke_forget(target, hard=hard)
            return {
                "status": "deleted" if hard else "tombstoned",
                "node_id_or_name": target,
                "hard": hard,
                "success": forgotten,
            }

        if name == "context_time_travel":
            as_of = float(args["as_of"])
            nodes, edges = self.retriever._load_graph(as_of=as_of)
            return {
                "as_of": as_of,
                "node_count": len(nodes),
                "edge_count": len(edges),
                "nodes": [n.to_dict() for n in nodes],
                "edges": [e.to_dict() for e in edges],
            }

        if name == "context_window_status":
            from context_palace.window_identity import describe_window

            agent_id = args.get("agent_id")
            host_filter = str(args.get("host") or "").strip().lower()
            sessions = self._list_all_sessions(agent_id=str(agent_id) if agent_id else None)
            session_dicts = []
            compaction_alerts = []
            for s in sessions:
                desc = describe_window(s)
                if host_filter:
                    hay = f"{desc['host']} {desc['host_short']} {desc['compact_location']}".lower()
                    if host_filter not in hay:
                        continue
                d = s.to_dict()
                d["adaptive_capsule_budget"] = s.adaptive_capsule_budget()
                d["window"] = desc
                d["display_label"] = desc["display_label"]
                d["host"] = desc["host"]
                d["host_short"] = desc["host_short"]
                d["pid"] = desc["pid"]
                d["tty"] = desc["tty"]
                d["term_app"] = desc["term_app"]
                d["term_slot"] = desc["term_slot"]
                d["cwd"] = desc["cwd"]
                d["project"] = desc["project"]
                d["title"] = desc["title"]
                d["window_kind"] = desc["window_kind"]
                d["agent_name"] = desc["agent_name"]
                d["parent_agent_id"] = desc["parent_agent_id"]
                d["model_label"] = desc["model_label"]
                session_dicts.append(d)
                if s.needs_compaction:
                    compaction_alerts.append(
                        {
                            "agent_id": s.agent_id,
                            "display_label": desc["display_label"],
                            "host": desc["host"],
                            "tty": desc["tty"],
                            "model_id": s.model_id,
                            "model_label": desc["model_label"],
                            "utilization_pct": s.utilization_pct,
                            "remaining_headroom": s.remaining_headroom,
                            "recommended_capsule_budget": s.adaptive_capsule_budget(),
                        }
                    )
            return {
                "session_count": len(session_dicts),
                "sessions": session_dicts,
                "compaction_alerts": compaction_alerts,
            }

        if name == "context_list_all":
            active_only = bool(args.get("active_only", False))
            agent_id = args.get("agent_id")
            category = args.get("category")

            nodes = (
                self.lake.list_concepts(include_tombstoned=not active_only)
                if hasattr(self.lake, "list_concepts")
                else []
            )
            if category:
                nodes = [n for n in nodes if getattr(n, "category", "") == category]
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
                "status": "ok",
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

        if name == "context_chat":
            message = str(args.get("message", ""))
            as_of = float(args["as_of"]) if args.get("as_of") is not None else None
            top_k = int(args.get("top_k", 8))

            answer = ""
            cited_nodes: List[str] = []
            intent = "query"

            try:
                from context_palace.conversation import ConversationalMemoryPalace  # type: ignore
                conv = ConversationalMemoryPalace(
                    lake=self.lake, retriever=self.retriever, registry=self.registry
                )
                turn = conv.ask(message, as_of=as_of, top_k=top_k)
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
                from context_palace.tui import _synthesize_chat_turn
                turn = _synthesize_chat_turn(
                    self.lake, self.retriever, message, as_of=as_of, top_k=top_k
                )
                answer = turn["answer"]
                cited_nodes = turn["cited_nodes"]
                intent = turn["intent"]

            return {
                "status": "ok",
                "message": scrub_text(message),
                "answer": scrub_text(answer),
                "intent": intent,
                "cited_nodes": cited_nodes,
                "as_of": as_of,
            }

        if name == "context_secret_register":
            res = register_secret_block(
                self.lake,
                canonical_name=args.get("canonical_name"),
                env_var=str(args.get("env_var", "")),
                service=str(args.get("service", "")),
                account=str(args.get("account", "")),
                ref=str(args.get("ref", "")),
                store_in_keychain=False,
                verify=bool(args.get("verify", True)),
                pinned=bool(args.get("pinned", False)),
                source_agent_id="mcp_client",
            )
            return {"status": "ok", **res}

        if name == "context_secret_check":
            res = check_secret_block(self.lake, str(args["name_or_id"]))
            return {"status": "ok" if res.get("ok") else "error", **res}

        if name == "context_session_pills":
            return self._handle_session_pills(args)

        if name == "context_track_xray_pill":
            return self._handle_track_xray_pill(args)

        raise ValueError(f"Unknown MCP tool: {name}")

    @staticmethod
    def _is_pill_tracked(pill: Any) -> bool:
        return bool(
            getattr(pill, "tracked", False)
            or getattr(pill, "tracked_node_id", None)
            or getattr(pill, "tracked_name", None)
        )

    @classmethod
    def _serialize_xray_pill(cls, pill: Any) -> Dict[str, Any]:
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
            "tracked": cls._is_pill_tracked(pill),
            "tracked_node_id": tracked_node_id,
            "tracked_name": tracked_name,
            "pinned": bool(getattr(pill, "pinned", False)),
            "turn_id": getattr(pill, "turn_id", None),
            "fidelity": str(getattr(pill, "fidelity", "full")),
            "source_meta": dict(getattr(pill, "source_meta", None) or {}),
        }

    def _handle_session_pills(self, args: Dict[str, Any]) -> Dict[str, Any]:
        from context_palace.transcript_context import inspect_session_context
        from context_palace.xray_pills import (
            build_all_xray_pills,
            build_stratum_pills,
            pill_tracking_counts,
        )

        agent_id = str(args.get("agent_id") or "")
        if not agent_id:
            raise ValueError("agent_id is required")
        stratum = str(args.get("stratum", "all") or "all")
        filter_mode = str(args.get("filter_mode", "all") or "all")
        turn_limit = int(args.get("turn_limit", 40) or 40)

        valid_strata = ("all", "capsule", "checkpoint", "rules", "files", "turns")
        if stratum not in valid_strata:
            raise ValueError(f"Invalid stratum: {stratum!r}")
        if filter_mode not in ("all", "tracked", "ephemeral"):
            raise ValueError(f"Invalid filter_mode: {filter_mode!r}")

        report = inspect_session_context(self.lake, agent_id, turn_limit=turn_limit)
        pills_by_stratum = build_all_xray_pills(report, lake=self.lake)
        pill_tracking_counts(pills_by_stratum)

        strata_order = ("capsule", "checkpoint", "rules", "files", "turns")
        by_stratum: Dict[str, Dict[str, int]] = {}
        for s_key in strata_order:
            items = list(pills_by_stratum.get(s_key) or [])
            total = len(items)
            tracked = sum(1 for p in items if self._is_pill_tracked(p))
            by_stratum[s_key] = {
                "total": total,
                "tracked": tracked,
                "ephemeral": total - tracked,
            }
        total_pills = sum(v["total"] for v in by_stratum.values())
        tracked_pills = sum(v["tracked"] for v in by_stratum.values())

        if stratum == "all":
            selected = [p for s_key in strata_order for p in (pills_by_stratum.get(s_key) or [])]
        else:
            selected = list(build_stratum_pills(report, stratum, lake=self.lake))

        if filter_mode == "tracked":
            filtered = [p for p in selected if self._is_pill_tracked(p)]
        elif filter_mode == "ephemeral":
            filtered = [p for p in selected if not self._is_pill_tracked(p)]
        else:
            filtered = selected

        return {
            "status": "ok",
            "agent_id": agent_id,
            "stratum": stratum,
            "filter_mode": filter_mode,
            "counts": {
                "total_pills": total_pills,
                "tracked_pills": tracked_pills,
                "ephemeral_pills": total_pills - tracked_pills,
                "by_stratum": by_stratum,
            },
            "pills": [self._serialize_xray_pill(p) for p in filtered],
        }

    def _handle_track_xray_pill(self, args: Dict[str, Any]) -> Dict[str, Any]:
        from context_palace.transcript_context import inspect_session_context
        from context_palace.xray_pills import (
            build_all_xray_pills,
            normalize_block_name,
            track_pill_as_block,
        )

        agent_id = str(args.get("agent_id") or "")
        pill_id = str(args.get("pill_id") or "")
        if not agent_id or not pill_id:
            raise ValueError("agent_id and pill_id are required")

        block_name = args.get("block_name")
        if block_name is not None:
            block_name = normalize_block_name(str(block_name), max_words=12, max_chars=120, allow_spaces=True)
        kind = args.get("kind")
        pin = bool(args.get("pin", False))

        report = inspect_session_context(self.lake, agent_id)
        pills_by_stratum = build_all_xray_pills(report, lake=self.lake)
        target_pill = next(
            (p for plist in pills_by_stratum.values() for p in plist if p.pill_id == pill_id),
            None,
        )
        if target_pill is None:
            raise ValueError(f"Pill not found: {pill_id}")

        node = track_pill_as_block(
            self.lake,
            target_pill,
            kind_override=kind,
            custom_name=block_name,
            pin=pin,
            agent_id=agent_id,
        )
        node_dict = node.to_dict() if hasattr(node, "to_dict") else dict(node)
        return {
            **node_dict,
            "status": "ok",
            "agent_id": agent_id,
            "pill_id": pill_id,
            "pill": self._serialize_xray_pill(target_pill),
        }

    def handle_jsonrpc(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle standard MCP JSON-RPC 2.0 requests (`initialize`, `tools/list`, `tools/call`)."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "serverInfo": {
                            "name": "context-palace-mcp",
                            "version": "0.1.0",
                        },
                        "capabilities": {
                            "tools": {"listChanged": False},
                        },
                    },
                }

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": self.list_tools(),
                    },
                }

            if method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                payload = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, indent=2),
                            }
                        ],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Method not found: {method}",
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": str(exc),
                },
            }
