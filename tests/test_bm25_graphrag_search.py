"""Tests for Okapi BM25, SQLite FTS5, and GraphRAG retrieval across Lake, Retriever, CLI, MCP, and TUI."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from context_palace.cli import main
from context_palace.lake import ContextLake
from context_palace.mcp_server import ContextPalaceMCPServer
from context_palace.models import ConceptNode
from context_palace.retrieval import BM25Index, DualDirectionRetriever, tokenize_for_bm25
from context_palace.tui import MemoryPalaceTUI


def _build_graphrag_lake(db_path: str = ":memory:") -> tuple[ContextLake, dict[str, float]]:
    lake = ContextLake(db_path)
    t1 = 1_700_000_100.0
    t2 = 1_700_000_200.0

    # Historical revision to verify bitemporal time-travel search
    auth = lake.create_concept(
        canonical_name="oauth_gateway",
        category="architecture",
        value="Legacy HMAC gateway v1",
        summary="Entry point validating incoming API sessions",
        confidence=0.95,
        timestamp=t1,
    )
    lake.update_concept(
        auth.node_id,
        new_value="OAuth2 JWT gateway validating RS256 tokens",
        summary="Entry point enforcing OAuth2 RS256 JWT validation",
        confidence=0.97,
        timestamp=t2,
    )

    # Strong 1-hop neighbor (minimal lexical overlap with "oauth_gateway")
    rot = lake.create_concept(
        canonical_name="signing_key_rotation",
        category="security",
        value="Rotate asymmetric RS256 keypairs every 24h",
        summary="Automated key lifecycle schedule",
        confidence=0.90,
        timestamp=t2,
    )
    # 2-hop neighbor with ZERO lexical overlap with query "oauth gateway"
    hsm = lake.create_concept(
        canonical_name="hsm_hardware_vault",
        category="infrastructure",
        value="FIPS 140-3 enclave storing root private material",
        summary="Hardware security module custody backend",
        confidence=0.92,
        timestamp=t2,
    )
    # Weak 1-hop noise neighbor
    weak = lake.create_concept(
        canonical_name="telemetry_banner",
        category="ui",
        value="Show footer banner when gateway debug mode enabled",
        summary="Minor status banner text",
        confidence=0.50,
        timestamp=t2,
    )
    # Completely disconnected noise
    lake.create_concept(
        canonical_name="css_palette_tokens",
        category="ui",
        value="Mint dark palette hex colors for dashboard chrome",
        summary="Frontend styling variables",
        confidence=0.80,
        timestamp=t2,
    )

    lake.add_edge(auth.node_id, rot.node_id, "depends_on", weight=1.0, timestamp=t2)
    lake.add_edge(rot.node_id, hsm.node_id, "stored_in", weight=0.95, timestamp=t2)
    lake.add_edge(auth.node_id, weak.node_id, "logged_by", weight=0.05, timestamp=t2)

    lake.record_chat_turns(
        "agent-alpha",
        [
            {"turn_id": 1, "role": "user", "content": "Wire oauth_gateway to signing_key_rotation and HSM vault.", "timestamp": t2},
            {"turn_id": 2, "role": "assistant", "content": "Updated RS256 token verification.", "timestamp": t2 + 1},
            {"turn_id": 3, "role": "assistant", "content": "Adjusted dashboard CSS margin spacing.", "timestamp": t2 + 2},
        ],
    )
    return lake, {"t1": t1, "t2": t2}


def test_tokenize_and_okapi_bm25_invariants() -> None:
    tokens = tokenize_for_bm25("jwt_authentication ContextLake redis-cluster v2")
    assert tokens == ["jwt", "authentication", "context", "lake", "redis", "cluster", "v2"]

    docs = [
        ("short_focused", "vector database index"),
        ("padded_verbose", "vector " + " ".join(["filler"] * 40)),
        ("repeated_tf", "vector vector vector database index"),
        ("common_only", "database storage engine"),
        ("common_noise_1", "database table row"),
        ("common_noise_2", "database backup plan"),
    ]
    idx = BM25Index.from_documents(docs, k1=1.2, b=0.75)

    # Rare term ("vector") has higher IDF than common term ("database")
    assert idx.idf("vector") > idx.idf("database")

    # Document length normalization controlled by b
    score_concise_b1 = idx.score("vector", "short_focused", b=1.0)
    score_padded_b1 = idx.score("vector", "padded_verbose", b=1.0)
    assert score_concise_b1 > score_padded_b1

    # Term-frequency saturation controlled by k1
    s_rep_k0 = idx.score("vector", "repeated_tf", k1=0.0)
    s_short_k0 = idx.score("vector", "short_focused", k1=0.0)
    # When k1=0, TF has no additional effect inside the numerator/denominator
    assert pytest.approx(s_rep_k0, abs=1e-5) != idx.score("vector", "repeated_tf", k1=2.0)
    assert s_rep_k0 > 0.0 and s_short_k0 > 0.0

    idx_k2 = BM25Index.from_documents(
        [("tf1", "alpha"), ("tf3", "alpha alpha alpha")],
        k1=2.0,
        b=0.0,
    )
    assert idx_k2.score("alpha", "tf3") > idx_k2.score("alpha", "tf1")


def test_lake_fts5_sync_tombstones_and_backfill(tmp_path: Path) -> None:
    db_file = tmp_path / "backfill_lake.db"

    # Simulate an existing DB created before FTS5 tables/triggers existed
    lake = ContextLake(str(db_file))
    n1 = lake.create_concept("cache_strategy", "architecture", "Redis cluster LRU cache")
    n2 = lake.create_concept("search_pipeline", "architecture", "Okapi BM25 and GraphRAG")
    lake.record_chat_turns(
        "agent-1",
        [{"turn_id": 1, "role": "user", "content": "Tune Redis eviction policy for cluster."}],
    )
    lake.close()

    raw_conn = sqlite3.connect(str(db_file))
    raw_conn.executescript(
        """
        DROP TRIGGER IF EXISTS trg_concept_nodes_fts_ai;
        DROP TRIGGER IF EXISTS trg_concept_nodes_fts_ad;
        DROP TRIGGER IF EXISTS trg_concept_nodes_fts_au;
        DROP TRIGGER IF EXISTS trg_chat_turns_fts_ai;
        DROP TRIGGER IF EXISTS trg_chat_turns_fts_ad;
        DROP TRIGGER IF EXISTS trg_chat_turns_fts_au;
        DROP TABLE IF EXISTS concept_nodes_fts;
        DROP TABLE IF EXISTS chat_turns_fts;
        """
    )
    raw_conn.commit()
    raw_conn.close()

    # Re-opening ContextLake automatically recreates FTS5 tables and backfills pre-existing rows
    reopened = ContextLake(str(db_file))
    hits = reopened.search_concepts_with_scores("GraphRAG BM25", limit=10)
    assert hits
    assert hits[0][0].node_id == n2.node_id
    assert hits[0][1] > 0.0

    # Update updates FTS index cleanly
    reopened.update_concept(n1.node_id, new_value="Valkey distributed sharded cache")
    assert [n.node_id for n in reopened.search_concepts("Valkey")] == [n1.node_id]

    # Soft delete hides from default search unless include_tombstoned=True
    assert reopened.delete_concept(n1.node_id, hard=False) is True
    assert reopened.search_concepts("Valkey") == []
    assert [n.node_id for n in reopened.search_concepts("Valkey", include_tombstoned=True)] == [n1.node_id]

    # Chat turn FTS5 BM25 search works cleanly
    turn_hits = reopened.search_chat_turns("Redis eviction", agent_id="agent-1")
    assert len(turn_hits) == 1
    assert turn_hits[0]["turn_id"] == 1
    assert turn_hits[0]["bm25_score"] > 0.0
    reopened.close()


def test_graphrag_ppr_multihop_bitemporal_and_bm25_modes() -> None:
    lake, ts = _build_graphrag_lake()
    retriever = DualDirectionRetriever(lake)

    # Pure BM25 mode returns lexical hits only (hops=0 default)
    bm25_res = retriever.search_memory("OAuth2 RS256", mode="bm25", k1=1.5, b=0.75)
    assert bm25_res.mode == "bm25"
    assert bm25_res.k1 == 1.5
    assert bm25_res.b == 0.75
    bm25_names = {n.canonical_name for n in bm25_res.nodes}
    assert "oauth_gateway" in bm25_names
    assert "hsm_hardware_vault" not in bm25_names
    assert "css_palette_tokens" not in bm25_names

    # GraphRAG mode expands 2 hops via Personalized PageRank without lexical overlap
    graph_res = retriever.search_memory(
        "oauth_gateway",
        mode="graphrag",
        top_k=1,
        hops=2,
        include_turns=True,
    )
    names = [n.canonical_name for n in graph_res.nodes]
    assert "oauth_gateway" in names
    assert "signing_key_rotation" in names
    assert "hsm_hardware_vault" in names
    assert "css_palette_tokens" not in names

    # Strong neighbor (w=1.0) gets strictly higher PPR score than weak neighbor (w=0.05)
    hit_by_name = {h.node.canonical_name: h for h in graph_res.hits}
    assert hit_by_name["signing_key_rotation"].ppr_score > hit_by_name["telemetry_banner"].ppr_score
    assert graph_res.paths
    assert any("stored_in" in p.path_description for p in graph_res.paths)
    assert graph_res.communities
    assert graph_res.chat_turns
    assert "hsm_hardware_vault" in graph_res.context_text

    # Bitemporal point-in-time search at t1 finds legacy HMAC value before t2 update
    hist_res = retriever.search_memory("HMAC legacy", mode="bm25", as_of=ts["t1"])
    assert len(hist_res.nodes) == 1
    assert "Legacy HMAC" in hist_res.nodes[0].active_value

    curr_res = retriever.search_memory("HMAC legacy", mode="bm25")
    assert curr_res.nodes == []
    lake.close()


def test_cli_mcp_and_tui_bm25_graphrag_integration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_file = str(tmp_path / "integration.db")
    lake, _ = _build_graphrag_lake(db_file)

    # 1. MCP Server checks: base list_tools() preserves exact 6 tool names; include_v2 adds context_search
    mcp = ContextPalaceMCPServer(lake=lake)
    base_names = [t["name"] for t in mcp.list_tools(include_v2=False)]
    assert base_names == [
        "context_query",
        "context_inject_capsule",
        "context_upsert",
        "context_forget",
        "context_time_travel",
        "context_window_status",
    ]
    v2_names = [t["name"] for t in mcp.get_tool_definitions()]
    assert "context_search" in v2_names

    mcp_res = mcp.call_tool(
        "context_search",
        {"query": "oauth_gateway", "mode": "graphrag", "hops": 2, "top_k": 1, "include_turns": True},
    )
    assert any(h["canonical_name"] == "hsm_hardware_vault" for h in mcp_res["hits"])
    assert mcp_res["communities"]
    assert mcp_res["turn_count"] >= 1

    # 2. TUI integration: GraphRAG neighbors survive _fetch_concepts_and_edges, and handle_command supports search
    tui = MemoryPalaceTUI(lake=lake, retriever=DualDirectionRetriever(lake))
    fetched_nodes, fetched_edges, _ = tui._fetch_concepts_and_edges(search_query="oauth_gateway")
    assert any(n.canonical_name == "signing_key_rotation" for n in fetched_nodes)
    assert fetched_edges

    cmd_res = tui.handle_command("graphrag oauth_gateway")
    assert cmd_res["status"] == "ok"
    assert cmd_res["action"] == "search"
    assert cmd_res["mode"] == "graphrag"
    assert any(h["canonical_name"] == "signing_key_rotation" for h in cmd_res["hits"])

    slash_res = tui.handle_command("/RS256")
    assert slash_res["status"] == "ok"
    assert slash_res["count"] >= 1
    lake.close()

    # 3. CLI search command (--json and human table output)
    capsys.readouterr()
    rc = main(
        [
            "--db",
            db_file,
            "search",
            "oauth",
            "gateway",
            "--mode",
            "graphrag",
            "--top-k",
            "1",
            "--hops",
            "2",
            "--k1",
            "1.4",
            "--b",
            "0.7",
            "--include-turns",
            "--json",
        ]
    )
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["mode"] == "graphrag"
    assert cli_json["k1"] == 1.4
    assert cli_json["b"] == 0.7
    assert any(n["canonical_name"] == "hsm_hardware_vault" for n in cli_json["nodes"])
    assert cli_json["turn_count"] >= 1

    rc_table = main(["--db", db_file, "search", "signing_key_rotation", "--mode", "bm25"])
    assert rc_table == 0
    table_out = capsys.readouterr().out
    assert "signing_key_rotation" in table_out
    assert "BM25" in table_out


def test_fake_lake_and_mcp_jsonrpc_bm25_graphrag() -> None:
    from context_palace.models import RelationEdge

    class _FakeLake:
        def __init__(self) -> None:
            now = time.time()
            self._nodes = [
                ConceptNode("n1", "graph_engine", "architecture", "Personalized PageRank over edges", "GraphRAG traversal", 0.9, False, [], "a1", now, now, False),
                ConceptNode("n2", "adjacency_matrix", "architecture", "Sparse transition weights", "Normalized weights", 0.85, False, [], "a1", now, now, False),
            ]
            self._edges = [
                RelationEdge("e1", "n1", "n2", "powered_by", 1.0, "a1", now, None),
            ]

        def list_concepts(self, include_tombstoned: bool = False):
            return list(self._nodes)

        def list_edges(self, active_only: bool = True):
            return list(self._edges)

    fake_lake = _FakeLake()
    mcp = ContextPalaceMCPServer(lake=fake_lake)
    resp = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "context_search",
                "arguments": {"query": "PageRank", "mode": "graphrag", "hops": 1, "top_k": 1},
            },
        }
    )
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["mode"] == "graphrag"
    assert [n["canonical_name"] for n in payload["nodes"]] == ["graph_engine", "adjacency_matrix"]
    assert payload["hits"][0]["bm25_score"] > 0.0
    assert payload["hits"][1]["hop_distance"] == 1

    # mode=fts5 also gracefully falls back on fake lakes without SQLite
    fts_fallback = DualDirectionRetriever(fake_lake).search_memory("PageRank", mode="fts5")
    assert [n.canonical_name for n in fts_fallback.nodes] == ["graph_engine"]

