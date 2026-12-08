"""Unit tests for the standalone MCP tool server and deterministic tool execution."""

from mcp_server.server import (
    list_registered_tools,
    run_knowledge_retrieve,
    run_openalex_search,
    run_stac_search,
)


def test_mcp_registered_tools_and_execution():
    assert set(list_registered_tools()) == {"knowledge_retrieve", "openalex_search", "stac_search"}

    rag = run_knowledge_retrieve("Sentinel-1 RVI formula", top_k=3)
    assert len(rag) == 3
    assert rag[0]["source_id"] == "s1-rvi-05"

    stac = run_stac_search("Biebrza Poland", sensor="sentinel-2", live=False)
    assert len(stac) >= 1
    assert stac[0]["source_id"] == "stac-s2-biebrza-20260613"

    oa = run_openalex_search("MintPy SBAS InSAR", limit=2, live=False)
    assert len(oa) == 2
    assert oa[0]["source_id"] == "oa-W2963403868"
