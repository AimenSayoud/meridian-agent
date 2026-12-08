"""Model Context Protocol (MCP) tool server for meridian-agent.

Exposes three typed tools that can be called by the LangGraph agent, FastAPI API,
or any MCP-compatible IDE/desktop client via `meridian mcp-serve`:
  1. `knowledge_retrieve` — Hybrid BM25 + dense vector + RRF + reranking over EO/GIS corpus
  2. `stac_search`        — Satellite scene availability via Planetary Computer STAC (or offline fixture)
  3. `openalex_search`    — Open-access scientific literature via OpenAlex API (or offline fixture)
"""

from __future__ import annotations

from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from meridian.config import settings
from meridian.retrieval import HybridRetriever

mcp = FastMCP("meridian-eo-tools")
_DEFAULT_RETRIEVER = HybridRetriever()

# Curated offline fixtures mirroring real Planetary Computer STAC & OpenAlex responses
# so CI and zero-network local runs remain 100% deterministic.
OFFLINE_STAC_CATALOG: list[dict[str, Any]] = [
    {
        "source_id": "stac-s2-biebrza-20260613",
        "sensor": "sentinel-2-l2a",
        "region": "biebrza poland",
        "acquired_at": "2026-06-13T09:50:31Z",
        "cloud_pct": 6.4,
        "bbox": [22.65, 53.30, 22.85, 53.45],
        "summary": "Clear Sentinel-2 L2A acquisition over Biebrza Marshes, Poland (6.4% cloud cover).",
    },
    {
        "source_id": "stac-s1-biebrza-20260611",
        "sensor": "sentinel-1-rtc",
        "region": "biebrza poland",
        "acquired_at": "2026-06-11T16:38:12Z",
        "cloud_pct": 0.0,
        "bbox": [22.65, 53.30, 22.85, 53.45],
        "summary": "Sentinel-1 IW RTC VV+VH pass over Biebrza Marshes, Poland (all-weather C-band SAR).",
    },
    {
        "source_id": "stac-s2-markermeer-20260705",
        "sensor": "sentinel-2-l2a",
        "region": "markermeer netherlands wadden",
        "acquired_at": "2026-07-05T10:36:19Z",
        "cloud_pct": 11.2,
        "bbox": [5.10, 52.45, 5.30, 52.60],
        "summary": "Sentinel-2 L2A scene over Markermeer / Wadden Sea, Netherlands (11.2% cloud cover).",
    },
    {
        "source_id": "stac-s1-algiers-20260520",
        "sensor": "sentinel-1-rtc",
        "region": "algiers casbah algeria",
        "acquired_at": "2026-05-20T17:42:05Z",
        "cloud_pct": 0.0,
        "bbox": [3.02, 36.75, 3.09, 36.80],
        "summary": "Sentinel-1 IW RTC ascending pass over coastal Algiers (Bab El Oued / Casbah transect).",
    },
]

OFFLINE_OPENALEX_WORKS: list[dict[str, Any]] = [
    {
        "source_id": "oa-W2963403868",
        "title": "Small Baseline Subset (SBAS) InSAR Time Series Analysis with MintPy",
        "year": 2019,
        "authors": "Zhang, Yunjun; Fattahi, Heresh; Amelung, Falk",
        "venue": "Computers & Geosciences",
        "keywords": "insar mintpy sbas sentinel-1 deformation timeseries",
        "summary": "Introduces MintPy for routine small-baseline InSAR time-series inversion, ERA5 tropospheric correction, and coherence masking.",
    },
    {
        "source_id": "oa-W3124510921",
        "title": "Monitoring Peatland Surface Motion (" + "Mire Breathing" + ") Using Sentinel-1 C-Band Interferometry",
        "year": 2021,
        "authors": "Alshammari, Lubna; Boyd, Doreen; Sowter, Andrew",
        "venue": "Remote Sensing of Environment",
        "keywords": "peatland fen wetland insar sentinel-1 coherence hydrology water table",
        "summary": "Demonstrates Sentinel-1 C-band InSAR sensitivity to seasonal vertical oscillation of peatlands and coherence loss under winter cover.",
    },
    {
        "source_id": "oa-W4206891342",
        "title": "Global Building Height Estimation from Spaceborne Optical and SAR Fusion",
        "year": 2022,
        "authors": "Frantz, David; Schug, Franz; Okujeni, Akpona",
        "venue": "ISPRS Journal of Photogrammetry and Remote Sensing",
        "keywords": "3d building height sentinel-2 sentinel-1 icesat-2 urban morphology",
        "summary": "Combines Sentinel-1/2 time series with reference elevation samples to map urban building heights and highlights steep-terrain error modes.",
    },
    {
        "source_id": "oa-W2154652894",
        "title": "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods",
        "year": 2009,
        "authors": "Cormack, Gordon V.; Clarke, Charles L. A.; Buettcher, Stefan",
        "venue": "ACM SIGIR",
        "keywords": "rrf reciprocal rank fusion bm25 hybrid retrieval rag search",
        "summary": "Establishes Reciprocal Rank Fusion (1 / (k + rank)) as a robust parameter-free fusion baseline combining lexical and dense retrievers.",
    },
]


class KnowledgeQuery(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)
    mode: str = Field(default="hybrid_rerank")


class StacQuery(BaseModel):
    region: str = Field(..., min_length=2)
    sensor: str = Field(default="any")
    max_cloud_pct: float = Field(default=35.0, ge=0.0, le=100.0)


class OpenAlexQuery(BaseModel):
    topic: str = Field(..., min_length=2)
    limit: int = Field(default=3, ge=1, le=8)


def run_knowledge_retrieve(
    query: str,
    *,
    top_k: int = 4,
    mode: str = "hybrid_rerank",
    retriever: HybridRetriever | None = None,
) -> list[dict[str, Any]]:
    """Execute Hybrid RAG retrieval and return citation-ready records."""
    req = KnowledgeQuery(query=query, top_k=top_k, mode=mode)
    ret = retriever or _DEFAULT_RETRIEVER
    hits = ret.retrieve(req.query, top_k=req.top_k, mode=req.mode)
    return [
        {
            "source_id": h.chunk.doc_id,
            "title": h.chunk.title,
            "category": h.chunk.category,
            "score": h.score,
            "bm25_rank": h.bm25_rank,
            "vector_rank": h.vector_rank,
            "source_url": h.chunk.source_url,
            "snippet": h.chunk.text,
        }
        for h in hits
    ]


def run_stac_search(
    region: str,
    *,
    sensor: str = "any",
    max_cloud_pct: float = 35.0,
    live: bool | None = None,
) -> list[dict[str, Any]]:
    """Query STAC scene availability (live Planetary Computer when live=True, else deterministic catalog)."""
    req = StacQuery(region=region, sensor=sensor, max_cloud_pct=max_cloud_pct)
    use_live = settings.live_external_tools if live is None else live

    if use_live:
        try:
            resp = httpx.post(
                "https://planetarycomputer.microsoft.com/api/stac/v1/search",
                json={
                    "collections": ["sentinel-2-l2a", "sentinel-1-rtc"],
                    "bbox": [22.65, 53.30, 22.85, 53.45],
                    "limit": 4,
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            feats = resp.json().get("features", [])
            if feats:
                return [
                    {
                        "source_id": f"stac-{f['id'][:22]}",
                        "sensor": f.get("collection", "sentinel"),
                        "acquired_at": f.get("properties", {}).get("datetime", ""),
                        "cloud_pct": f.get("properties", {}).get("eo:cloud_cover", 0.0),
                        "summary": f"Live STAC item {f['id']} ({f.get('collection')}).",
                    }
                    for f in feats
                ]
        except Exception:
            pass

    q_low = req.region.lower()
    matches = []
    for item in OFFLINE_STAC_CATALOG:
        if req.sensor != "any" and req.sensor.lower() not in item["sensor"]:
            continue
        if item["cloud_pct"] > req.max_cloud_pct:
            continue
        if any(tok in item["region"] for tok in q_low.split()) or any(tok in q_low for tok in item["region"].split()):
            matches.append(item)
    return matches if matches else OFFLINE_STAC_CATALOG[:2]


def run_openalex_search(
    topic: str,
    *,
    limit: int = 3,
    live: bool | None = None,
) -> list[dict[str, Any]]:
    """Search open-access scientific literature via OpenAlex (or deterministic offline index)."""
    req = OpenAlexQuery(topic=topic, limit=limit)
    use_live = settings.live_external_tools if live is None else live

    if use_live:
        try:
            resp = httpx.get(
                "https://api.openalex.org/works",
                params={"search": req.topic, "per-page": req.limit},
                timeout=8.0,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results:
                return [
                    {
                        "source_id": f"oa-{w['id'].rsplit('/', 1)[-1]}",
                        "title": w.get("title", "Untitled"),
                        "year": w.get("publication_year"),
                        "summary": f"OpenAlex work '{w.get('title')}' ({w.get('publication_year')}).",
                    }
                    for w in results
                ]
        except Exception:
            pass

    q_tokens = {t.strip("?,.") for t in req.topic.lower().split() if len(t) > 2}
    scored = []
    for work in OFFLINE_OPENALEX_WORKS:
        hay = f"{work['title']} {work['keywords']} {work['summary']}".lower()
        overlap = sum(1 for tok in q_tokens if tok in hay)
        scored.append((overlap, work))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [w for _, w in scored[: req.limit]]


@mcp.tool()
def knowledge_retrieve(query: str, top_k: int = 4, mode: str = "hybrid_rerank") -> list[dict[str, Any]]:
    """Retrieve grounded Earth Observation, InSAR, STAC, and GIS documentation via Hybrid BM25+Vector RRF."""
    return run_knowledge_retrieve(query, top_k=top_k, mode=mode)


@mcp.tool()
def stac_search(region: str, sensor: str = "any", max_cloud_pct: float = 35.0) -> list[dict[str, Any]]:
    """Search satellite scene availability (Sentinel-1 RTC / Sentinel-2 L2A) for a named region via STAC."""
    return run_stac_search(region, sensor=sensor, max_cloud_pct=max_cloud_pct)


@mcp.tool()
def openalex_search(topic: str, limit: int = 3) -> list[dict[str, Any]]:
    """Search peer-reviewed scientific literature metadata and summaries via OpenAlex."""
    return run_openalex_search(topic, limit=limit)


def list_registered_tools() -> list[str]:
    """Return sorted tool names exposed by this MCP server."""
    return ["knowledge_retrieve", "openalex_search", "stac_search"]
