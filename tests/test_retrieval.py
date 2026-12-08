"""Unit tests verifying Hybrid BM25 + Vector + RRF + Reranking outperforms vector-only on exact codes."""

from meridian.retrieval import HybridRetriever


def test_hybrid_rerank_retrieves_exact_technical_codes():
    ret = HybridRetriever()
    cases = [
        ("SCL class 9 high probability cloud masking", "s2-scl-06"),
        ("SNAPHU phase unwrapping in ASF HyP3 and MintPy", "s1-hyp3-03"),
        ("EPSG:32634 geodesic ST_Area in PostGIS", "gis-postgis-10"),
        ("EGM2008 vertical datum bias vs ICESat-2", "gis-geoid-11"),
        ("Dual-pol Sentinel-1 RVI formula 4 * VH / (VV + VH)", "s1-rvi-05"),
    ]
    for query, expected_id in cases:
        hits = ret.retrieve(query, top_k=3, mode="hybrid_rerank")
        assert hits[0].chunk.doc_id == expected_id, f"Expected {expected_id} first for '{query}', got {hits[0].chunk.doc_id}"


def test_hybrid_improves_or_matches_vector_only_mrr():
    ret = HybridRetriever()
    exact_queries = [
        ("ISCE3 CSLC burst", "s1-isce3-04"),
        ("SCL class 9", "s2-scl-06"),
        ("EGM2008 geoid", "gis-geoid-11"),
        ("SNAPHU MintPy", "s1-hyp3-03"),
        ("EPSG:32634 PostGIS", "gis-postgis-10"),
    ]

    def mrr(mode: str) -> float:
        total = 0.0
        for q, eid in exact_queries:
            ids = [h.chunk.doc_id for h in ret.retrieve(q, top_k=5, mode=mode)]
            total += (1.0 / (ids.index(eid) + 1)) if eid in ids else 0.0
        return total / len(exact_queries)

    assert mrr("hybrid_rerank") >= mrr("vector_only")
    assert mrr("hybrid_rerank") >= 0.90
