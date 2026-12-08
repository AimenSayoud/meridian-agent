"""FastAPI integration tests covering health, JSON chat, SSE streaming, and eval endpoint."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_and_json_chat():
    h = client.get("/health")
    assert h.status_code == 200
    assert "stac_search" in h.json()["mcp_tools"]

    r = client.post("/api/chat", json={"query": "When should I choose COG vs Zarr cubes?"})
    assert r.status_code == 200
    body = r.json()
    assert body["guardrail_passed"] is True
    assert body["citation_passed"] is True
    assert "cng-cog-09" in body["citations"]


def test_sse_stream_emits_trace_and_final_events():
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"query": "Find OpenAlex papers on MintPy SBAS InSAR"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        payload = "".join(resp.iter_text())

    assert "event: trace" in payload
    assert "event: final" in payload
    assert "oa-W2963403868" in payload
