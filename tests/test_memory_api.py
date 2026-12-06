import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.tools.agentmem import episode_store

SID = "aaaaaaaa-0000-4000-8000-000000000001"


@pytest.fixture
def client(tmp_path, monkeypatch, request):
    project = tmp_path / "memory" / "todoapp"
    count = getattr(request, "param", 1)
    transcripts = []
    for i in range(count):
        sid = SID[:-1] + str(i + 1)
        source = tmp_path / f"{sid}.jsonl"
        text = "Postgres avoids SQLite write locks." + ("x" * 760_000 if count > 1 else "")
        source.write_text("\n".join(json.dumps({
            "type": role, "sessionId": sid, "cwd": "/work/todoapp", "uuid": f"m{n}",
            "timestamp": f"2026-03-10T14:00:{i}{n}Z", "message": {"role": role, "content": content},
        }) for n, (role, content) in enumerate([
            ("user", text), ("assistant", "Switched the database to Postgres."),
        ])), encoding="utf-8")
        transcripts.append(str(source))
    with closing(episode_store.connect(str(project / "episodes.db"))) as con:
        episode_store.ingest(con, transcripts, scope_of=lambda _: "todoapp")
    token = tmp_path / "core-token"
    token.write_text("test-internal-credential\n", encoding="utf-8")
    monkeypatch.delenv("AGENTMEM_CONFIG", raising=False)
    monkeypatch.delenv("AGENTMEM_ENABLE_LLM", raising=False)
    monkeypatch.setenv("CORE_TOKEN_FILE", str(token))
    monkeypatch.setenv("AGENTMEM_UNAUTHENTICATED_DEMO", "1")  # Cannot override a configured token.
    monkeypatch.setenv("AGENTMEM_DATA_DIR", str(project.parent))
    with TestClient(app, headers={"Authorization": "Bearer test-internal-credential"}) as http:
        yield http


def test_search_and_encoded_episode_use_real_store(client):
    found = client.post("/v1/search", json={"query": "Postgres", "scope": "todoapp", "category_mode": "ignore"})
    assert found.status_code == 200
    assert [item["episode"]["episode_id"] for item in found.json()["results"]] == [f"{SID}#1"]
    episode = client.get(f"/v1/episodes/{SID}%231?detail=L1")
    assert episode.status_code == 200
    assert "SQLite write locks" in episode.json()["messages"]["L1"]["request"]
    assert client.get(f"/v1/episodes/{SID}%232").status_code == 404


def test_validation_and_llm_disabled_are_not_success(client):
    invalid = client.post("/v1/search", json={"query": ""})
    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "INVALID_ARGUMENT"
    for extra in ({"scope": ["todoapp"]}, {"filters": {"repo_id": ["todoapp"]}}):
        invalid = client.post("/v1/search", json={"query": "Postgres", **extra})
        assert invalid.status_code == 400
        assert invalid.json()["error"]["code"] == "INVALID_ARGUMENT"
    classify = client.post("/v1/classify", json={"query": "Postgres"})
    assert classify.status_code == 503
    assert classify.json()["error"]["code"] == "CLASSIFIER_FAILED"


def test_mcp_remains_compatible_with_existing_client(client):
    call = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "memory_status", "arguments": {},
        "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"},
    }})
    assert call.status_code == 200
    assert call.json()["result"]["structuredContent"]["projects"]["todoapp"]["episodes"]["episodes"] == 1
    assert client.get("/mcp").status_code == 405
    assert client.post("/mcp", content="{").json()["error"]["code"] == -32700


def test_direct_requests_without_internal_credential_are_rejected(client):
    assert client.get("/health", headers={"Authorization": ""}).status_code == 200
    assert client.get("/v1/episodes", headers={"Authorization": ""}).status_code == 401
    assert client.post("/mcp", json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401


@pytest.mark.parametrize("client", [3], indirect=True)
def test_byte_limited_episode_pages_do_not_skip_results(client):
    page = client.get("/v1/episodes", params={"scope": "todoapp", "limit": 25})
    ids, pages, total_bytes = [], 0, 0
    while True:
        assert page.status_code == 200
        assert len(page.content) <= 2 * 1024 * 1024
        data = page.json()
        assert data["items"] and data["total"] == 3
        ids.extend(item["episode_id"] for item in data["items"])
        pages += 1
        total_bytes += len(page.content)
        if data["next_cursor"] is None:
            break
        assert pages < 3
        page = client.get("/v1/episodes", params={"scope": "todoapp", "limit": 25, "cursor": data["next_cursor"]})
    assert ids == [f"{SID[:-1]}{i}#1" for i in (1, 2, 3)]
    assert pages > 1 and total_bytes > 2 * 1024 * 1024
