import json

import pytest
from fastapi.testclient import TestClient

from rag_recall.api.app import create_app
from rag_recall.api.security import RateLimiter
from rag_recall.generation.llm import LLMError
from rag_recall.service import RagService
from tests.test_service import offline_settings

LEAVE = b"# Leave\nEmployees receive 24 days of paid annual leave."


def make_client(tmp_path, **overrides):
    settings = offline_settings(tmp_path, **overrides)
    service = RagService.create(settings)
    client = TestClient(create_app(settings, service), base_url="http://127.0.0.1")
    return client, service


@pytest.fixture
def client(tmp_path):
    client, service = make_client(tmp_path)
    with client:
        response = client.post("/v1/documents", files={"file": ("leave.md", LEAVE)})
        assert response.status_code == 201
        yield client
    service.close()


def test_query_and_metrics(client):
    body = client.post("/v1/query", json={"question": "annual leave days"}).json()
    assert "24 days" in body["text"] and body["sources"][0]["source"] == "uploads/leave.md"
    assert 'rag_queries_total{outcome="answered"} 1.0' in client.get("/metrics").text
    assert client.get("/readyz").json()["documents"] == 1


def test_stream_emits_events(client):
    response = client.post("/v1/query/stream", json={"question": "annual leave days"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
    assert [events[0]["type"], events[-1]["type"]] == ["sources", "done"]


def test_document_lifecycle(client):
    assert client.delete("/v1/documents/uploads/leave.md").status_code == 204
    assert client.delete("/v1/documents/uploads/leave.md").status_code == 404
    assert client.get("/v1/documents").json() == []


def test_upload_validation(client):
    assert client.post("/v1/documents", files={"file": ("x.exe", b"a")}).status_code == 415
    assert client.post("/v1/documents", files={"file": ("x.pdf", b"junk")}).status_code == 422
    assert client.post("/v1/documents", files={"file": ("x.txt", b"  ")}).status_code == 422
    traversal = client.post("/v1/documents", files={"file": ("../../etc/passwd.txt", b"hi")})
    assert traversal.json()["source"] == "uploads/passwd.txt"


def test_input_validation(client):
    assert client.post("/v1/query", json={"question": ""}).status_code == 422
    bad_session = {"question": "x", "session_id": "../x"}
    assert client.post("/v1/query", json=bad_session).status_code == 422


def test_cross_origin_requests_are_refused(client):
    response = client.post(
        "/v1/query", json={"question": "x"}, headers={"Origin": "https://evil.example"}
    )
    assert response.status_code == 403


def test_unknown_host_is_refused_without_an_api_key(client):
    assert client.get("/healthz", headers={"Host": "evil.example"}).status_code == 400


def test_ui_is_served_with_a_content_security_policy(client):
    page = client.get("/")
    assert "Rag-recall" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


def test_model_outage(tmp_path):
    client, service = make_client(tmp_path)

    class Down:
        name = "down"

        def stream(self, messages):
            raise LLMError("offline")

    with client:
        client.post("/v1/documents", files={"file": ("leave.md", LEAVE)})
        service.llm = Down()
        assert client.post("/v1/query", json={"question": "annual leave"}).status_code == 502
        stream = client.post("/v1/query/stream", json={"question": "annual leave"})
        assert '"type": "error"' in stream.text


def test_api_key_size_limit_and_rate_limit(tmp_path):
    client, _ = make_client(tmp_path, api_key="s3cret", rate_limit_per_minute=3, max_upload_bytes=4)
    with client:
        assert client.get("/v1/documents").status_code == 401
        headers = {"X-API-Key": "s3cret"}
        assert client.get("/v1/documents", headers=headers).status_code == 200
        large = client.post("/v1/documents", files={"file": ("a.txt", b"12345")}, headers=headers)
        assert large.status_code == 413
        assert client.get("/v1/documents", headers=headers).status_code == 429
        assert client.get("/healthz").status_code == 200


def test_rate_limit_window_resets():
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0])
    assert limiter.allow("a") and not limiter.allow("a")
    now[0] = 61
    assert limiter.allow("a")
