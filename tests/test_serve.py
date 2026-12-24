"""Tests for the FastAPI wrapper, with vLLM replaced by a mock transport."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import serve_vllm  # noqa: E402


@pytest.fixture()
def client():
    def vllm(request):
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        content = "```sql\nSELECT 1;\n```"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(serve_vllm.app) as c:
        serve_vllm.app.state.client = httpx.AsyncClient(
            base_url="http://vllm", transport=httpx.MockTransport(vllm)
        )
        yield c


def test_sql_returns_the_cleaned_query(client):
    r = client.post("/sql", json={"schema": "CREATE TABLE t (a INT)", "question": "one"})
    assert r.status_code == 200
    assert r.json()["sql"] == "SELECT 1"


def test_streaming_is_refused_instead_of_crashing(client):
    r = client.post("/v1/chat/completions", json={"messages": [], "stream": True})
    assert r.status_code == 400
