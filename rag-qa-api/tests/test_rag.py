import json

import httpx
import numpy as np
from fastapi.testclient import TestClient

from rag import generator
from rag.api import app
from rag.chunking import Chunk, split_markdown
from rag.pipeline import NOT_FOUND, Assistant
from rag.retrieval import Dense


def test_chunking_uses_section_titles():
    chunks = split_markdown("# Doc\n## One\nalpha beta\n## Two\ngamma", "doc.md")
    assert [(c.title, c.text) for c in chunks] == [("One", "alpha beta"), ("Two", "gamma")]


def test_retrieval_finds_the_right_file(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    result = Assistant(use_dense=False).ask("What is the difference between precision and recall?")
    assert result["mode"] == "extractive"
    assert result["sources"][0]["file"] == "classification-metrics.md"


def test_unrelated_question_is_not_answered():
    assert Assistant(use_dense=False).ask("zzz qqq")["answer"] == NOT_FOUND


def test_llm_request_contains_numbered_context(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content), url=str(request.url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok [1]"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    answer = generator.generate("why?", [Chunk("a.md", "T", "body")], client)
    assert answer == "ok [1]"
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert "[1] T: body" in seen["messages"][1]["content"]


def test_dense_ranking_with_a_stub_encoder():
    class Stub:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts])

    dense = Dense([Chunk("a", "A", "dog"), Chunk("b", "B", "cat")], encoder=Stub())
    assert dense.scores("a cat").argmax() == 1


def test_api(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RAG_DENSE", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/ask", json={"question": "What is data leakage?"}).status_code == 200
        assert client.post("/ask", json={"question": "a"}).status_code == 422
