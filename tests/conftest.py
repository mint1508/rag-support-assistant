import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_assistant.api import create_app
from rag_assistant.config import Settings
from rag_assistant.embeddings import HashEmbedder
from rag_assistant.index import Retriever, build_index

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


class FakeLLM:
    """Records every call. Answers with a fixed string, or raises `error` if it's set."""

    def __init__(self, answer: str = "fake answer"):
        self.answer = answer
        self.calls: list[list[dict]] = []
        self.error: Exception | None = None

    def complete(self, messages, max_tokens=None):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.answer


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def retriever(tmp_path, embedder):
    index_dir = tmp_path / "index"
    build_index(SAMPLE_DOCS, index_dir, embedder, chunk_size=400, chunk_overlap=50)
    return Retriever(index_dir, embedder)


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        # CI also runs the suite against Postgres via TEST_DATABASE_URL.
        database_url=os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}",
        index_dir=tmp_path / "index",
        embedding_backend="hash",
        min_score=0.0,
        summarize_after_messages=4,
        keep_recent_messages=2,
    )


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(settings, llm, retriever):
    return TestClient(create_app(settings, llm=llm, retriever=retriever))
