import pytest
from fastapi.testclient import TestClient

from rag_assistant.api import build_llm, create_app
from rag_assistant.config import Settings
from rag_assistant.context import build_messages
from rag_assistant.demo import NOTICE, SUMMARY_PREFIX, ExtractiveLLM
from rag_assistant.llm import OpenAICompatibleLLM


def test_quotes_relevant_sentence_with_source(retriever):
    question = "How many unused days can be carried over?"
    chunks = retriever.search(question, k=4)
    messages, _ = build_messages(question, chunks, "", [], budget=3000)

    answer = ExtractiveLLM().complete(messages)

    assert answer.startswith(NOTICE)
    assert "carried over" in answer
    assert "[leave-policy.md]" in answer


def test_nothing_relevant():
    messages, _ = build_messages("zebra xylophone", [], "", [], budget=3000)
    assert "couldn't find" in ExtractiveLLM().complete(messages)


def test_auto_backend_picks_demo_without_key():
    assert isinstance(build_llm(Settings(_env_file=None)), ExtractiveLLM)


def test_auto_backend_uses_real_model_when_configured():
    configured = Settings(_env_file=None, llm_base_url="http://localhost:8080/v1")
    assert isinstance(build_llm(configured), OpenAICompatibleLLM)


@pytest.fixture
def demo_client(settings, retriever):
    return TestClient(create_app(settings, llm=ExtractiveLLM(), retriever=retriever))


def _ask_all(client, questions: list[str]) -> str:
    cid = client.post("/conversations").json()["id"]
    for q in questions:
        client.post(f"/conversations/{cid}/messages", json={"content": q})
    return client.get(f"/conversations/{cid}").json()["summary"]


def test_demo_summary_carries_earlier_questions_forward(demo_client):
    # settings fixture: summarize after 4 pending messages, keep 2, so turns 3 and 5 fold
    summary = _ask_all(demo_client, [f"question {i}" for i in range(5)])
    assert all(f"question {i}" in summary for i in range(4))


def test_demo_summary_drops_oldest_questions_first(demo_client):
    # ~160 chars each: questions 0-7 get folded, only the newest three fit in 600 chars
    summary = _ask_all(demo_client, [f"question {i} " + "x" * 150 for i in range(9)])
    assert all(f"question {i}" in summary for i in (5, 6, 7))
    assert "question 4" not in summary
    assert len(summary) <= len(SUMMARY_PREFIX) + 600
