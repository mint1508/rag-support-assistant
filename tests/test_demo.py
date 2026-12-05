from rag_assistant.api import build_llm
from rag_assistant.config import Settings
from rag_assistant.context import build_messages
from rag_assistant.demo import NOTICE, ExtractiveLLM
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
