import httpx
import pytest

from rag_assistant.llm import LLMError, OpenAICompatibleLLM

OK_BODY = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}


def _llm(responses: list):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        item = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, json=body)

    client = httpx.Client(base_url="http://llm.test/v1", transport=httpx.MockTransport(handler))
    return OpenAICompatibleLLM("", "", "m", max_retries=2, backoff_s=0, client=client), calls


def test_retries_on_server_error_then_succeeds():
    llm, calls = _llm([(503, {}), (200, OK_BODY)])
    assert llm.complete([{"role": "user", "content": "x"}]) == "hi"
    assert len(calls) == 2


def test_retries_on_network_error():
    llm, calls = _llm([httpx.ConnectError("down"), (200, OK_BODY)])
    assert llm.complete([]) == "hi"
    assert len(calls) == 2


def test_client_error_fails_fast():
    llm, calls = _llm([(401, {"error": "bad key"})])
    with pytest.raises(LLMError, match="401"):
        llm.complete([])
    assert len(calls) == 1


def test_gives_up_after_max_retries():
    llm, calls = _llm([(500, {})])
    with pytest.raises(LLMError, match="3 attempts"):
        llm.complete([])
    assert len(calls) == 3
