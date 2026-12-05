import httpx
import numpy as np
import pytest

from rag_assistant.embeddings import OpenAIEmbedder
from rag_assistant.llm import OpenAICompatibleLLM
from rag_assistant.upstream import UpstreamError

OK_BODY = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
EMBED_BODY = {"data": [{"index": 1, "embedding": [0.0, 2.0]},
                       {"index": 0, "embedding": [3.0, 0.0]}]}


def _client(responses: list, calls: list) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        item = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        status, body = item
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    return httpx.Client(base_url="http://model.test/v1", transport=httpx.MockTransport(handler))


def _llm(responses: list):
    calls = []
    llm = OpenAICompatibleLLM("", "", "m", max_retries=2, backoff_s=0,
                              client=_client(responses, calls))
    return llm, calls


def _embedder(responses: list):
    calls = []
    embedder = OpenAIEmbedder("", "", "e", max_retries=2, backoff_s=0,
                              client=_client(responses, calls))
    return embedder, calls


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
    with pytest.raises(UpstreamError, match="401") as e:
        llm.complete([])
    assert not e.value.retryable
    assert len(calls) == 1


def test_gives_up_after_max_retries():
    llm, calls = _llm([(500, {})])
    with pytest.raises(UpstreamError, match="3 attempts") as e:
        llm.complete([])
    assert e.value.retryable
    assert len(calls) == 3


@pytest.mark.parametrize("body", ["<html>proxy login</html>", {"error": "no choices"}])
def test_unexpected_200_body_is_an_upstream_error(body):
    llm, calls = _llm([(200, body)])
    with pytest.raises(UpstreamError, match="unexpected body") as e:
        llm.complete([])
    assert not e.value.retryable
    assert len(calls) == 1


def test_embedder_retries_rate_limit_and_keeps_input_order():
    embedder, calls = _embedder([(429, {}), (200, EMBED_BODY)])
    vectors = embedder.embed(["first", "second"])
    assert np.allclose(vectors, [[1.0, 0.0], [0.0, 1.0]])
    assert len(calls) == 2


def test_embedder_timeout_becomes_upstream_error():
    embedder, calls = _embedder([httpx.ReadTimeout("slow")])
    with pytest.raises(UpstreamError, match="3 attempts"):
        embedder.embed(["q"])
    assert len(calls) == 3
