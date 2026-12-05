from typing import Protocol

import httpx

from .upstream import post_json


class LLM(Protocol):
    def complete(self, messages: list[dict], max_tokens: int | None = None) -> str: ...


class OpenAICompatibleLLM:
    """Talks to /chat/completions on OpenAI, Azure-style proxies, vLLM, or llama.cpp's server.

    Failures raise UpstreamError; see `upstream.post_json` for what gets retried.
    """

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60.0,
                 max_retries: int = 3, backoff_s: float = 1.0,
                 client: httpx.Client | None = None):
        self._model = model
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(base_url=base_url, headers=headers,
                                              timeout=timeout_s)

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> str:
        payload: dict = {"model": self._model, "messages": messages, "temperature": 0.2}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        return post_json(self._client, "/chat/completions", payload, _answer_text,
                         self._max_retries, self._backoff_s)


def _answer_text(body: dict) -> str:
    return body["choices"][0]["message"]["content"] or ""
