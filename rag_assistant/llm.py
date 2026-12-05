import logging
import time
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMError(Exception):
    pass


class LLM(Protocol):
    def complete(self, messages: list[dict], max_tokens: int | None = None) -> str: ...


class OpenAICompatibleLLM:
    """Talks to /chat/completions on OpenAI, Azure-style proxies, vLLM, or llama.cpp's server.

    Retries rate limits, 5xx and network errors with exponential backoff.
    Other 4xx (bad key, bad request) fail fast - retrying them only hides the problem.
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

        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.post("/chat/completions", json=payload)
            except httpx.TransportError as e:
                error: str = f"transport error: {e}"
            else:
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"] or ""
                if resp.status_code not in RETRYABLE_STATUS:
                    raise LLMError(f"LLM returned {resp.status_code}: {resp.text[:300]}")
                error = f"status {resp.status_code}"

            if attempt < self._max_retries:
                delay = self._backoff_s * 2**attempt
                log.warning("LLM call failed (%s), retry %d in %.1fs", error, attempt + 1, delay)
                time.sleep(delay)

        raise LLMError(f"LLM call failed after {self._max_retries + 1} attempts: {error}")
