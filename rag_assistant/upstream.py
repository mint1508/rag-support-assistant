"""HTTP calls to model endpoints (chat completions and embeddings), with one retry policy."""

import logging
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

T = TypeVar("T")


class UpstreamError(Exception):
    """A model endpoint failed.

    `retryable` is False when trying again can't help: a 4xx (bad key, unknown model) or a
    response we can't parse. That usually means misconfiguration, so it's reported as such.
    """

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


def post_json(client: httpx.Client, path: str, payload: dict, parse: Callable[[dict], T],
              max_retries: int, backoff_s: float) -> T:
    """POST `payload` and return `parse(response body)`.

    Retries rate limits, 5xx and network errors (timeouts included) with exponential backoff.
    Other 4xx fail fast - retrying them only hides the problem.
    """
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(path, json=payload)
        except httpx.TransportError as e:
            error = f"transport error: {e}"
        else:
            if resp.status_code == 200:
                try:
                    return parse(resp.json())
                except (ValueError, LookupError, TypeError) as e:
                    raise UpstreamError(f"{path} returned an unexpected body: {_snippet(resp)}",
                                        retryable=False) from e
            if resp.status_code not in RETRYABLE_STATUS:
                raise UpstreamError(f"{path} returned {resp.status_code}: {_snippet(resp)}",
                                    retryable=False)
            error = f"status {resp.status_code}"

        if attempt < max_retries:
            delay = backoff_s * 2**attempt
            log.warning("%s failed (%s), retry %d in %.1fs", path, error, attempt + 1, delay)
            time.sleep(delay)

    raise UpstreamError(f"{path} failed after {max_retries + 1} attempts: {error}")


def _snippet(resp: httpx.Response) -> str:
    return " ".join(resp.text.split())[:300]
