import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

from .config import Settings
from .upstream import post_json


class Embedder(Protocol):
    name: str
    default_min_score: float

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalized vectors."""
        ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class OpenAIEmbedder:
    """Any OpenAI-compatible /embeddings endpoint, with the same retries as the chat client."""

    def __init__(self, base_url: str, api_key: str, model: str, batch_size: int = 64,
                 timeout_s: float = 60.0, max_retries: int = 3, backoff_s: float = 1.0,
                 client: httpx.Client | None = None):
        self.name = f"openai:{model}"
        self.default_min_score = 0.25
        self._model = model
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(base_url=base_url, headers=headers,
                                              timeout=timeout_s)

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            payload = {"model": self._model, "input": texts[i : i + self._batch_size]}
            out.extend(post_json(self._client, "/embeddings", payload, _vectors,
                                 self._max_retries, self._backoff_s))
        return _normalize(np.array(out, dtype=np.float32))


def _vectors(body: dict) -> list[list[float]]:
    return [d["embedding"] for d in sorted(body["data"], key=lambda d: d["index"])]


class FastEmbedEmbedder:
    """Local ONNX model via fastembed (`uv sync --extra local`): semantic, CPU-only, no key.

    The model (~65 MB for bge-small) is downloaded on first use, to FASTEMBED_CACHE_PATH if set.
    """

    def __init__(self, model: str):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise ImportError("fastembed is not installed; run `uv sync --extra local`") from e
        self.name = f"fastembed:{model}"
        # bge-small scores even unrelated text around 0.5. 0.6 is the highest cut-off that
        # keeps every answerable eval question (`make eval`).
        self.default_min_score = 0.6
        self._model = TextEmbedding(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


STOPWORDS = frozenset(
    "a an and any are as at be by can do does for from has have how i if in into is it its "
    "many much my of on or our per so than that the their them then there this to was we "
    "were what when where which who will with you your about".split()
)


def keywords(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, with a crude plural strip (days -> day)."""
    out = []
    for word in re.findall(r"\w+", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.append(word)
    return out


class HashEmbedder:
    """Bag-of-words hashing trick. No semantics, but deterministic and offline.

    Good enough to run the whole pipeline locally and in CI without an API key.
    """

    def __init__(self, dim: int = 512):
        self.name = f"hash:{dim}"
        # Keyword overlap gives much lower cosines than semantic embeddings.
        self.default_min_score = 0.1
        self._dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in keywords(text):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vectors[row, h % self._dim] += 1.0
        return _normalize(vectors)


def build_embedder(settings: Settings) -> Embedder:
    backend = settings.embedding_backend
    if backend == "auto":
        backend = "openai" if settings.embedding_api_key else "hash"
    if backend == "hash":
        return HashEmbedder()
    if backend == "openai":
        return OpenAIEmbedder(
            settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model
        )
    if backend == "fastembed":
        return FastEmbedEmbedder(settings.fastembed_model)
    raise ValueError(f"unknown embedding backend: {backend}")
