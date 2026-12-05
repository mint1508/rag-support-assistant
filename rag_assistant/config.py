from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    database_url: str = "sqlite:///./data/app.db"
    index_dir: Path = Path("./data/index")

    # "auto": use the OpenAI-compatible endpoint if a key or a non-default URL is configured,
    # otherwise fall back to the offline "extractive" demo backend.
    llm_backend: str = "auto"
    # Any OpenAI-compatible endpoint. For local GGUF models point this at
    # llama.cpp's server (llama-server -m model.gguf) e.g. http://localhost:8080/v1
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3

    # "openai" (any OpenAI-compatible /embeddings endpoint), "fastembed" (local ONNX model,
    # needs `uv sync --extra local`), "hash" (offline keyword hashing, for dev/tests),
    # or "auto": openai if an embedding key is set, otherwise hash.
    embedding_backend: str = "auto"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"

    # From `make eval`: 300 retrieved better than 500 with the semantic embedder and about the
    # same with hash, in ~60% of the prompt tokens. Overlap made no difference at this size.
    chunk_size: int = 300
    chunk_overlap: int = 80
    top_k: int = 4
    # Cosine scores aren't comparable across embedders, so by default each embedder
    # brings its own cut-off. Set this to override.
    min_score: float | None = None

    # Rough token budget for everything we send besides the answer itself.
    context_token_budget: int = 3000
    # When a conversation has more unsummarized messages than this,
    # older ones get folded into a running summary.
    summarize_after_messages: int = 12
    keep_recent_messages: int = 6
