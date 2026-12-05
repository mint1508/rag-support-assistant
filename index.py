"""Entry point for the hosted demo on Vercel.

Serverless functions only get a writable /tmp, so the index and the SQLite database live there
and the index is rebuilt from sample_docs on each cold start (17 small docs, well under a second
with the hash embedder). Offline mode is forced so the public demo never calls a paid API.
"""
import os

os.environ.setdefault("RAG_LLM_BACKEND", "extractive")
os.environ.setdefault("RAG_EMBEDDING_BACKEND", "hash")
os.environ.setdefault("RAG_INDEX_DIR", "/tmp/rag-index")
os.environ.setdefault("RAG_DATABASE_URL", "sqlite:////tmp/rag.db")

from pathlib import Path  # noqa: E402

from rag_assistant.api import create_app  # noqa: E402
from rag_assistant.config import Settings  # noqa: E402
from rag_assistant.embeddings import build_embedder  # noqa: E402
from rag_assistant.index import build_index  # noqa: E402

settings = Settings()
build_index(Path(__file__).parent / "sample_docs", settings.index_dir, build_embedder(settings),
            settings.chunk_size, settings.chunk_overlap)
app = create_app(settings)
