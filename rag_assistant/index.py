"""Building and querying the FAISS index.

On disk an index is three files:
  index.faiss   - the vectors (inner product over normalized vectors = cosine)
  chunks.jsonl  - one chunk per line, same order as the vectors
  meta.json     - which embedder built it, so we refuse to query with a different one
"""

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .embeddings import Embedder

SUPPORTED_SUFFIXES = {".md", ".txt"}


@dataclass
class Chunk:
    source: str
    text: str
    score: float = 0.0


def load_documents(src: Path) -> list[tuple[str, str]]:
    docs = []
    for path in sorted(src.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append((str(path.relative_to(src)), text))
    return docs


def build_index(src: Path, index_dir: Path, embedder: Embedder,
                chunk_size: int, chunk_overlap: int) -> int:
    docs = load_documents(src)
    if not docs:
        raise ValueError(f"no .md/.txt documents found under {src}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = [
        Chunk(source=source, text=piece)
        for source, text in docs
        for piece in splitter.split_text(text)
    ]

    vectors = embedder.embed([c.text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"source": c.source, "text": c.text}, ensure_ascii=False) + "\n")
    (index_dir / "meta.json").write_text(
        json.dumps({"embedder": embedder.name, "dim": int(vectors.shape[1])})
    )
    return len(chunks)


class Retriever:
    def __init__(self, index_dir: Path, embedder: Embedder):
        meta_path = index_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"no index at {index_dir}; run `python -m rag_assistant.cli ingest <docs>` first"
            )
        meta = json.loads(meta_path.read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(
                f"index was built with {meta['embedder']} but current embedder is "
                f"{embedder.name}; re-run ingest"
            )
        self._embedder = embedder
        self._index = faiss.read_index(str(index_dir / "index.faiss"))
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
            self._chunks = [json.loads(line) for line in f]

    def search(self, query: str, k: int, min_score: float | None = None) -> list[Chunk]:
        if min_score is None:
            min_score = self._embedder.default_min_score
        vector = self._embedder.embed([query])
        scores, ids = self._index.search(vector, k)
        results = []
        for score, idx in zip(scores[0], ids[0], strict=True):
            # FAISS pads with -1 when k > number of vectors
            if idx < 0 or score < min_score:
                continue
            c = self._chunks[idx]
            results.append(Chunk(source=c["source"], text=c["text"], score=float(score)))
        return results
