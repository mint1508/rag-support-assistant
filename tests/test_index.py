import pytest

from rag_assistant.embeddings import HashEmbedder
from rag_assistant.index import Retriever, build_index


def test_search_finds_relevant_document(retriever):
    results = retriever.search("how many weeks of parental leave", k=3)
    assert results
    assert results[0].source == "leave-policy.md"


def test_scores_are_sorted_and_filtered(retriever):
    results = retriever.search("express shipping refund late", k=5, min_score=0.1)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0.1 for s in scores)


def test_k_larger_than_index_does_not_return_padding(tmp_path, embedder):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "one.md").write_text("only one short document")
    build_index(docs, tmp_path / "idx", embedder, chunk_size=200, chunk_overlap=0)

    results = Retriever(tmp_path / "idx", embedder).search("document", k=10)
    assert len(results) == 1


def test_refuses_index_built_with_other_embedder(tmp_path, embedder):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("hello")
    build_index(docs, tmp_path / "idx", embedder, chunk_size=200, chunk_overlap=0)

    with pytest.raises(ValueError, match="re-run ingest"):
        Retriever(tmp_path / "idx", HashEmbedder(dim=128))


def test_empty_source_folder(tmp_path, embedder):
    with pytest.raises(ValueError, match="no .md/.txt"):
        build_index(tmp_path, tmp_path / "idx", embedder, chunk_size=200, chunk_overlap=0)
