import json
from pathlib import Path

from rag_assistant.evaluation import metrics, score
from rag_assistant.index import Chunk

ROOT = Path(__file__).parent.parent
SAMPLE_DOCS = ROOT / "sample_docs"
QUESTIONS = ROOT / "eval" / "questions.jsonl"


def test_dataset_matches_the_documents():
    items = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    docs = {p.name: p.read_text().lower() for p in SAMPLE_DOCS.glob("*.md")}

    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert item["type"] in {"single", "followup", "switch", "unanswerable"}, item["id"]
        assert ("previous" in item) == (item["type"] in {"followup", "switch"}), item["id"]
        if item["type"] == "unanswerable":
            assert item["expected"] == [], item["id"]
            continue
        assert set(item["expected"]) <= docs.keys(), item["id"]
        # the key fact must be quotable from an expected source, on one line
        fact = item["fact"].lower()
        assert any(fact in line for s in item["expected"] for line in docs[s].splitlines()), \
            item["id"]


def test_score_uses_rank_of_first_expected_source_and_its_fact():
    item = {"id": "x", "expected": ["a.md"], "fact": "5 days"}
    chunks = [Chunk("b.md", "also 5 days", 0.9), Chunk("a.md", "up to 5 days", 0.8)]

    s = score(item, chunks)

    assert (s["hit"], s["rr"], s["fact"]) == (True, 0.5, True)
    assert score(item, chunks[:1])["fact"] is False  # the fact only counts from an expected doc


def test_unanswerable_is_a_false_positive_if_anything_comes_back():
    item = {"id": "na", "expected": []}
    m = metrics([score(item, []), score(item, [Chunk("a.md", "text", 0.3)])])
    assert m["fpr"] == 0.5
