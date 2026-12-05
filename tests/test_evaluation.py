import json
from pathlib import Path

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
