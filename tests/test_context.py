from rag_assistant.context import build_messages
from rag_assistant.index import Chunk


def _history(n: int, size: int = 200) -> list[dict]:
    roles = ["user", "assistant"]
    return [{"role": roles[i % 2], "content": f"msg{i} " + "x" * size} for i in range(n)]


def test_everything_fits():
    chunks = [Chunk("a.md", "alpha", 0.9)]
    messages, used = build_messages("q?", chunks, "earlier stuff", _history(2, 10), budget=3000)

    assert used == chunks
    assert messages[0]["role"] == "system"
    assert "[a.md]" in messages[0]["content"]
    assert "earlier stuff" in messages[0]["content"]
    assert len(messages) == 4
    assert messages[-1] == {"role": "user", "content": "q?"}


def test_drops_oldest_history_first():
    history = _history(20)
    messages, _ = build_messages("q?", [], "", history, budget=600)

    kept = messages[1:-1]
    assert 0 < len(kept) < 20
    assert kept[-1]["content"] == history[-1]["content"]
    assert kept[0]["content"].startswith(f"msg{20 - len(kept)} ")


def test_chunks_capped_at_half_budget_keeping_best_first():
    chunks = [Chunk(f"{i}.md", "y" * 800, 1.0 - i / 10) for i in range(5)]
    _, used = build_messages("q?", chunks, "", [], budget=1000)

    assert [c.source for c in used] == ["0.md", "1.md"]


def test_no_chunks_says_so():
    messages, _ = build_messages("q?", [], "", [], budget=1000)
    assert "no relevant documents found" in messages[0]["content"]
