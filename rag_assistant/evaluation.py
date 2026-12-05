"""Retrieval evaluation: does the right document reach the prompt, and does nothing reach it
when the documents can't answer?

    uv run python -m rag_assistant.evaluation hash fastembed --report eval/results.md

For each embedder it indexes the docs into a temp dir and runs the real `Retriever` and the
chat follow-up strategy (`chat.retrieve`) over eval/questions.jsonl. At the configured
chunk_size, top_k and min_score it reports:
  hit@k     an expected source is among the k chunks that go into the prompt
  recall@k  share of the expected sources retrieved (differs from hit@k only for 2-doc questions)
  MRR       mean of 1 / rank of the first chunk from an expected source (0 if none)
  fact@k    a retrieved chunk from an expected source contains the key fact
  FPR       unanswerable questions that still get a chunk at or above min_score
  tokens    estimated prompt tokens spent on retrieved chunks, the cost side of bigger chunks
plus a comparison of follow-up strategies and a chunk_size x min_score sweep.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from .chat import followup_query, retrieve
from .config import Settings
from .context import estimate_tokens
from .embeddings import Embedder, build_embedder
from .index import Chunk, Retriever, build_index, load_documents

CHUNK_SIZES = (250, 500, 800, 1200)
MIN_SCORE_STEP = 0.05
SUBSETS = {"single": "single-turn", "followup": "follow-up", "switch": "topic switch"}
STRATEGIES = {
    "current": "current question only",
    "combined": "previous + current, one query",
    "merged": "both searches, merged (used)",
}


class CachedEmbedder:
    """The sweep embeds the same questions dozens of times; embed each text once."""

    def __init__(self, inner: Embedder):
        self.name, self.default_min_score = inner.name, inner.default_min_score
        self._inner = inner
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            self._cache.update(zip(missing, self._inner.embed(missing), strict=True))
        return np.stack([self._cache[t] for t in texts])


def search(retriever: Retriever, item: dict, strategy: str, k: int,
           min_score: float) -> list[Chunk]:
    previous = item.get("previous") if strategy != "current" else None
    if strategy == "combined" and previous:
        return retriever.search(followup_query(previous, item["question"]), k, min_score)
    return retrieve(retriever, item["question"], previous, k, min_score)


def score(item: dict, chunks: list[Chunk]) -> dict:
    out = {"id": item["id"], "retrieved": [[c.source, round(c.score, 3)] for c in chunks]}
    expected = item["expected"]
    if not expected:
        return out
    ranks = [rank for rank, c in enumerate(chunks, 1) if c.source in expected]
    fact = item["fact"].lower()
    return out | {
        "hit": bool(ranks),
        "recall": len({c.source for c in chunks} & set(expected)) / len(expected),
        "rr": 1 / ranks[0] if ranks else 0.0,
        "fact": any(c.source in expected and fact in c.text.lower() for c in chunks),
        "tokens": sum(estimate_tokens(c.text) for c in chunks),
    }


def metrics(scored: list[dict]) -> dict:
    answerable = [s for s in scored if "hit" in s]
    unanswerable = [s for s in scored if "hit" not in s]
    out: dict = {"n": len(answerable)}
    for name, key in (("hit", "hit"), ("recall", "recall"), ("mrr", "rr"), ("fact", "fact"),
                      ("tokens", "tokens")):
        out[name] = sum(s[key] for s in answerable) / len(answerable) if answerable else 0.0
    if unanswerable:
        out["fpr"] = sum(bool(s["retrieved"]) for s in unanswerable) / len(unanswerable)
    return out


def run(retriever: Retriever, items: list[dict], strategy: str, k: int,
        min_score: float) -> list[dict]:
    return [score(item, search(retriever, item, strategy, k, min_score)) for item in items]


def evaluate(embedder: Embedder, items: list[dict], docs: Path, settings: Settings) -> dict:
    embedder = CachedEmbedder(embedder)
    k = settings.top_k
    min_score = settings.min_score
    if min_score is None:
        min_score = embedder.default_min_score
    thresholds = sorted({round(max(0.0, min_score + MIN_SCORE_STEP * i), 2) for i in range(-3, 4)})

    retrievers, n_chunks = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for size in sorted({*CHUNK_SIZES, settings.chunk_size}):
            index_dir = Path(tmp) / str(size)
            n_chunks[size] = build_index(docs, index_dir, embedder, size, settings.chunk_overlap)
            retrievers[size] = Retriever(index_dir, embedder)

    default = retrievers[settings.chunk_size]
    scored = run(default, items, "merged", k, min_score)
    by_type = {t: [s for s, item in zip(scored, items, strict=True) if item["type"] == t]
               for t in SUBSETS}
    multi_turn = {t: [item for item in items if item["type"] == t] for t in ("followup", "switch")}
    return {
        "embedder": embedder.name,
        "config": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
                   "chunks": n_chunks[settings.chunk_size], "k": k, "min_score": min_score},
        "overall": metrics(scored),
        "subsets": {t: metrics(rows) for t, rows in by_type.items()},
        "strategies": {
            name: {t: metrics(run(default, subset, name, k, min_score))
                   for t, subset in multi_turn.items()}
            for name in STRATEGIES
        },
        "sweep": [
            {"chunk_size": size, "chunks": n_chunks[size], "min_score": threshold,
             **metrics(run(retriever, items, "merged", k, threshold))}
            for size, retriever in retrievers.items()
            for threshold in thresholds
        ],
        "items": scored,
    }


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def _f(value: float) -> str:
    return f"{value:.2f}"


def render(result: dict) -> str:
    c, k, overall = result["config"], result["config"]["k"], result["overall"]
    lines = [
        f"## {result['embedder']}", "",
        f"chunk_size={c['chunk_size']}, chunk_overlap={c['chunk_overlap']} ({c['chunks']} chunks), "
        f"k={k}, min_score={c['min_score']}", "",
    ]
    rows = [[label, m["n"], _f(m["hit"]), _f(m["recall"]), _f(m["mrr"]), _f(m["fact"])]
            for label, m in [(SUBSETS[t], result["subsets"][t]) for t in SUBSETS]
            + [("all answerable", overall)]]
    lines += _table(["questions", "n", f"hit@{k}", f"recall@{k}", "MRR", f"fact@{k}"], rows)
    misses = [s["id"] for s in result["items"] if "hit" in s and not s["hit"]]
    unanswerable = sum("hit" not in s for s in result["items"])
    lines += [
        "",
        f"Unanswerable ({unanswerable}): false-positive rate {_f(overall['fpr'])} "
        "(share that still get a chunk at or above min_score).",
        "",
        f"Missed at k={k}: {', '.join(misses) or 'none'}",
        "", "### Follow-up strategy (multi-turn questions)", "",
    ]
    rows = [[label, _f(s["followup"]["hit"]), _f(s["followup"]["mrr"]),
             _f(s["switch"]["hit"]), _f(s["switch"]["mrr"])]
            for label, s in [(STRATEGIES[name], result["strategies"][name]) for name in STRATEGIES]]
    lines += _table(["strategy", f"follow-up hit@{k}", "follow-up MRR",
                     f"topic switch hit@{k}", "topic switch MRR"], rows)
    lines += ["", "### chunk_size × min_score (all questions, strategy used in chat)", ""]
    rows = [[f"{r['chunk_size']}{'*' if r['chunk_size'] == c['chunk_size'] else ''}",
             r["chunks"], f"{r['min_score']}{'*' if r['min_score'] == c['min_score'] else ''}",
             _f(r["hit"]), _f(r["mrr"]), _f(r["fact"]), _f(r["fpr"]), round(r["tokens"])]
            for r in result["sweep"]]
    lines += _table(["chunk_size", "chunks", "min_score", f"hit@{k}", "MRR", f"fact@{k}",
                     "unanswerable FPR", "chunk tokens"], rows)
    lines += ["", "\\* current setting"]
    return "\n".join(lines)


def check(results: list[dict], baseline: dict) -> list[str]:
    result = next((r for r in results if r["embedder"] == baseline["embedder"]), None)
    if result is None:
        return [f"no result for {baseline['embedder']}"]
    tolerance = baseline["tolerance"]
    return [f"{key}: {result['overall'][key]:.3f} < baseline {baseline[key]:.3f} - {tolerance}"
            for key in ("hit", "mrr") if result["overall"][key] < baseline[key] - tolerance]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_assistant.evaluation",
                                     description="Retrieval metrics over a question set.")
    parser.add_argument("embedders", nargs="*", default=["hash"],
                        help="embedding backends to compare (hash, fastembed, openai)")
    parser.add_argument("--docs", type=Path, default=Path("sample_docs"))
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--report", type=Path,
                        help="write the tables to this .md file and the raw numbers to a .json")
    parser.add_argument("--check", type=Path,
                        help="baseline JSON; exit non-zero if hit rate or MRR drop below it")
    args = parser.parse_args()

    settings = Settings()
    items = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    results = [
        evaluate(build_embedder(settings.model_copy(update={"embedding_backend": name})),
                 items, args.docs, settings)
        for name in args.embedders
    ]

    counts = {t: sum(item["type"] == t for item in items)
              for t in (*SUBSETS, "unanswerable")}
    header = (
        f"# Retrieval eval\n\n{len(load_documents(args.docs))} docs, {len(items)} questions ("
        + ", ".join(f"{n} {SUBSETS.get(t, t)}" for t, n in counts.items())
        + "). Generated by `make eval`."
    )
    report = "\n\n".join([header, *(render(r) for r in results)])
    print(report)
    if args.report:
        args.report.write_text(report + "\n")
        args.report.with_suffix(".json").write_text(json.dumps(results, indent=1) + "\n")

    if args.check:
        failures = check(results, json.loads(args.check.read_text()))
        if failures:
            sys.exit("retrieval eval below baseline:\n  " + "\n  ".join(failures))
        print(f"\nbaseline check passed ({args.check})")


if __name__ == "__main__":
    main()
