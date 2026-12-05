"""Offline demo backend, so the app runs end to end without any API key.

It isn't a language model: it reads the documents section of the prompt we built and
quotes the sentences that share the most words with the question. Answers are obviously
worse than a real model, but retrieval, citations, persistence and summarization are
all exercised for real.
"""

import re

from .context import DOCS_HEADER
from .embeddings import keywords

NOTICE = "Offline demo mode (no LLM configured). Most relevant passages:"
SUMMARY_PREFIX = "Earlier the user asked: "
SUMMARY_MAX_CHARS = 600

_SOURCE_LINE = re.compile(r"(?m)^\[([^\]\n]+)\]\n")


def _words(text: str) -> set[str]:
    return {w for w in keywords(text) if len(w) > 2}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    cleaned = (p.strip().lstrip("#-* ").strip() for p in parts)
    return [p for p in cleaned if len(p) > 20]


class ExtractiveLLM:
    def __init__(self, max_sentences: int = 3):
        self._max_sentences = max_sentences

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> str:
        system, question = messages[0]["content"], messages[-1]["content"]
        if DOCS_HEADER not in system:
            return self._summarize(question)

        docs = system.split(DOCS_HEADER, 1)[1]
        parts = _SOURCE_LINE.split(docs)  # ["", source1, text1, source2, text2, ...]
        query = _words(question)
        scored = []
        for source, text in zip(parts[1::2], parts[2::2], strict=True):
            for sentence in _sentences(text):
                overlap = len(query & _words(sentence))
                if overlap:
                    scored.append((overlap, sentence, source))

        if not scored:
            return "I couldn't find this in the documents. Try asking HR or your team lead."
        scored.sort(key=lambda item: item[0], reverse=True)
        lines = [f"- {sentence} [{source}]"
                 for _, sentence, source in scored[: self._max_sentences]]
        return NOTICE + "\n" + "\n".join(lines)

    @staticmethod
    def _summarize(prompt: str) -> str:
        # prompt is "Current summary:\n...\n\nNew messages:\nuser: ...\nassistant: ..."
        current, _, new = prompt.partition("\n\nNew messages:\n")
        asked = [q for q in current.partition(SUMMARY_PREFIX)[2].split("; ") if q]
        asked += [line.removeprefix("user: ") for line in new.splitlines()
                  if line.startswith("user: ")]
        # Keep the newest questions: drop from the oldest end once it gets too long.
        while len(asked) > 1 and len("; ".join(asked)) > SUMMARY_MAX_CHARS:
            asked.pop(0)
        return SUMMARY_PREFIX + "; ".join(asked)[:SUMMARY_MAX_CHARS]
