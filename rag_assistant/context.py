"""Deciding what goes into the prompt when it doesn't all fit.

Priority when the budget is tight:
  1. system prompt + current question (always)
  2. retrieved chunks, best score first, capped at half the budget
  3. running summary of older turns
  4. recent messages, newest first
"""

from .index import Chunk

SYSTEM_PROMPT = (
    "You are a support assistant for internal logistics and HR questions.\n"
    "Answer using only the documents provided below. If they don't contain the answer, "
    "say you don't know and suggest who the user could ask instead.\n"
    "Cite the source file in square brackets after the sentence that uses it, e.g. [leave.md]."
)


DOCS_HEADER = "Documents:\n"


def estimate_tokens(text: str) -> int:
    # ~4 characters per token for English text. Not exact, but cheap and model-agnostic,
    # and the budget is set with headroom below the real context window anyway.
    return len(text) // 4 + 1


def build_messages(
    question: str,
    chunks: list[Chunk],
    summary: str,
    history: list[dict],
    budget: int,
) -> tuple[list[dict], list[Chunk]]:
    """Return the chat messages to send and the chunks that actually made it in."""
    used = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(question)

    kept_chunks: list[Chunk] = []
    context_used = 0
    for chunk in chunks:
        cost = estimate_tokens(chunk.text) + 8  # + source header
        if context_used + cost > budget // 2:
            break
        kept_chunks.append(chunk)
        context_used += cost
    used += context_used

    if summary and used + estimate_tokens(summary) <= budget:
        used += estimate_tokens(summary)
    else:
        summary = ""

    kept_history: list[dict] = []
    for msg in reversed(history):
        cost = estimate_tokens(msg["content"]) + 4
        if used + cost > budget:
            break
        kept_history.append(msg)
        used += cost
    kept_history.reverse()

    system = SYSTEM_PROMPT
    if summary:
        system += f"\n\nSummary of the earlier conversation:\n{summary}"
    if kept_chunks:
        docs = "\n\n".join(f"[{c.source}]\n{c.text}" for c in kept_chunks)
    else:
        docs = "(no relevant documents found)"
    system += f"\n\n{DOCS_HEADER}{docs}"

    messages = [{"role": "system", "content": system}, *kept_history,
                {"role": "user", "content": question}]
    return messages, kept_chunks
