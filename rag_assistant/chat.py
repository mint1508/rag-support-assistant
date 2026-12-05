import logging

from sqlalchemy.orm import Session

from .config import Settings
from .context import build_messages
from .db import Conversation, Message
from .index import Chunk, Retriever
from .llm import LLM

log = logging.getLogger(__name__)

SUMMARY_PROMPT = (
    "Update the running summary of a support conversation. Keep facts the user stated, "
    "questions already answered and anything still open. Max 150 words, plain prose."
)


def followup_query(previous: str, question: str) -> str:
    return f"{previous}\n{question}"


def retrieve(retriever: Retriever, question: str, previous: str | None, k: int,
             min_score: float | None) -> list[Chunk]:
    """Chunks for one turn. Kept free of the LLM and DB so the eval can run it directly."""
    results = {(c.source, c.text): c for c in retriever.search(question, k, min_score)}

    # Follow-ups like "and for contractors?" retrieve badly on their own, so also search
    # with the previous user question attached. Searching both (instead of only the
    # combined query) keeps topic switches from being dragged back to the old topic.
    if previous:
        for c in retriever.search(followup_query(previous, question), k, min_score):
            key = (c.source, c.text)
            if key not in results or c.score > results[key].score:
                results[key] = c

    return sorted(results.values(), key=lambda c: c.score, reverse=True)[:k]


class ChatService:
    def __init__(self, llm: LLM, retriever: Retriever, settings: Settings):
        self._llm = llm
        self._retriever = retriever
        self._settings = settings

    def reply(self, db: Session, conversation: Conversation, question: str) -> Message:
        recent = [m for m in conversation.messages if m.id > conversation.summarized_upto]
        history = [{"role": m.role, "content": m.content} for m in recent]
        # End the read transaction so the pooled connection isn't held through the model call;
        # loaded objects stay usable (expire_on_commit=False) and the write opens a new one.
        db.commit()

        chunks = self._retrieve(question, recent)
        messages, used_chunks = build_messages(
            question, chunks, conversation.summary, history, self._settings.context_token_budget
        )
        answer = self._llm.complete(messages)

        # Only persist once the model answered, so a failed call leaves no orphan user message.
        assistant = Message(
            role="assistant",
            content=answer,
            sources=[{"source": c.source, "score": round(c.score, 3)} for c in used_chunks],
        )
        conversation.messages.extend([Message(role="user", content=question), assistant])
        db.commit()

        try:
            self._maybe_summarize(db, conversation)
        except Exception:
            # The answer is already saved; failing now would make the client resend it.
            # The summary is an optimization, so log it and try again next turn.
            log.exception("summarization failed for conversation %s", conversation.id)
        return assistant

    def _retrieve(self, question: str, recent: list[Message]) -> list[Chunk]:
        last_user = next((m.content for m in reversed(recent) if m.role == "user"), None)
        return retrieve(self._retriever, question, last_user,
                        self._settings.top_k, self._settings.min_score)

    def _maybe_summarize(self, db: Session, conversation: Conversation) -> None:
        pending = [m for m in conversation.messages if m.id > conversation.summarized_upto]
        if len(pending) <= self._settings.summarize_after_messages:
            return
        to_fold = pending[: len(pending) - self._settings.keep_recent_messages]
        if not to_fold:
            return

        transcript = "\n".join(f"{m.role}: {m.content}" for m in to_fold)
        summary = self._llm.complete(
            [
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": f"Current summary:\n{conversation.summary or '(none)'}"
                                            f"\n\nNew messages:\n{transcript}"},
            ],
            max_tokens=300,
        )
        conversation.summary = summary.strip()
        conversation.summarized_upto = to_fold[-1].id
        db.commit()
