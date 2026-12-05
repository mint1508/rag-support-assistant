import logging
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from .chat import ChatService
from .config import Settings
from .db import Conversation, make_session_factory
from .demo import ExtractiveLLM
from .embeddings import build_embedder
from .index import Retriever
from .llm import LLM, OpenAICompatibleLLM
from .upstream import UpstreamError

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_LLM_URL = "https://api.openai.com/v1"


def build_llm(settings: Settings) -> LLM:
    backend = settings.llm_backend
    if backend == "auto":
        configured = settings.llm_api_key or settings.llm_base_url != DEFAULT_LLM_URL
        backend = "openai" if configured else "extractive"
    if backend == "extractive":
        log.warning("no LLM configured, running in offline demo mode")
        return ExtractiveLLM()
    if backend == "openai":
        return OpenAICompatibleLLM(
            settings.llm_base_url, settings.llm_api_key, settings.llm_model,
            timeout_s=settings.llm_timeout_s, max_retries=settings.llm_max_retries,
        )
    raise ValueError(f"unknown llm backend: {backend}")


class AskRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    sources: list[dict] | None
    created_at: datetime


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    summary: str
    messages: list[MessageOut]


def create_app(settings: Settings | None = None, llm: LLM | None = None,
               retriever: Retriever | None = None) -> FastAPI:
    """App factory. Run with: uvicorn --factory rag_assistant.api:create_app"""
    settings = settings or Settings()
    llm = llm or build_llm(settings)
    retriever = retriever or Retriever(settings.index_dir, build_embedder(settings))
    session_factory = make_session_factory(settings.database_url)
    chat = ChatService(llm, retriever, settings)

    app = FastAPI(title="RAG Support Assistant")

    def get_db():
        with session_factory() as db:
            yield db

    def get_conversation(conversation_id: str, db: Session = Depends(get_db)) -> Conversation:
        conversation = db.get(Conversation, conversation_id)
        if conversation is None:
            raise HTTPException(404, "conversation not found")
        return conversation

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/conversations", response_model=ConversationOut, status_code=201)
    def create_conversation(db: Session = Depends(get_db)):
        conversation = Conversation()
        db.add(conversation)
        db.commit()
        return conversation

    @app.get("/conversations/{conversation_id}", response_model=ConversationOut)
    def read_conversation(conversation: Conversation = Depends(get_conversation)):
        return conversation

    @app.post("/conversations/{conversation_id}/messages", response_model=MessageOut)
    def ask(body: AskRequest, conversation: Conversation = Depends(get_conversation),
            db: Session = Depends(get_db)):
        try:
            return chat.reply(db, conversation, body.content)
        except UpstreamError as e:
            log.error("model call failed for conversation %s: %s", conversation.id, e)
            if e.retryable:
                raise HTTPException(502, "the model service is unavailable, try again") from e
            raise HTTPException(502, "the model service rejected the request; check the "
                                     "server's API key and model settings") from e

    return app
