# RAG Support Assistant

[![CI](https://github.com/mint1508/rag-support-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/mint1508/rag-support-assistant/actions/workflows/ci.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/mint1508/rag-support-assistant)

A small multi-turn assistant that answers support questions from a folder of internal documents
(policies, SLAs, how-tos). FastAPI service, FAISS for retrieval, SQLite/Postgres for conversations,
and any OpenAI-compatible model, hosted or a local GGUF model served by llama.cpp.

> My production work on systems like this is under NDA, so this is a from-scratch reference
> implementation of the same ideas. No client code or data. The sample documents describe a
> fictional company. Built with AI-assisted development; the design decisions are mine.

## Try it in 1 minute

No API key needed. Pick one:

- **Browser only:** click *Open in GitHub Codespaces* above. The app starts and opens in a tab.
- **Docker:** `docker compose up`, then open http://localhost:8000
- **Python:** with [uv](https://docs.astral.sh/uv/) installed, `make run`, then open http://localhost:8000
  (it listens on localhost only; `make run HOST=0.0.0.0` to expose it)

Without a key it runs in **offline demo mode**: retrieval, citations, conversation history and
summarization are all real, but instead of a language model the answer quotes the most relevant
sentences. Put `RAG_LLM_API_KEY` (and optionally `RAG_EMBEDDING_API_KEY`) in `.env` to switch to
a real model. Interactive API docs are at `/docs`.

## What it does

- `ingest` splits `.md`/`.txt` files into overlapping chunks, embeds them and writes a FAISS index.
- Each conversation is stored with its messages and the sources used for every answer.
- Every turn retrieves relevant chunks, fits the summary, recent history and chunks into a token
  budget, and asks the model to answer only from those documents, with citations.
- Long conversations are compressed: older turns get folded into a running summary, so prompts
  stay bounded and the early context isn't lost.

```
            ┌────────────┐   question   ┌──────────────┐  top-k   ┌─────────────┐
 client ──▶ │  FastAPI   │ ───────────▶ │  Retriever   │ ───────▶ │ FAISS index │
            │  /convers… │              └──────────────┘          └─────────────┘
            │            │   summary + recent msgs   ┌────────────┐
            │ ChatService│ ◀────────────────────────▶│  SQLite/PG │
            │            │                           └────────────┘
            │            │   budgeted prompt         ┌──────────────────────────────┐
            │            │ ─────────────────────────▶│ OpenAI-compatible endpoint   │
            └────────────┘                           │ (OpenAI / vLLM / llama.cpp)  │
                                                     └──────────────────────────────┘
```

## Running it

```bash
uv sync
cp .env.example .env          # set your API key, or point it at a local llama.cpp server

uv run python -m rag_assistant.cli ingest sample_docs
uv run uvicorn --factory rag_assistant.api:create_app --reload
```

```bash
CID=$(curl -s -X POST localhost:8000/conversations | jq -r .id)
curl -s localhost:8000/conversations/$CID/messages \
  -H 'content-type: application/json' \
  -d '{"content": "How much annual leave can I carry over?"}' | jq
```

Docker: `docker build -t rag-assistant . && docker run --env-file .env -p 127.0.0.1:8000:8000 rag-assistant`.
CI builds the image with `docker compose` and asks it a question on every push.

Without any API key at all, run a local model through `llama-server` (the llama.cpp block in
`.env.example`); embeddings then fall back to the offline keyword embedder. I mostly tried
Phi-4-mini (Q4_K_M) this way. It works but citations are less reliable than with hosted models.

Conversations go to SQLite by default. For Postgres, install the driver with
`uv sync --extra postgres` and set `RAG_DATABASE_URL=postgresql+psycopg://user:pass@host/db`.

Tests run fully offline: `uv run pytest`. CI runs them against SQLite and against a Postgres
container (`TEST_DATABASE_URL=postgresql+psycopg://... uv run --extra postgres pytest`).

## API

| Method | Path | |
|---|---|---|
| POST | `/conversations` | start a conversation |
| GET | `/conversations/{id}` | messages, sources and current summary |
| POST | `/conversations/{id}/messages` | `{"content": "..."}` → assistant reply with sources |

If the model or embeddings endpoint is unreachable after retries the API returns `502` and the
user's message is not saved, so the client can simply resend it. If the endpoint rejects the call
(bad key, unknown model) or answers with a body that doesn't parse, it's also a `502`, but the
detail says to check the server configuration. The cause is logged either way.

Timestamps are UTC, returned as ISO 8601 with a `Z` suffix.

## Design notes

**One adapter for hosted and local models.** OpenAI, Azure-style gateways, vLLM and llama.cpp all
speak `/chat/completions`, so there's a single client and switching is configuration. The chat
and embeddings clients share one retry policy (`upstream.py`): 429/5xx, timeouts and network
errors are retried with backoff. A 401 or 400 fails immediately, and so does a 200 whose body
isn't what we expect, since retrying won't fix either.

**No DB connection held during model calls.** A turn reads the history, ends that transaction,
calls the model, then writes the question and answer in a new one. Holding a pooled connection
through a multi-second LLM call would cap concurrent requests at the pool size. Nothing is
written if the model call fails.

**Context budget, in priority order.** System prompt and question always go in. Retrieved chunks
come next, capped at half the budget. Then the summary, then recent messages newest-first. Token
counts are estimated as `chars / 4`. That's imprecise but model-agnostic, and the budget leaves
headroom below the real context window.

**Summarization instead of truncation.** Once a conversation has more than
`RAG_SUMMARIZE_AFTER_MESSAGES` unsummarized messages, everything except the last few is folded
into the summary. That happens after the answer is saved, so a failure there is logged and
swallowed: an error response would make the client resend a question that was already answered.
It retries next turn.

**Follow-up questions.** "And for contractors?" retrieves nothing useful on its own, so there's
a second search with the previous user question attached, and the two result sets are merged by
best score. Searching only the combined query was worse: when the user switched topic, the old
question dragged retrieval back to the old topic. An LLM query-rewrite step would be better
still but costs an extra call per turn.

**Score threshold per embedder.** Cosine scores from a semantic embedding model and from the
offline keyword embedder live on different scales, so each embedder carries its own default
`min_score`. `RAG_MIN_SCORE` overrides it.

**Offline demo mode.** `RAG_LLM_BACKEND=auto` (the default) uses the configured model if there
is a key or a custom URL, and otherwise falls back to an extractive backend (`demo.py`) that
quotes the best-matching sentences. Its "summary" is the list of earlier questions, dropping the
oldest once it gets long. It exists so anyone can run the project in one command; it is not meant
as a model replacement.

**Index metadata.** The index records which embedder built it, and the service refuses to start
with a different one instead of silently returning garbage.

## Not done (yet)

- Summarization runs inside the request. Under load it should move to a background worker.
- No auth or per-user conversation ownership; it assumes a gateway in front.
- Two requests on the same conversation at once aren't serialized (the UI sends one at a time).
  A per-conversation lock or a version column on the summary would fix that.
- `create_all` instead of Alembic migrations.
- Re-ingest rebuilds the whole index. Fine for hundreds of docs, not for large corpora (would
  move to pgvector or incremental upserts).
- No streaming responses.
- No retrieval evaluation set. Next step would be a small question → expected-source dataset to
  tune chunk size and `min_score`.
