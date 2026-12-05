# RAG Support Assistant

[![CI](https://github.com/mint1508/rag-support-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/mint1508/rag-support-assistant/actions/workflows/ci.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/mint1508/rag-support-assistant)

A multi-turn assistant that answers support questions from a folder of internal documents, with
citations: FastAPI, FAISS, SQLite/Postgres, and any OpenAI-compatible model, hosted or local.

> My production work on systems like this is under NDA, so this is a from-scratch reference
> implementation of the same ideas. No client code or data. The sample documents describe a
> fictional company. Built with AI-assisted development; the design decisions are mine.

![A question and a follow-up answered with cited passages, in offline demo mode](docs/demo.gif)

**Live demo:** https://rag-support-assistant.vercel.app (offline mode on Vercel via [`index.py`](index.py);
conversations live in the function's `/tmp` and reset when it scales down).

**Run it, no API key:** `make run` (needs [uv](https://docs.astral.sh/uv/)) and open http://localhost:8000,
or `docker compose up`, or the Codespaces button. Without a key it runs in offline demo mode.

```
client ─▶ FastAPI ─▶ ChatService ─┬─▶ Retriever ─▶ FAISS   question, and previous + question
                                  ├─▶ context budget       chunks > summary > recent turns
                                  ├─▶ LLM                  OpenAI / vLLM / llama.cpp / offline demo
                                  └─▶ SQLite / Postgres    messages, sources, running summary
```

- **Retrieval is measured, not guessed.** A 60-question eval (`make eval`) moved chunk_size from
  500 to 300: with a local semantic embedder, hit@4 went from 0.92 to 1.00 on ~60% of the prompt
  tokens. CI fails if hit rate or MRR drop below a checked-in baseline.
- **Follow-ups search twice.** Searched alone, follow-ups like "And abroad?" find the right doc 6
  times out of 13; with the previous question attached, 13 of 13. Merging that with the plain search
  ranks the new topic higher after a topic switch than the combined query alone (MRR 0.85 vs 0.65).
- **The model call is the slow, flaky part.** No DB connection is held during it, 429/5xx/timeouts
  are retried, and a failed call returns 502 with nothing saved, so the client can resend.

## Evaluation

`make eval` indexes the docs and runs the real retriever and follow-up logic over
[`eval/questions.jsonl`](eval/questions.jsonl): 60 questions against the 17 sample docs. 29 are
single-turn (3 need two docs), 13 are follow-ups like "And abroad?", 8 switch topic, and 10 can't
be answered from the docs, most of them near-misses like "bereavement leave". The docs include
deliberate look-alikes: domestic vs international shipping, lost laptop vs lost parcel, expense
claims vs damage claims, employee vs contractor rules. Full output: [`eval/results.md`](eval/results.md).

Defaults (chunk_size 300, overlap 80, k = 4, each embedder's own min_score), 50 answerable questions:

| embedder | hit@4 | MRR | fact@4 | unanswerable FPR |
|---|---|---|---|---|
| `hash` (offline keyword hashing; demo mode and CI) | 0.84 | 0.70 | 0.76 | 1.00 |
| `fastembed` BAAI/bge-small-en-v1.5 (local, CPU) | 1.00 | 0.92 | 0.96 | 0.50 |

hit@4: an expected doc is among the 4 chunks that go into the prompt. MRR: mean 1/rank of the
first such chunk. fact@4: one of those chunks contains the key fact ("5 unused days"), so the right
section was found, not just the right file. FPR: share of unanswerable questions that still get a
chunk at or above min_score.

**Chunk size.** At each embedder's min_score:

| chunk_size | bge-small hit@4 / fact@4 | hash hit@4 / fact@4 | tokens of retrieved chunks (bge-small) |
|---|---|---|---|
| 200 | 1.00 / 0.94 | 0.80 / 0.68 | 150 |
| **300** | **1.00 / 0.96** | **0.84 / 0.76** | **198** |
| 500 (old default) | 0.92 / 0.90 | 0.84 / 0.74 | 333 |
| 800 | 0.92 / 0.90 | 0.84 / 0.82 | 547 |

The two embedders pull in opposite directions: keyword hashing does better with big chunks (more
words to match), the semantic embedder with small ones, which fits the idea that one vector for a
whole doc (800 chars is a whole doc here) blurs its topics. The default follows the semantic
embedder, since that's what would run in production. Overlap barely matters on these docs:
`RAG_CHUNK_OVERLAP=0 make eval` gives identical numbers from chunk_size 300 up (at 200, MRR moves
by 0.01), because the splitter cuts at paragraph breaks first and sections are longer than the
overlap, so nothing gets repeated.

**min_score.** Each embedder's default is the highest cut-off that loses no answerable question:
0.1 for hash, 0.6 for bge-small (at 0.55, every unanswerable question still gets a chunk). Raising
bge-small to 0.65 would cut FPR from 0.50 to 0.40 but drop hit@4 to 0.90. The five unanswerables
that get through sit right next to a real topic (bereavement leave, guest Wi-Fi password, the CEO,
sea freight, parcel insurance); the other five (dog, dress code, company car, referral bonus, depot
parking) are filtered. A similarity threshold can't catch those near-misses, so the prompt's "say
you don't know" has to, and checking that needs an answer-level eval (not done yet).

**Follow-up strategy** (bge-small; hash agrees on follow-ups and on merged vs combined):

| strategy | follow-ups hit@4 / MRR | topic switches hit@4 / MRR |
|---|---|---|
| current question only | 0.46 / 0.37 | 1.00 / 1.00 |
| previous + current as one query | 1.00 / 0.92 | 1.00 / 0.65 |
| both searches, merged by score (used) | 1.00 / 0.92 | 1.00 / 0.85 |

Merging costs nothing on follow-ups. On topic switches both get the right doc into the top 4,
but the combined query often ranks the old topic's doc above it. Merging still trails the current
question alone on switches (MRR 0.85 vs 1.00); an LLM query rewrite could close that, for one more
model call per turn.

**Limits.** 50 answerable questions written alongside the docs, so one question moves hit rate
by 0.02, and bge-small at 1.00 means the set is too easy for it at k = 4: MRR and the unanswerables
are where differences still show. Chunk size and thresholds were picked on the same questions they
are reported on (no held-out split). OpenAI embeddings are supported
(`make eval EMBEDDERS="hash fastembed openai"` with `RAG_EMBEDDING_API_KEY`) but weren't run here,
so their default min_score of 0.25 is unmeasured. CI runs the hash embedder only (no downloads)
and fails if hit@4 or MRR fall more than 0.03 below [`eval/baseline.json`](eval/baseline.json).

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

- **Offline demo mode** (no key): retrieval, citations, history and summaries are real, but the
  answer quotes the best-matching sentences instead of calling a model. Set `RAG_LLM_API_KEY`
  (and optionally `RAG_EMBEDDING_API_KEY`) in `.env` for a real model. API docs are at `/docs`.
- **Local semantic embeddings without a key:** `uv sync --extra local` and
  `RAG_EMBEDDING_BACKEND=fastembed` (downloads a ~65 MB ONNX model on first use), then re-ingest.
- **Local model:** run `llama-server` (the llama.cpp block in `.env.example`); embeddings then use
  hash unless you pick fastembed. I mostly tried Phi-4-mini (Q4_K_M) this way. It works but
  citations are less reliable than with hosted models.
- **Postgres:** `uv sync --extra postgres` and
  `RAG_DATABASE_URL=postgresql+psycopg://user:pass@host/db`. SQLite is the default.
- **Docker:** `docker build -t rag-assistant . && docker run --env-file .env -p 127.0.0.1:8000:8000 rag-assistant`.
  CI builds the image with `docker compose` and asks it a question on every push.
- **Tests** run fully offline: `uv run pytest`. CI runs them against SQLite and a Postgres
  container (`TEST_DATABASE_URL=postgresql+psycopg://... uv run --extra postgres pytest`).
- `make run` listens on localhost only; `make run HOST=0.0.0.0` exposes it.

## API

| Method | Path | |
|---|---|---|
| POST | `/conversations` | start a conversation |
| GET | `/conversations/{id}` | messages, sources and current summary |
| POST | `/conversations/{id}/messages` | `{"content": "..."}` → assistant reply with sources |

If the model or embeddings endpoint is still unreachable after retries, the API returns `502` and
the user's message is not saved. If the endpoint rejects the call (bad key, unknown model) or
returns a body that doesn't parse, it's also a `502`, with a detail that points at the server
configuration. The cause is logged either way. Timestamps are UTC, ISO 8601 with a `Z` suffix.

## Design notes

**One adapter for hosted and local models.** OpenAI, Azure-style gateways, vLLM and llama.cpp all
speak `/chat/completions`, so switching is configuration. Chat and embeddings share one retry
policy (`upstream.py`): 429/5xx, timeouts and network errors are retried with backoff; a 401/400,
or a 200 whose body isn't what we expect, fails immediately.

**No DB connection held during model calls.** A turn reads the history, ends that transaction,
calls the model, then writes the question and answer in a new one. Holding a pooled connection
through a multi-second LLM call would cap concurrent requests at the pool size.

**Context budget, in priority order.** System prompt and question, then retrieved chunks (capped
at half the budget), then the summary, then recent messages newest-first. Tokens are estimated as
`chars / 4`: imprecise but model-agnostic, and the budget leaves headroom.

**Summarization instead of truncation.** Past `RAG_SUMMARIZE_AFTER_MESSAGES` unsummarized messages,
all but the last few are folded into a running summary. That runs after the answer is saved, so a
failure is logged and retried next turn rather than returned as an error the client would resend.

**Follow-up questions** are searched alone and with the previous user question attached, merged by
best score (`chat.retrieve`). Numbers are in [Evaluation](#evaluation).

**Score threshold per embedder.** Cosine scores from semantic and keyword embedders live on
different scales: hash starts losing answers above 0.1, while bge-small lets every unanswerable
question through below 0.6. So each embedder carries its own default `min_score`, chosen from the
sweep in [Evaluation](#evaluation). `RAG_MIN_SCORE` overrides it.

**Offline demo mode.** `RAG_LLM_BACKEND=auto` uses the configured model if there's a key or a custom
URL, and otherwise an extractive backend (`demo.py`) that quotes the best-matching sentences. Its
"summary" is the list of earlier questions. It exists so anyone can run the project in one command.

**Index metadata.** The index records which embedder built it, and the service refuses to start
with a different one instead of silently returning garbage.

## Not done (yet)

- No answer-level eval: faithfulness and "says I don't know" checks with an LLM judge, and a
  question set from real query logs rather than one written alongside the docs.
- Summarization runs inside the request; under load it belongs in a background worker.
- No auth or per-user conversation ownership; it assumes a gateway in front.
- Two requests on the same conversation at once aren't serialized (the UI sends one at a time).
  A per-conversation lock or a version column on the summary would fix that.
- `create_all` instead of Alembic migrations.
- Re-ingest rebuilds the whole index: fine for hundreds of docs, not for large corpora (pgvector or
  incremental upserts).
- No streaming responses.
