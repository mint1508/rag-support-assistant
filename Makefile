.PHONY: run test lint eval

# Localhost only by default: with a real key in .env, anyone on the network could spend it.
# `make run HOST=0.0.0.0` to expose it (the devcontainer does, for port forwarding).
HOST ?= 127.0.0.1

# One command, no API key needed: falls back to offline demo mode.
run:
	uv sync
	uv run python -m rag_assistant.cli ingest sample_docs
	uv run uvicorn --factory rag_assistant.api:create_app --host $(HOST) --port 8000

test:
	uv run pytest -q

lint:
	uv run ruff check .

# Retrieval metrics over eval/questions.jsonl; tables go to stdout and eval/results.md.
# fastembed downloads a ~65 MB model on first run. Add `openai` with RAG_EMBEDDING_API_KEY set.
EMBEDDERS ?= hash fastembed
eval:
	uv run --extra local python -m rag_assistant.evaluation $(EMBEDDERS) --report eval/results.md
