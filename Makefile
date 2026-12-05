.PHONY: run test lint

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
