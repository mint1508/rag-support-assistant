.PHONY: run test lint

# One command, no API key needed: falls back to offline demo mode.
run:
	uv sync
	uv run python -m rag_assistant.cli ingest sample_docs
	uv run uvicorn --factory rag_assistant.api:create_app --host 0.0.0.0 --port 8000

test:
	uv run pytest -q

lint:
	uv run ruff check .
