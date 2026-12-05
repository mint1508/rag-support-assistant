FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
WORKDIR /app

# hatchling reads README.md (the project's `readme`) when uv builds the project.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY rag_assistant ./rag_assistant
COPY sample_docs ./sample_docs
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
# Index is built at container start so it picks up the embedding settings from the environment.
CMD ["sh", "-c", "python -m rag_assistant.cli ingest ${DOCS_DIR:-sample_docs} && uvicorn --factory rag_assistant.api:create_app --host 0.0.0.0 --port 8000"]
