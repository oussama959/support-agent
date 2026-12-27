# Velora Home support agent - light image: no PyTorch, embeddings and LLM through APIs.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_HTTP_TIMEOUT=300
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# 1) Dependencies first (cached as long as pyproject/uv.lock don't change)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2) Code, chat page, shop documents and their pre-computed vectors (never .env, never data/)
COPY src ./src
COPY static ./static
COPY docs ./docs
COPY kb_vectors.json ./

# Not root. The app only writes in data/ (Chroma, waiting list of handovers).
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app

ENV PATH="/app/.venv/bin:$PATH"
CMD ["sh", "-c", "uvicorn api:app --app-dir src --host 0.0.0.0 --port ${PORT:-8000}"]