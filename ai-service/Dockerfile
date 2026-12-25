# ai-service/Dockerfile
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/huggingface \
    PATH="/app/.venv/bin:$PATH"

# uv binary from its official image, pinned to the version used locally
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv

WORKDIR /app

# 1. Dependencies only: this layer is rebuilt only when pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# 2. Bake the reranker into the image: no download at startup, no internet needed at runtime
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# 3. Application code last: it changes often and must not invalidate the layers above
COPY . .

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 app && chown -R app /opt/huggingface
USER app
ENV HF_HUB_OFFLINE=1

EXPOSE 8000

# /health never calls the LLM: cheap enough to run every 30 s
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Migrations first (idempotent), then the server. exec: uvicorn receives the stop signal directly
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]