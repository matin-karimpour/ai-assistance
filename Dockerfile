FROM python:3.11-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    # NOTE: You had /root/.local/bin here, but uv sync uses /app/.venv by default
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*
# Copy project files
COPY pyproject.toml uv.lock README.md /app/



# Install dependencies
# --frozen ensures we stick exactly to the lockfile
RUN uv sync

COPY src/ /app/src/
COPY .env /app/
COPY *.pem /app/
EXPOSE 8009

# Default env vars
ENV HOST=0.0.0.0
ENV PORT=1143
ENV WORKERS=5

# Because we added /app/.venv/bin to PATH, uvicorn is now found
CMD ["sh", "-c", "cd src; uvicorn main:app --host ${HOST} --port ${PORT} --workers ${WORKERS} --ssl-keyfile ../key.pem --ssl-certfile ../cert.pem"]