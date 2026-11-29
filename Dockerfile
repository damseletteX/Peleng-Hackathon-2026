FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY configs ./configs

RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Python будет выводить логи сразу
ENV PYTHONBUFFERED=1

ENTRYPOINT ["python", "-m", "mv3d"]

CMD ["check && python -m mv3d csv"]
