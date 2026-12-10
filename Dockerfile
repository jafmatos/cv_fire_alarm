FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY src ./src
COPY .env ./

COPY pyproject.toml uv.lock README.md weights.onnx ./
RUN uv sync --frozen --no-dev

CMD ["uv", "run", "--no-sync", "src/sentinel/main.py"]