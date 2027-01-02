# Dedicated GPU container for `joe serve-molmo` and `joe quantize-molmo`.
# Build from the repository root:
#   docker build -f docker/molmo/Dockerfile -t joe-molmo .

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=automatic \
    HF_HOME=/cache/huggingface \
    JOE_MOLMO_MODEL_PATH=allenai/MolmoPoint-GUI-8B \
    JOE_MOLMO_PROFILE=turbo

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install locked Python + CUDA dependencies first for layer caching
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv python install 3.12 \
    && uv sync --frozen --no-dev --no-install-project --extra molmo-local

# Install the joe package and bundled skills
COPY src ./src
COPY skills ./skills
RUN uv sync --frozen --no-dev --extra molmo-local

RUN mkdir -p /cache/huggingface /models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["/app/.venv/bin/joe"]
CMD ["serve-molmo", "--host", "0.0.0.0", "--port", "8000"]
