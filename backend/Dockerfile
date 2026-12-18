FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface

WORKDIR /app

# libgomp1 provides the OpenMP runtime used by some
# numerical and machine-learning packages.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies separately so Docker can reuse this
# layer when only application source code changes.
COPY requirements-prod.txt .

# Install CPU-only PyTorch first, then the remaining
# production dependencies.
RUN python -m pip install --upgrade pip \
    && python -m pip install \
        torch==2.12.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements-prod.txt

# Download and cache the public cross-encoder model while
# building the image rather than during application startup.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"

# Copy only files required by the running API.
COPY app ./app
RUN mkdir -p /app/data

# Run the backend as an unprivileged container user.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app /opt/huggingface

USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
