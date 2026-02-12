# Base image with Python - using bookworm (stable) instead of trixie
FROM python:3.12-slim-bookworm

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 \
  UV_HTTP_TIMEOUT=600

# Install minimal system dependencies (no ffmpeg - torchaudio handles audio)
RUN apt-get update && apt-get install -y --no-install-recommends \
  curl \
  libsndfile1 \
  && rm -rf /var/lib/apt/lists/* \
  && curl -LsSf https://astral.sh/uv/install.sh | sh

# Add uv to PATH
ENV PATH="/root/.local/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy project files first
COPY pyproject.toml README.md ./

# Install PyTorch with CUDA 12.4 support using uv
RUN uv pip install --system torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install remaining dependencies using uv
RUN uv pip install --system fastapi uvicorn[standard] numpy python-multipart pydub scipy pydantic-settings performer-pytorch

# Install the package
RUN uv pip install --system . --no-deps

# Copy application code
COPY app/ ./app/
COPY best_model.pth ./best_model.pth

# Create temp directory
RUN mkdir -p /app/temp

# Expose port
EXPOSE 8000

# Health check (using python instead of curl to reduce deps)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
