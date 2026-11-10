FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WATER_SEGMENT_PATH=/app/spatialawareness4sailing

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libxkbcommon0 \
        libxcb1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r mcp_auto_sail_test/requirements.txt && \
    python -m pip install --no-cache-dir -r spatialawareness4sailing/requirements.txt && \
    python -m pip install --no-cache-dir -e ./rf-detr && \
    (cd LLM-Maritime-Autonomy && python -m pip install --no-cache-dir -r requirements.txt) && \
    python -m pip check

CMD ["python", "mcp_auto_sail_test/src/mcp_server.py"]