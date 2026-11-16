# Autonomy At Sea: AI captain web dashboard with the full perception stack
# Ollama (Qwen) runs on the host; the container reaches it at OLLAMA_URL

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    OLLAMA_URL=http://host.docker.internal:11434

# System libraries OpenCV needs on a slim image (list adapted from PR #5)

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

#install exact package versions first (separate layer, so code edits don't reinstall torch)
COPY mcp_auto_sail_test/requirements-lock.txt /tmp/requirements-lock.txt
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r /tmp/requirements-lock.txt

# RF-DETR downloads its pretrained weights on first use; fetch them now so the 
# container also works without internet (e.g. on the boat)
RUN python -c "from rfdetr import RFDETRNano; RFDETRNano()"

# Copy only runtime code and model assets from the sibling projects.
COPY mcp_auto_sail_test/src/ /app/mcp_auto_sail_test/src/
COPY mcp_auto_sail_test/templates/ /app/mcp_auto_sail_test/templates/
COPY mcp_auto_sail_test/models/best.pt /app/mcp_auto_sail_test/models/best.pt
COPY LLM-Maritime-Autonomy/perception/ /app/LLM-Maritime-Autonomy/perception/
COPY LLM-Maritime-Autonomy/models/maritime_v1_30epoch.pt /app/LLM-Maritime-Autonomy/models/maritime_v1_30epoch.pt
COPY rf-detr/detection/ /app/rf-detr/detection/
COPY rf-detr/config/ /app/rf-detr/config/
COPY spatialawareness4sailing/ /app/spatialawareness4sailing/

WORKDIR /app/mcp_auto_sail_test
EXPOSE 5000
CMD ["python", "src/web_dashboard.py"]