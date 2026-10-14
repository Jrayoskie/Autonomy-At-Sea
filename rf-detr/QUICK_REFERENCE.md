# RF-DETR Quick Reference Guide

## Quick Start

### Installation (with UV)

```bash
cd ~/projects/rf-detr

# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies
uv sync

# Or with optional dependencies
uv sync --extra training --extra export --extra mcp

# Run commands
uv run python -m detection.detector --help
```

### Alternative: pip Installation

```bash
cd ~/projects/rf-detr
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

### Run Detection

```python
from detection import MaritimeRFDETR

detector = MaritimeRFDETR(model_size="nano")
detections = detector.detect("image.jpg")

for det in detections:
    print(f"{det.class_name}: {det.confidence:.2%}")
```

### Run MCP Server

```bash
# Standalone RF-DETR MCP server
uv run python -m integration.mcp_tools --port 8001

# Or integrate with existing Maritime MCP Server
# In jetson-mcp-maritime/src/mcp_server.py:
from rf_detr.integration import detect_vessels_rfdetr
mcp.tool()(detect_vessels_rfdetr)
```

---

## Recommended Workflow: Train Large, Quantize

**Why?** Training a larger model and quantizing often beats training Nano directly.

```
┌──────────────────────────────────────────────────────────────┐
│  DESKTOP/CLOUD: Train RF-DETR Medium/Large for best accuracy │
│                          ↓                                   │
│  DESKTOP: Export to ONNX → Quantize to FP16/INT8            │
│                          ↓                                   │
│  JETSON: Convert ONNX → TensorRT engine for fast inference  │
└──────────────────────────────────────────────────────────────┘
```

### Export Commands

```bash
# Export PyTorch to ONNX with FP16
uv run python -m export.exporter onnx \
    --model models/best.pt \
    --output models/best_fp16.onnx \
    --fp16

# Quantize to INT8 with calibration images
uv run python -m export.exporter int8 \
    --model models/best.onnx \
    --output models/best_int8.onnx \
    --calibration data/calibration_images

# On Jetson: Convert to TensorRT
python -m export.exporter tensorrt \
    --model models/best_fp16.onnx \
    --output models/best.engine

# Benchmark different formats
uv run python -m export.exporter benchmark --model models/best.onnx
```

---

## Model Selection

| Size | Latency | mAP | Memory | Use Case |
|------|---------|-----|--------|----------|
| **Nano** | 2.3ms | 48.4 | ~2GB | Jetson Orin Nano |
| Small | 3.5ms | 53.0 | ~3GB | Jetson Orin NX |
| Medium | 4.4ms | 54.7 | ~4GB | Jetson AGX Orin |
| Large | 5.6ms | 56.5 | ~6GB | Desktop/Server |

---

## COLREGS Priority

| Priority | Vessels | Action |
|----------|---------|--------|
| 1 | Restricted, Aground | We MUST give way |
| 2 | Sailing, Fishing, Towing | We MUST give way |
| 3 | Power-driven | Apply crossing/overtaking rules |
| 4 | Small craft | They should give way |
| 5 | Navigation aids | Avoid |
| 6 | Debris, Unknown | Avoid |

---

## Common Commands

### Training

```bash
# Basic training
python -m training.train --dataset data/coco --epochs 100 --model nano

# Fine-tune existing model
python -m training.train --dataset data/coco --checkpoint models/base.pt --fine-tune
```

### Dataset Conversion

```bash
# Convert YOLO to COCO format
python -m training.coco_utils convert \
    --input yolo_data/ \
    --output coco.json \
    --classes vessel_motor,vessel_sailing,buoy_red

# Validate COCO dataset
python -m training.coco_utils validate --annotations coco.json --images images/
```

### Auto-Annotation

```bash
# Auto-annotate images with RF-DETR
python -m annotation.annotator auto \
    --images data/images \
    --output annotations.json \
    --confidence 0.3

# With LLM enhancement
python -m annotation.annotator full \
    --images data/images \
    --output annotations.json \
    --api-key $GEMINI_API_KEY
```

---

## MCP Tools

| Tool | Purpose |
|------|---------|
| `detect_with_rfdetr(image_path)` | Basic detection |
| `detect_vessels_rfdetr(image_path)` | COLREGS-aware detection |
| `get_rfdetr_status()` | Check model status |
| `compare_yolo_rfdetr(image_path)` | Compare both models |
| `preload_rfdetr_model()` | Pre-load at startup |

---

## COCO vs YOLO Format

| Aspect | COCO | YOLO |
|--------|------|------|
| Format | Single JSON | Per-image TXT |
| BBox | [x, y, w, h] absolute | [cx, cy, w, h] normalized |
| Origin | Top-left | Center |
| IDs | 1-indexed | 0-indexed |

### COCO BBox Conversion

```python
# YOLO → COCO
x = (cx - w/2) * img_width
y = (cy - h/2) * img_height
width = w * img_width
height = h * img_height

# COCO → YOLO  
cx = (x + w/2) / img_width
cy = (y + h/2) / img_height
```

---

## File Structure

```
rf-detr/
├── detection/
│   ├── __init__.py
│   └── detector.py         # MaritimeRFDETR class
├── training/
│   ├── __init__.py
│   ├── train.py            # RFDETRTrainer class
│   └── coco_utils.py       # COCO format utilities
├── annotation/
│   ├── __init__.py
│   └── annotator.py        # COCOAnnotator + LLM
├── integration/
│   ├── __init__.py
│   └── mcp_tools.py        # MCP server tools
├── config/
│   ├── colregs_classes.yaml
│   └── training.yaml
├── models/                  # Trained checkpoints
├── input/                   # Input images
└── output/                  # Detection results
```

---

## Environment Variables

```bash
export GEMINI_API_KEY=your_key     # For LLM annotation
export RFDETR_DEVICE=cuda          # Force GPU (or "cpu")
```

---

## Troubleshooting

### CUDA Architecture Mismatch
On Jetson without JetPack PyTorch:
```bash
export RFDETR_DEVICE=cpu
```

### Out of Memory
- Reduce batch_size in training.yaml
- Use smaller model (nano instead of small)
- Enable gradient_checkpointing

### Slow First Inference
Call `preload_rfdetr_model()` at startup to avoid cold start latency.
