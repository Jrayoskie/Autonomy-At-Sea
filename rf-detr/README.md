# RF-DETR Maritime - Transformer-Based Detection for Autonomous Navigation

A research toolkit for RF-DETR (Real-Time Detection Transformer) based object detection in maritime autonomous navigation. This project investigates transformer architectures as an alternative to YOLO for SWaP-constrained environments like the Jetson Orin Nano.

**Target Platform**: NVIDIA Jetson Orin Nano (8GB)  
**Research Focus**: COCO-format training with rich metadata for navigation decisions  
**Package Manager**: UV (recommended) or pip

---

## 🎯 Research Objectives

This project explores whether RF-DETR offers advantages over YOLO for maritime detection:

1. **Better Training Signal**: COCO format allows richer annotations (segmentation, attributes, relationships) that may produce more informed models

2. **Transformer Benefits**: Attention mechanisms may better capture global context (horizon, water patterns, vessel relationships)

3. **Train Large, Deploy Small**: Train RF-DETR Medium/Large for accuracy, then quantize to INT8/FP16 for Jetson deployment

4. **Semantic Richness**: Explore whether COCO's hierarchical categories and attributes improve decision-making

---

## 📁 Project Structure

```
rf-detr/
├── README.md                    # This file
├── QUICK_REFERENCE.md          # One-page command reference
├── pyproject.toml              # UV/pip dependencies
│
├── detection/                   # RF-DETR detection wrapper
│   ├── __init__.py
│   └── detector.py             # MaritimeRFDETR with COLREGS
│
├── training/                    # Model training tools
│   ├── __init__.py
│   ├── train.py                # RFDETRTrainer class
│   └── coco_utils.py           # COCO format + YOLO conversion
│
├── export/                      # Model export and quantization
│   ├── __init__.py
│   └── exporter.py             # ONNX, INT8, TensorRT export
│
├── annotation/                  # COCO format annotation tools
│   ├── __init__.py
│   └── annotator.py            # COCOAnnotator + Gemini LLM
│
├── integration/                 # MCP server integration
│   ├── __init__.py
│   └── mcp_tools.py            # FastMCP tool functions
│
├── config/                      # Configuration files
│   ├── colregs_classes.yaml    # 18 maritime vessel classes
│   └── training.yaml           # Training hyperparameters
│
├── models/                      # Trained models and checkpoints
├── input/                       # Input images for testing
└── output/                      # Detection results
```

---

## 🚀 Quick Start

### Installation with UV (Recommended)

```bash
cd ~/projects/rf-detr

# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies
uv sync

# With optional extras (training, export, MCP server)
uv sync --extra all

# Run commands
uv run python -m detection.detector image.jpg
```

### Install into the Shared Workspace Environment

```bash
# Run from the Autonomy-At-Sea repository root after activating its .venv
source .venv/bin/activate
python -m pip install -e ./rf-detr

# Optional: add RF-DETR training, export, and VLM annotation tools
python -m pip install -e "./rf-detr[training,export,annotation]"
```

On Windows PowerShell, activate the shared environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Standalone UV Environment

Use this only when developing RF-DETR independently of the workspace environment.

```bash
cd ~/projects/rf-detr
uv sync
```

### Basic Detection

```python
from detection import MaritimeRFDETR

# Load detector (uses RF-DETR Nano by default for Jetson)
detector = MaritimeRFDETR(model_size="nano")

# Run detection
detections = detector.detect("image.jpg", confidence=0.5)

for det in detections:
    print(f"{det.class_name}: {det.confidence:.2f}")
    print(f"  Bearing: {det.relative_bearing}°")
    print(f"  Distance: {det.estimated_distance_m:.0f}m")
    print(f"  COLREGS Priority: {det.colregs_priority}")
```

### Training on Custom Data

```python
from training import train_rfdetr

# Train with COCO-format annotations
train_rfdetr(
    dataset_path="path/to/coco_dataset",
    model_size="small",         # nano, small, medium, large
    epochs=50,
    batch_size=8,               # Reduce for Jetson training
    image_size=512,
)
```

---

## 📊 RF-DETR vs YOLO Comparison

| Aspect | RF-DETR | YOLO |
|--------|---------|------|
| **Architecture** | Transformer (DINOv2 backbone) | CNN-based |
| **Annotation Format** | COCO JSON (rich metadata) | YOLO TXT (minimal) |
| **Global Context** | Attention captures full image | Limited receptive field |
| **Small Objects** | Better (transformer attention) | Good with augmentation |
| **Training Data** | Benefits from segmentation masks | Bounding boxes only |
| **Inference Speed** | Competitive (optimized) | Very fast |
| **Edge Deployment** | TensorRT supported | TensorRT optimized |

### Model Size Comparison (COCO benchmark)

| Model | mAP50 | Params | Latency (T4) | License |
|-------|-------|--------|--------------|---------|
| RF-DETR Nano | 48.4 | 2.3M | 30.5ms | Apache 2.0 |
| RF-DETR Small | 53.0 | 3.5M | 32.1ms | Apache 2.0 |
| RF-DETR Medium | 54.7 | 4.4M | 33.7ms | Apache 2.0 |
| YOLOv8n | 37.3 | 3.2M | ~8ms | AGPL-3.0 |
| YOLOv8s | 44.9 | 11.2M | ~12ms | AGPL-3.0 |

*Note: RF-DETR shows higher mAP but slightly higher latency. Jetson benchmarks needed.*

---

## 🏷️ COCO Format for Maritime Annotations

### Why COCO over YOLO format?

**YOLO format** (one line per object):
```
0 0.5 0.5 0.2 0.1
```
Just: `class_id x_center y_center width height`

**COCO format** (JSON with rich metadata):
```json
{
  "images": [...],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 2,
      "bbox": [100, 200, 150, 80],
      "area": 12000,
      "segmentation": [[...]],
      "attributes": {
        "underway": true,
        "relative_bearing": 45.0,
        "estimated_distance_m": 150,
        "colregs_action": "stand_on"
      }
    }
  ],
  "categories": [
    {
      "id": 2,
      "name": "sailing_vessel",
      "supercategory": "vessel",
      "colregs_priority": 60
    }
  ]
}
```

### Benefits for Navigation Decisions

1. **Hierarchical Categories**: `vessel > sailing_vessel > racing_sailboat`
2. **Custom Attributes**: Store bearing, distance, motion, COLREGS status
3. **Segmentation Masks**: Precise vessel boundaries for distance estimation
4. **Relationships**: Track vessel-to-vessel spatial relationships

---

## 🔌 MCP Server Integration

This project provides a drop-in replacement for the YOLO detection module in `jetson-mcp-maritime`:

```python
# In jetson-mcp-maritime/src/mcp_server.py

# Option 1: Use YOLO (current)
from yolo_detection import detect_vessels

# Option 2: Use RF-DETR (this project)
from rfdetr_detection import detect_vessels  # Same API!
```

See `integration/mcp_tools.py` for the compatible interface.

---

## 🏋️ Training Workflow

### Recommended: Train Large, Quantize for Deployment

Training a larger model and quantizing often beats training a small model directly:

```
┌──────────────────────────────────────────────────────────────┐
│  1. TRAIN (Desktop/Cloud with powerful GPU)                 │
│     Train RF-DETR Medium or Large for maximum accuracy      │
└──────────────────────────────────┬───────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────┐
│  2. EXPORT (Desktop)                                         │
│     PyTorch → ONNX → Quantize FP16/INT8 → Simplified ONNX   │
└──────────────────────────────────┬───────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────┐
│  3. DEPLOY (Jetson Orin Nano)                                │
│     ONNX → TensorRT Engine → Fast inference!                │
└──────────────────────────────────────────────────────────────┘
```

### 1. Prepare COCO Dataset

You have multiple options for creating training data:

#### Option A: VLM Auto-Annotation (Gemini)

Best for: Your Google Drive images, new maritime footage

```bash
# Set your Gemini API key
export GEMINI_API_KEY="your-key-here"

# Auto-annotate images with VLM
uv run python -c "
from annotation import run_annotation
stats = run_annotation('input/', 'output/')
print(f'{stats.total_detections} vessels detected')
"
```

#### Option B: Convert Existing Datasets

Best for: LaRS, WaterScenes, and other maritime datasets

See `docs/DATASET_CONVERSION.md` for detailed conversion guides with code skeletons.

```python
# Example: Convert YOLO labels to COCO
from training.coco_utils import yolo_to_coco

yolo_to_coco(
    images_dir="yolo_dataset/images",
    labels_dir="yolo_dataset/labels", 
    output_path="coco/annotations.json",
    class_names=["vessel", "buoy", "kayak"]
)
```

#### Option C: Merge Multiple Sources

```python
# Combine VLM annotations + converted datasets
from annotation.pipeline import get_coco_categories
import json

# Load and merge (see docs/DATASET_CONVERSION.md for full example)
```

### 2. Train Model (on Desktop/Cloud)

```bash
# Train RF-DETR Medium for best accuracy
uv run python -m training.train \
    --dataset data/maritime_coco \
    --model medium \
    --epochs 100 \
    --batch-size 8
```

### 3. Export and Quantize

```bash
# Export to ONNX with FP16
uv run python -m export.exporter onnx \
    --model models/best.pt \
    --output models/best_fp16.onnx \
    --fp16

# Quantize to INT8 with calibration images (best accuracy)
uv run python -m export.exporter int8 \
    --model models/best.onnx \
    --output models/best_int8.onnx \
    --calibration data/calibration_images
```

### 4. Deploy to Jetson

```bash
# On Jetson: Convert ONNX to TensorRT engine
python -m export.exporter tensorrt \
    --model models/best_fp16.onnx \
    --output models/best.engine

# Benchmark
python -m export.exporter benchmark --model models/best.engine
```

---

## ⚡ Jetson Orin Nano Considerations

### Memory Constraints (8GB)
- Train on workstation, deploy quantized model to Jetson
- Use FP16 or INT8 TensorRT for inference
- Batch size 1-2 if training on device

### Optimization Tips
1. **TensorRT Export**: Critical for real-time performance (3-5x speedup)
2. **INT8 Quantization**: 4x smaller, 2-3x faster with proper calibration
3. **Image Size**: 384×384 or 512×512 (not 640×640)
4. **Calibration Data**: Use 100+ maritime images for INT8 calibration

### Expected Performance (estimates, to be benchmarked)

| Model | Jetson Orin Nano | Notes |
|-------|------------------|-------|
| RF-DETR Nano (FP16) | ~15 FPS | Smallest, fastest |
| RF-DETR Small (FP16) | ~10 FPS | Good accuracy/speed |
| YOLO v8n (FP16) | ~25 FPS | Baseline comparison |

*Actual benchmarks should be recorded in RESEARCH_NOTES.md*

---

## 📚 Ported Code from Previous Projects

### From `yolo/`
- `tracking/distance_estimator.py` - Pinhole camera distance model
- `tracking/tracker.py` - Multi-frame object tracking
- `annotation/` - Adapted for COCO format output

### From `jetson-mcp-maritime/`
- MCP server integration patterns
- COLREGS priority definitions
- Camera FOV and bearing calculations

### From `water_segment/`
- Segmentation model architecture reference
- Mask generation for instance segmentation training data

---

## 🔬 Research Questions to Explore

1. **Does COCO training improve decision-making?**
   - Compare navigation decisions with YOLO vs RF-DETR models
   - Measure if richer annotations lead to better COLREGS compliance

2. **Transformer attention for maritime scenes?**
   - Visualize attention maps on water/vessel boundaries
   - Does attention help with horizon detection?

3. **SWAP trade-offs on Jetson Orin Nano?**
   - Benchmark FPS, power consumption, accuracy
   - Find optimal model size for real-time operation

4. **Instance segmentation value?**
   - Does precise vessel segmentation improve distance estimation?
   - Worth the additional computation?

---

## 📝 Research Log

Document your experiments in `RESEARCH_NOTES.md`:

```markdown
## Experiment 1: Baseline RF-DETR on Jetson
Date: YYYY-MM-DD
Model: RF-DETR Small
Dataset: [describe]
Results:
- FPS: 
- mAP50: 
- Power: 
Observations:
```

---

## 🔗 Resources

- [RF-DETR GitHub](https://github.com/roboflow/rf-detr)
- [RF-DETR Documentation](https://rfdetr.roboflow.com/)
- [COCO Dataset Format](https://cocodataset.org/#format-data)
- [Roboflow Training Notebooks](https://github.com/roboflow/notebooks)
- [Jetson AI Containers](https://github.com/dusty-nv/jetson-containers)

---

## 👥 Previous Work

This project builds on:
- **LLM-Maritime-Autonomy** (`yolo/`): Annotation pipeline, training configs
- **colreg-nav**: Tracking, distance estimation, navigation logic  
- **jetson-mcp-maritime**: MCP server, integration patterns
- **water_segment**: Segmentation model architecture

---

## 📄 License

Research use. Core RF-DETR models (Nano-Large) are Apache 2.0.
XLarge and 2XLarge require Roboflow account (PML 1.0 license).
