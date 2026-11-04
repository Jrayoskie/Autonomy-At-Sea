# Third-Party Licenses

This file lists the third-party software, models, and datasets used by Autonomy At Sea and the license each is distributed under. It satisfies requirement SE-01-02 (UE-01).

This project's own license has not been decided yet (pending sponsor approval). Until then, all rights are reserved by the team and sponsor.

## Software libraries

| Component | Used by | License | Notes |
|---|---|---|---|
| Ultralytics YOLOv8 | LLM-Maritime-Autonomy, mcp_auto_sail_test | AGPL-3.0 | See "Important Notices" below |
| rfdetr (RF-DETR Nano–Large) | rf-detr, mcp_auto_sail_test | Apache 2.0 | XLarge/2XLarge models use Roboflow PML 1.0 — not used |
| segmentation-models-pytorch | spatialawareness4sailing | MIT | U-Net with ResNet-34 encoder |
| PyTorch / torchvision | all perception code | BSD-3-Clause | |
| OpenCV (opencv-python) | all perception code | Apache 2.0 | |
| NumPy | all | BSD-3-Clause | |
| Pillow | spatialawareness4sailing, mcp_auto_sail_test | MIT-CMU (HPND) | |
| pillow-heif | mcp_auto_sail_test | BSD-3-Clause | Bundles libheif (LGPL-3.0) |
| MCP Python SDK (`mcp`) | mcp_auto_sail_test | MIT | |
| FastMCP | rf-detr | Apache 2.0 | |
| FastAPI | spatialawareness4sailing | MIT | |
| Uvicorn | spatialawareness4sailing | BSD-3-Clause | |
| Flask | mcp_auto_sail_test | BSD-3-Clause | |
| Flask-SocketIO | mcp_auto_sail_test | MIT | |
| requests | mcp_auto_sail_test | Apache 2.0 | |
| Ollama | mcp_auto_sail_test (runtime) | MIT | Local LLM server |

## Models

| Model | License | Notes |
|---|---|---|
| YOLOv8 weights (yolov8n.pt and fine-tuned checkpoints) | AGPL-3.0 | Inherits Ultralytics license |
| RF-DETR Nano | Apache 2.0 | |
| U-Net weights (`SMP_UNET_resnet34_8bib_epoch_42.pth`) | Trained by previous team; encoder pretrained on ImageNet | ImageNet terms restrict commercial use of the dataset — confirm with sponsor |
| Qwen 2.5 3B (`qwen2.5:3b`, via Ollama) | Qwen Research License | **Non-commercial / research use only** — see note below |

## Datasets

The YOLO detector was trained on merged public datasets (see `LLM-Maritime-Autonomy/perception/dataset/merge_*.py`). Each dataset's license must be checked on its source page before any commercial use:

| Dataset | Merge script | License |
|---|---|---|
| SeaShips | merge_seaships.py | TODO: verify |
| LaRS | merge_lars.py | TODO: verify |
| MaSTr1325 | merge_mastr.py | TODO: verify |
| MODS | merge_mods.py | TODO: verify |
| Sailboat detector dataset | merge_sailboat_detector.py | TODO: verify |

## Important notices

### AGPL-3.0 (Ultralytics YOLOv8)
AGPL-3.0 is a strong copyleft license. If this system is distributed, or offered to users over a network, the complete source code of the combined work must be made available under AGPL-3.0. For proprietary or commercial deployment, either obtain an Ultralytics Enterprise License or use the RF-DETR (Apache 2.0) pipeline instead of YOLO.

### Qwen Research License (Qwen 2.5 3B)
The Qwen 2.5 3B model may be used for research and non-commercial purposes only. A commercial deployment of the AI Captain would need a different model (for example Qwen 2.5 7B, which is Apache 2.0) or a commercial license from Alibaba Cloud.
