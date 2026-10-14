"""
================================================================================
RF-DETR DETECTION MODULE
================================================================================

This module provides RF-DETR (Real-Time Detection Transformer) based object 
detection for maritime navigation. It provides the same interface as the 
YOLO detection module for easy integration with the MCP server.

RF-DETR OVERVIEW:
-----------------
RF-DETR is a transformer-based detection architecture that uses:
- DINOv2 vision transformer backbone (pre-trained on large image datasets)
- Deformable attention for efficient multi-scale feature processing
- End-to-end detection without anchor boxes or NMS post-processing

KEY DIFFERENCES FROM YOLO:
--------------------------
| Aspect | RF-DETR | YOLO |
|--------|---------|------|
| Architecture | Transformer | CNN |
| Attention | Global (full image) | Local (kernel) |
| Post-processing | End-to-end | NMS required |
| Training format | COCO JSON | YOLO TXT |

AVAILABLE MODELS:
-----------------
All latencies measured on NVIDIA T4 with TensorRT FP16:

| Size | Class | mAP50 | Latency | Params | License |
|------|-------|-------|---------|--------|---------|
| Nano | RFDETRNano | 48.4 | 30.5ms | 2.3M | Apache 2.0 |
| Small | RFDETRSmall | 53.0 | 32.1ms | 3.5M | Apache 2.0 |
| Medium | RFDETRMedium | 54.7 | 33.7ms | 4.4M | Apache 2.0 |
| Large | RFDETRLarge | 56.5 | 33.9ms | 6.8M | Apache 2.0 |

For Jetson Orin Nano, start with Nano or Small.

================================================================================
"""

from .detector import MaritimeRFDETR, Detection, DetectedVessel

__all__ = [
    'MaritimeRFDETR',
    'Detection', 
    'DetectedVessel',
]
