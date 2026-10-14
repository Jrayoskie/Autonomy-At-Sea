"""
================================================================================
RF-DETR EXPORT MODULE
================================================================================

Model export and optimization for Jetson deployment.

OPTIMIZATION STRATEGY:
---------------------
The recommended workflow is:

1. TRAIN LARGE: Train RF-DETR Medium or Large on a powerful GPU for best accuracy
2. EXPORT TO ONNX: Convert PyTorch model to ONNX format
3. QUANTIZE: Apply INT8 or FP16 quantization to reduce size and increase speed
4. CONVERT TO TENSORRT: On the Jetson, convert ONNX to TensorRT engine

This approach often yields better results than training the Nano model directly,
because larger models learn more robust features that survive quantization.

SUPPORTED EXPORTS:
-----------------
| Format | Use Case | Size Reduction | Speed |
|--------|----------|----------------|-------|
| ONNX | Cross-platform deployment | ~1x | ~1x |
| ONNX FP16 | Jetson GPU inference | ~0.5x | ~1.5x |
| ONNX INT8 | Maximum speed/efficiency | ~0.25x | ~2-3x |
| TensorRT FP16 | Optimized Jetson GPU | ~0.5x | ~2-4x |
| TensorRT INT8 | Maximum Jetson perf | ~0.25x | ~3-5x |

================================================================================
"""

from .exporter import (
    ModelExporter,
    export_to_onnx,
    quantize_onnx,
    convert_to_tensorrt,
    benchmark_model,
)

__all__ = [
    'ModelExporter',
    'export_to_onnx',
    'quantize_onnx', 
    'convert_to_tensorrt',
    'benchmark_model',
]
