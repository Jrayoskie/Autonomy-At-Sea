#!/usr/bin/env python3
"""
================================================================================
RF-DETR MODEL EXPORTER
================================================================================

Export trained RF-DETR models to optimized formats for Jetson deployment.

RECOMMENDED WORKFLOW:
--------------------

    ┌─────────────────────────────────────────────────────────────────┐
    │                     TRAINING (Desktop/Cloud)                     │
    │                                                                  │
    │   Train RF-DETR Medium/Large → best.pt (most accurate model)    │
    └────────────────────────────┬────────────────────────────────────┘
                                 │
                                 ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                        EXPORT (Desktop)                          │
    │                                                                  │
    │   PyTorch (.pt) → ONNX → Quantize (INT8/FP16) → Simplified ONNX │
    └────────────────────────────┬────────────────────────────────────┘
                                 │
                                 ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                    DEPLOY (Jetson Orin Nano)                     │
    │                                                                  │
    │   ONNX → TensorRT Engine (.engine) → Fast inference!            │
    └─────────────────────────────────────────────────────────────────┘

WHY TRAIN LARGE AND QUANTIZE?
-----------------------------
Training a larger model and quantizing often beats training a small model:

1. Larger models learn more robust feature representations
2. Quantization reduces precision but preserves learned patterns
3. TensorRT optimizes memory access patterns and fuses operations
4. Result: Similar accuracy to Nano training, but with faster inference

QUANTIZATION OPTIONS:
--------------------
| Method | Precision | Accuracy Loss | Speed Gain | Use Case |
|--------|-----------|---------------|------------|----------|
| FP32 | Full | None | Baseline | Training, debugging |
| FP16 | Half | <1% | 1.5-2x | Default deployment |
| INT8 | 8-bit | 1-3% | 2-4x | Speed priority |
| INT8 + calibration | 8-bit | <1% | 2-4x | Best balance |

================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Union, Tuple
from pathlib import Path
import json
import logging
import time

logger = logging.getLogger(__name__)


# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

@dataclass
class ExportConfig:
    """
    Configuration for model export.
    
    Attributes:
        input_size: Model input resolution (height, width)
        batch_size: Batch size for exported model (1 for real-time)
        dynamic_axes: Enable dynamic batch/resolution
        opset_version: ONNX opset version (17 recommended)
        simplify: Run ONNX simplifier to optimize graph
        fp16: Export with FP16 precision
        int8: Export with INT8 quantization
        calibration_data: Directory of images for INT8 calibration
    """
    input_size: Tuple[int, int] = (640, 640)
    batch_size: int = 1
    dynamic_axes: bool = False
    opset_version: int = 17
    simplify: bool = True
    fp16: bool = True
    int8: bool = False
    calibration_data: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "input_size": self.input_size,
            "batch_size": self.batch_size,
            "dynamic_axes": self.dynamic_axes,
            "opset_version": self.opset_version,
            "simplify": self.simplify,
            "fp16": self.fp16,
            "int8": self.int8,
        }


# ============================================================================
# MODEL EXPORTER CLASS
# ============================================================================

class ModelExporter:
    """
    Export RF-DETR models to optimized formats.
    
    USAGE:
    ------
        exporter = ModelExporter("models/best.pt")
        
        # Export to ONNX with FP16
        exporter.to_onnx("models/best.onnx", fp16=True)
        
        # Quantize to INT8 with calibration
        exporter.quantize_int8(
            "models/best_int8.onnx",
            calibration_dir="data/calibration_images"
        )
        
        # On Jetson: convert to TensorRT
        exporter.to_tensorrt("models/best.engine")
    
    Attributes:
        model_path: Path to source PyTorch model
        model: Loaded model instance
        model_size: Detected model size (nano/small/medium/large)
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        model_size: Optional[str] = None,
    ):
        """
        Initialize exporter with a trained model.
        
        Args:
            model_path: Path to .pt checkpoint file
            model_size: Model size (auto-detected if None)
        """
        self.model_path = Path(model_path)
        self.model_size = model_size
        self.model = None
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        logger.info(f"Initialized exporter for: {self.model_path}")
    
    def _load_model(self):
        """Load the PyTorch model."""
        if self.model is not None:
            return
        
        try:
            from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge
            import torch
            
            # Try to detect model size from checkpoint
            state_dict = torch.load(self.model_path, map_location="cpu")
            
            # Detect size from parameter count or explicit size
            if self.model_size is None:
                # Heuristic based on parameter count
                param_count = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
                
                if param_count < 5_000_000:
                    self.model_size = "nano"
                elif param_count < 10_000_000:
                    self.model_size = "small"
                elif param_count < 20_000_000:
                    self.model_size = "medium"
                else:
                    self.model_size = "large"
                
                logger.info(f"Auto-detected model size: {self.model_size} ({param_count:,} params)")
            
            # Load appropriate model class
            model_classes = {
                "nano": RFDETRNano,
                "small": RFDETRSmall,
                "medium": RFDETRMedium,
                "large": RFDETRLarge,
            }
            
            ModelClass = model_classes[self.model_size]
            self.model = ModelClass(pretrained=False)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            
            logger.info(f"Loaded {self.model_size} model from {self.model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def to_onnx(
        self,
        output_path: Union[str, Path],
        config: Optional[ExportConfig] = None,
    ) -> Path:
        """
        Export model to ONNX format.
        
        ONNX (Open Neural Network Exchange) is a cross-platform format
        that can be run with ONNX Runtime or converted to TensorRT.
        
        Args:
            output_path: Output .onnx file path
            config: Export configuration
            
        Returns:
            Path to exported ONNX model
        
        EXPORT PROCESS:
        ---------------
        1. Trace model with dummy input
        2. Export to ONNX with specified opset
        3. Optionally simplify graph (removes redundant ops)
        4. Optionally convert to FP16
        """
        import torch
        
        self._load_model()
        config = config or ExportConfig()
        output_path = Path(output_path)
        
        logger.info(f"Exporting to ONNX: {output_path}")
        logger.info(f"  Input size: {config.input_size}")
        logger.info(f"  Opset: {config.opset_version}")
        
        # Create dummy input
        h, w = config.input_size
        dummy_input = torch.randn(config.batch_size, 3, h, w)
        
        # Dynamic axes for variable batch size
        dynamic_axes = None
        if config.dynamic_axes:
            dynamic_axes = {
                "images": {0: "batch"},
                "boxes": {0: "batch"},
                "scores": {0: "batch"},
                "labels": {0: "batch"},
            }
        
        # Export to ONNX
        temp_path = output_path.with_suffix(".temp.onnx")
        
        torch.onnx.export(
            self.model,
            dummy_input,
            str(temp_path),
            opset_version=config.opset_version,
            input_names=["images"],
            output_names=["boxes", "scores", "labels"],
            dynamic_axes=dynamic_axes,
        )
        
        # Load and optionally simplify
        import onnx
        model_onnx = onnx.load(str(temp_path))
        
        if config.simplify:
            try:
                import onnxsim
                model_onnx, check = onnxsim.simplify(model_onnx)
                assert check, "Simplified ONNX model validation failed"
                logger.info("  Applied ONNX simplification")
            except ImportError:
                logger.warning("  onnxsim not installed, skipping simplification")
        
        # Convert to FP16 if requested
        if config.fp16:
            model_onnx = self._convert_to_fp16(model_onnx)
            logger.info("  Converted to FP16")
        
        # Save final model
        onnx.save(model_onnx, str(output_path))
        temp_path.unlink()  # Remove temp file
        
        # Log file size
        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"  Exported: {output_path} ({size_mb:.1f} MB)")
        
        return output_path
    
    def _convert_to_fp16(self, model_onnx):
        """Convert ONNX model to FP16 precision."""
        from onnx import numpy_helper
        import numpy as np
        
        # Convert all float32 tensors to float16
        for tensor in model_onnx.graph.initializer:
            if tensor.data_type == 1:  # FLOAT
                arr = numpy_helper.to_array(tensor)
                arr_fp16 = arr.astype(np.float16)
                tensor.CopyFrom(numpy_helper.from_array(arr_fp16, tensor.name))
        
        return model_onnx
    
    def quantize_int8(
        self,
        output_path: Union[str, Path],
        onnx_path: Optional[Union[str, Path]] = None,
        calibration_dir: Optional[Union[str, Path]] = None,
        num_calibration_images: int = 100,
    ) -> Path:
        """
        Quantize model to INT8 precision.
        
        INT8 quantization maps FP32 weights to 8-bit integers, reducing
        model size by ~4x and increasing inference speed.
        
        CALIBRATION:
        -----------
        For best accuracy, provide calibration images that represent your
        target domain (maritime scenes). The quantizer analyzes activation
        ranges to minimize quantization error.
        
        Without calibration, uses "naive" quantization which may have
        higher accuracy loss.
        
        Args:
            output_path: Output path for quantized model
            onnx_path: Input ONNX model (exports if None)
            calibration_dir: Directory of calibration images
            num_calibration_images: Number of images for calibration
            
        Returns:
            Path to quantized model
        """
        import onnx
        from onnxruntime.quantization import quantize_dynamic, quantize_static
        from onnxruntime.quantization import QuantType
        
        output_path = Path(output_path)
        
        # Export to ONNX first if needed
        if onnx_path is None:
            onnx_path = output_path.with_suffix(".fp32.onnx")
            self.to_onnx(onnx_path, ExportConfig(fp16=False))
        
        onnx_path = Path(onnx_path)
        
        logger.info(f"Quantizing to INT8: {output_path}")
        
        if calibration_dir:
            # Static quantization with calibration
            logger.info(f"  Using calibration data from: {calibration_dir}")
            
            # Create calibration data reader
            calibration_reader = self._create_calibration_reader(
                calibration_dir, num_calibration_images
            )
            
            quantize_static(
                str(onnx_path),
                str(output_path),
                calibration_reader,
                quant_format=QuantType.QInt8,
            )
        else:
            # Dynamic quantization (no calibration)
            logger.warning("  No calibration data - using dynamic quantization")
            logger.warning("  For better accuracy, provide calibration images")
            
            quantize_dynamic(
                str(onnx_path),
                str(output_path),
                weight_type=QuantType.QInt8,
            )
        
        # Log size reduction
        original_size = onnx_path.stat().st_size / (1024 * 1024)
        quantized_size = output_path.stat().st_size / (1024 * 1024)
        reduction = (1 - quantized_size / original_size) * 100
        
        logger.info(f"  Original: {original_size:.1f} MB")
        logger.info(f"  Quantized: {quantized_size:.1f} MB ({reduction:.0f}% smaller)")
        
        return output_path
    
    def _create_calibration_reader(self, calibration_dir: Union[str, Path], num_images: int):
        """Create calibration data reader for static quantization."""
        from onnxruntime.quantization import CalibrationDataReader
        from PIL import Image
        import numpy as np
        
        calibration_dir = Path(calibration_dir)
        
        class MaritimeCalibrationReader(CalibrationDataReader):
            def __init__(self, images_dir, num_images):
                self.images = list(images_dir.glob("*.jpg"))[:num_images]
                self.images += list(images_dir.glob("*.png"))[:num_images - len(self.images)]
                self.index = 0
                
            def get_next(self):
                if self.index >= len(self.images):
                    return None
                
                img_path = self.images[self.index]
                self.index += 1
                
                # Load and preprocess image
                img = Image.open(img_path).convert("RGB")
                img = img.resize((640, 640))
                img_array = np.array(img).astype(np.float32) / 255.0
                img_array = np.transpose(img_array, (2, 0, 1))  # HWC to CHW
                img_array = np.expand_dims(img_array, 0)  # Add batch dim
                
                return {"images": img_array}
        
        return MaritimeCalibrationReader(calibration_dir, num_images)
    
    def to_tensorrt(
        self,
        output_path: Union[str, Path],
        onnx_path: Optional[Union[str, Path]] = None,
        fp16: bool = True,
        int8: bool = False,
        workspace_gb: float = 4.0,
    ) -> Path:
        """
        Convert ONNX model to TensorRT engine.
        
        RUN THIS ON THE JETSON - TensorRT engines are architecture-specific
        and must be built on the target device.
        
        TensorRT provides significant speedups through:
        - Layer fusion (combining operations)
        - Kernel auto-tuning for specific GPU
        - Memory optimization
        - Precision calibration
        
        Args:
            output_path: Output .engine file path
            onnx_path: Input ONNX model (exports if None)
            fp16: Enable FP16 precision
            int8: Enable INT8 precision (requires calibration)
            workspace_gb: GPU workspace size in GB
            
        Returns:
            Path to TensorRT engine
            
        JETSON DEPLOYMENT:
        -----------------
        1. Copy ONNX model to Jetson
        2. Run this function on Jetson to build engine
        3. Engine is optimized for that specific GPU
        
        Example:
            # On Jetson Orin Nano
            exporter = ModelExporter("best.onnx")
            exporter.to_tensorrt("best.engine", fp16=True)
        """
        output_path = Path(output_path)
        
        # Check if running on Jetson/CUDA device
        try:
            import tensorrt as trt
        except ImportError:
            logger.error("TensorRT not available")
            logger.error("This function must be run on a system with TensorRT installed")
            logger.error("On Jetson, TensorRT is included with JetPack")
            raise
        
        # Export to ONNX first if needed
        if onnx_path is None:
            onnx_path = output_path.with_suffix(".onnx")
            self.to_onnx(onnx_path, ExportConfig(fp16=False, simplify=True))
        
        onnx_path = Path(onnx_path)
        
        logger.info(f"Building TensorRT engine: {output_path}")
        logger.info(f"  FP16: {fp16}, INT8: {int8}")
        logger.info(f"  Workspace: {workspace_gb} GB")
        
        # Build TensorRT engine
        TRT_LOGGER = trt.Logger(trt.Logger.INFO)
        
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    logger.error(f"  ONNX parse error: {parser.get_error(error)}")
                raise RuntimeError("Failed to parse ONNX model")
        
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            int(workspace_gb * 1024 * 1024 * 1024)
        )
        
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if int8:
            config.set_flag(trt.BuilderFlag.INT8)
            # INT8 calibration would be set here
        
        # Build engine
        logger.info("  Building engine (this may take several minutes)...")
        start_time = time.time()
        
        engine = builder.build_serialized_network(network, config)
        
        if engine is None:
            raise RuntimeError("Failed to build TensorRT engine")
        
        build_time = time.time() - start_time
        logger.info(f"  Build completed in {build_time:.1f} seconds")
        
        # Save engine
        with open(output_path, "wb") as f:
            f.write(engine)
        
        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"  Saved: {output_path} ({size_mb:.1f} MB)")
        
        return output_path


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def export_to_onnx(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    input_size: Tuple[int, int] = (640, 640),
    fp16: bool = True,
    simplify: bool = True,
) -> Path:
    """
    Convenience function to export PyTorch model to ONNX.
    
    Args:
        model_path: Path to .pt file
        output_path: Output .onnx path
        input_size: Model input resolution
        fp16: Use FP16 precision
        simplify: Simplify ONNX graph
        
    Returns:
        Path to exported ONNX model
    """
    config = ExportConfig(
        input_size=input_size,
        fp16=fp16,
        simplify=simplify,
    )
    
    exporter = ModelExporter(model_path)
    return exporter.to_onnx(output_path, config)


def quantize_onnx(
    onnx_path: Union[str, Path],
    output_path: Union[str, Path],
    calibration_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Convenience function to quantize ONNX model to INT8.
    
    Args:
        onnx_path: Input ONNX model
        output_path: Output quantized model
        calibration_dir: Directory of calibration images
        
    Returns:
        Path to quantized model
    """
    exporter = ModelExporter.__new__(ModelExporter)
    exporter.model_path = Path(onnx_path)
    exporter.model = None
    exporter.model_size = None
    
    return exporter.quantize_int8(output_path, onnx_path, calibration_dir)


def convert_to_tensorrt(
    onnx_path: Union[str, Path],
    output_path: Union[str, Path],
    fp16: bool = True,
) -> Path:
    """
    Convenience function to convert ONNX to TensorRT.
    
    MUST BE RUN ON JETSON/CUDA DEVICE.
    
    Args:
        onnx_path: Input ONNX model
        output_path: Output .engine path
        fp16: Use FP16 precision
        
    Returns:
        Path to TensorRT engine
    """
    exporter = ModelExporter.__new__(ModelExporter)
    exporter.model_path = Path(onnx_path)
    exporter.model = None
    exporter.model_size = None
    
    return exporter.to_tensorrt(output_path, onnx_path, fp16=fp16)


def benchmark_model(
    model_path: Union[str, Path],
    input_size: Tuple[int, int] = (640, 640),
    num_iterations: int = 100,
    warmup: int = 10,
) -> Dict[str, Any]:
    """
    Benchmark model inference speed.
    
    Works with PyTorch (.pt), ONNX (.onnx), or TensorRT (.engine) models.
    
    Args:
        model_path: Path to model file
        input_size: Input resolution (H, W)
        num_iterations: Number of timed iterations
        warmup: Warmup iterations
        
    Returns:
        Benchmark results with latency statistics
    """
    import numpy as np
    
    model_path = Path(model_path)
    suffix = model_path.suffix.lower()
    
    logger.info(f"Benchmarking: {model_path}")
    logger.info(f"  Input size: {input_size}")
    logger.info(f"  Iterations: {num_iterations}")
    
    times = []
    
    if suffix == ".pt":
        # PyTorch model
        import torch
        from rfdetr import RFDETRNano
        
        model = RFDETRNano(pretrained=False)
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        
        if torch.cuda.is_available():
            model = model.cuda()
            dummy = torch.randn(1, 3, *input_size).cuda()
        else:
            dummy = torch.randn(1, 3, *input_size)
        
        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                _ = model(dummy)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Benchmark
        for _ in range(num_iterations):
            start = time.perf_counter()
            with torch.no_grad():
                _ = model(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    
    elif suffix == ".onnx":
        # ONNX model
        import onnxruntime as ort
        
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = ort.InferenceSession(str(model_path), providers=providers)
        
        dummy = np.random.randn(1, 3, *input_size).astype(np.float32)
        input_name = session.get_inputs()[0].name
        
        # Warmup
        for _ in range(warmup):
            _ = session.run(None, {input_name: dummy})
        
        # Benchmark
        for _ in range(num_iterations):
            start = time.perf_counter()
            _ = session.run(None, {input_name: dummy})
            times.append((time.perf_counter() - start) * 1000)
    
    elif suffix == ".engine":
        # TensorRT engine
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            
            with open(model_path, "rb") as f:
                runtime = trt.Runtime(TRT_LOGGER)
                engine = runtime.deserialize_cuda_engine(f.read())
            
            context = engine.create_execution_context()
            
            # Allocate buffers
            dummy = np.random.randn(1, 3, *input_size).astype(np.float32)
            d_input = cuda.mem_alloc(dummy.nbytes)
            cuda.memcpy_htod(d_input, dummy)
            
            # Warmup
            for _ in range(warmup):
                context.execute_v2([int(d_input)])
            
            # Benchmark
            for _ in range(num_iterations):
                start = time.perf_counter()
                context.execute_v2([int(d_input)])
                cuda.Context.synchronize()
                times.append((time.perf_counter() - start) * 1000)
                
        except ImportError:
            logger.error("TensorRT/PyCUDA not available for benchmarking")
            return {"error": "TensorRT not available"}
    
    else:
        raise ValueError(f"Unsupported model format: {suffix}")
    
    times = np.array(times)
    results = {
        "model": str(model_path),
        "format": suffix[1:],
        "input_size": input_size,
        "iterations": num_iterations,
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "fps": float(1000 / np.mean(times)),
    }
    
    logger.info(f"  Mean latency: {results['mean_ms']:.2f} ms")
    logger.info(f"  Throughput: {results['fps']:.1f} FPS")
    
    return results


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    """
    Export CLI.
    
    Usage:
        # Export to ONNX with FP16
        python exporter.py onnx --model best.pt --output best.onnx --fp16
        
        # Quantize to INT8 with calibration
        python exporter.py int8 --model best.onnx --output best_int8.onnx \
            --calibration data/calibration
        
        # Convert to TensorRT (run on Jetson)
        python exporter.py tensorrt --model best.onnx --output best.engine
        
        # Benchmark model
        python exporter.py benchmark --model best.onnx
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="RF-DETR Model Exporter")
    subparsers = parser.add_subparsers(dest="command")
    
    # ONNX export
    onnx_parser = subparsers.add_parser("onnx", help="Export to ONNX")
    onnx_parser.add_argument("--model", required=True, help="Input .pt model")
    onnx_parser.add_argument("--output", required=True, help="Output .onnx path")
    onnx_parser.add_argument("--size", type=int, nargs=2, default=[640, 640], help="Input size")
    onnx_parser.add_argument("--fp16", action="store_true", help="FP16 precision")
    onnx_parser.add_argument("--no-simplify", action="store_true", help="Skip simplification")
    
    # INT8 quantization
    int8_parser = subparsers.add_parser("int8", help="Quantize to INT8")
    int8_parser.add_argument("--model", required=True, help="Input ONNX model")
    int8_parser.add_argument("--output", required=True, help="Output path")
    int8_parser.add_argument("--calibration", help="Calibration images directory")
    
    # TensorRT conversion
    trt_parser = subparsers.add_parser("tensorrt", help="Convert to TensorRT")
    trt_parser.add_argument("--model", required=True, help="Input ONNX model")
    trt_parser.add_argument("--output", required=True, help="Output .engine path")
    trt_parser.add_argument("--fp16", action="store_true", default=True, help="FP16 (default)")
    trt_parser.add_argument("--int8", action="store_true", help="INT8 precision")
    
    # Benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Benchmark model")
    bench_parser.add_argument("--model", required=True, help="Model path")
    bench_parser.add_argument("--size", type=int, nargs=2, default=[640, 640], help="Input size")
    bench_parser.add_argument("--iterations", type=int, default=100)
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    
    if args.command == "onnx":
        export_to_onnx(
            args.model,
            args.output,
            tuple(args.size),
            fp16=args.fp16,
            simplify=not args.no_simplify,
        )
    
    elif args.command == "int8":
        quantize_onnx(args.model, args.output, args.calibration)
    
    elif args.command == "tensorrt":
        convert_to_tensorrt(args.model, args.output, fp16=args.fp16)
    
    elif args.command == "benchmark":
        results = benchmark_model(
            args.model,
            tuple(args.size),
            args.iterations,
        )
        print(json.dumps(results, indent=2))
    
    else:
        parser.print_help()
