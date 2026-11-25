"""
================================================================================
RF-DETR MARITIME DETECTOR
================================================================================

Core detection class wrapping RF-DETR for maritime object detection.

USAGE EXAMPLE:
--------------
    from detection import MaritimeRFDETR
    
    # Initialize detector (uses Nano by default for Jetson)
    detector = MaritimeRFDETR(model_size="nano")
    
    # Run detection on an image
    detections = detector.detect("input/harbor_scene.jpg")
    
    # Each detection has: class_id, class_name, confidence, bbox, 
    #                     colregs_priority, threat_level
    for det in detections:
        print(f"{det.class_name}: {det.confidence:.2f} at {det.bbox}")

ARCHITECTURE NOTES:
-------------------
RF-DETR uses a DINOv2 vision transformer backbone which captures global context
through self-attention. This is particularly beneficial for maritime scenes:

1. Large context windows help detect vessels at varying distances
2. Global attention captures horizon line and spatial relationships  
3. Transformer architecture handles occlusion better than CNNs

The model outputs are already filtered (no NMS needed), which simplifies
the detection pipeline and reduces latency variance.

================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
from PIL import Image
import logging

# COCO class names for the pretrained model (e.g. 9 -> "boat"), so detections
# aren't labeled "class_9". The module moved between rfdetr versions.
try:
    from rfdetr.assets.coco_classes import COCO_CLASSES
except ImportError:
    try:
        from rfdetr.util.coco_classes import COCO_CLASSES
    except ImportError:
        COCO_CLASSES = {}

# Configure logging
logger = logging.getLogger(__name__)

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class Detection:
    """
    Single detection result from RF-DETR.
    
    Attributes:
        class_id: Integer class identifier (COCO category ID)
        class_name: Human-readable class name
        confidence: Detection confidence score [0, 1]
        bbox: Bounding box as (x1, y1, x2, y2) in pixel coordinates
        bbox_normalized: Bounding box normalized to image dimensions [0, 1]
        center: Center point of detection (x, y)
        area: Area of bounding box in pixels
    
    COORDINATE SYSTEM:
    -----------------
    The bbox uses (x1, y1, x2, y2) format where:
    - (x1, y1) is the top-left corner
    - (x2, y2) is the bottom-right corner
    - Origin is top-left of image
    
    This matches COCO and most detection frameworks.
    """
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    bbox_normalized: Tuple[float, float, float, float] = field(default=(0, 0, 0, 0))
    
    @property
    def center(self) -> Tuple[float, float]:
        """Calculate center point of bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    @property
    def area(self) -> float:
        """Calculate area of bounding box in pixels."""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)
    
    @property
    def width(self) -> float:
        """Width of bounding box."""
        return self.bbox[2] - self.bbox[0]
    
    @property
    def height(self) -> float:
        """Height of bounding box."""
        return self.bbox[3] - self.bbox[1]
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "bbox_normalized": list(self.bbox_normalized),
            "center": list(self.center),
            "area": self.area,
        }


@dataclass 
class DetectedVessel(Detection):
    """
    Maritime-specific detection with COLREGS-relevant attributes.
    
    Extends Detection with maritime domain knowledge needed for
    autonomous navigation decision-making.
    
    COLREGS PRIORITY LEVELS:
    ------------------------
    Priority determines right-of-way per International Regulations for
    Preventing Collisions at Sea (COLREGS):
    
    1 (Highest): Vessels restricted in ability to maneuver
                 - vessel_restricted, vessel_aground
    2: Vessels constrained by draft, fishing, towing
       - vessel_sailing, vessel_fishing  
    3: Power-driven vessels - vessel_motor, vessel_cargo, vessel_tanker
    4: Small craft - vessel_small
    5: Navigational aids - buoy_red, buoy_green, buoy_yellow
    6: Unknown/Other - catch-all for unclassified objects
    
    THREAT LEVELS:
    --------------
    Based on distance, relative speed, and vessel type:
    - 0.0-0.3: Low - safe distance, no action needed
    - 0.3-0.6: Medium - monitor closely
    - 0.6-0.8: High - plan evasive action
    - 0.8-1.0: Critical - immediate action required
    
    Attributes:
        colregs_priority: Priority level for right-of-way [1-6]
        estimated_distance_m: Estimated distance in meters (None if unknown)
        bearing_degrees: Bearing from own vessel [0-360]
        threat_level: Computed threat level [0-1]
        is_crossing: True if on crossing course
        is_head_on: True if on head-on course
        is_overtaking: True if own vessel is overtaking
    """
    colregs_priority: int = 6
    estimated_distance_m: Optional[float] = None
    bearing_degrees: Optional[float] = None
    threat_level: float = 0.0
    is_crossing: bool = False
    is_head_on: bool = False
    is_overtaking: bool = False
    
    def to_dict(self) -> dict:
        """Convert to dictionary including COLREGS fields."""
        base = super().to_dict()
        base.update({
            "colregs_priority": self.colregs_priority,
            "estimated_distance_m": self.estimated_distance_m,
            "bearing_degrees": self.bearing_degrees,
            "threat_level": self.threat_level,
            "is_crossing": self.is_crossing,
            "is_head_on": self.is_head_on,
            "is_overtaking": self.is_overtaking,
        })
        return base


# ============================================================================
# COLREGS CLASS DEFINITIONS
# ============================================================================

# COLREGS vessel classes for maritime detection
# Priority: 1 = highest (restricted), 6 = lowest (unknown)
COLREGS_CLASSES = {
    # Vessels restricted in ability to maneuver (priority 1)
    "vessel_restricted": {"id": 0, "priority": 1, "description": "Vessel restricted in ability to maneuver"},
    "vessel_aground": {"id": 1, "priority": 1, "description": "Vessel aground"},
    
    # Vessels under special rules (priority 2)
    "vessel_sailing": {"id": 2, "priority": 2, "description": "Sailing vessel under sail"},
    "vessel_fishing": {"id": 3, "priority": 2, "description": "Vessel engaged in fishing"},
    "vessel_towing": {"id": 4, "priority": 2, "description": "Vessel engaged in towing"},
    
    # Power-driven vessels (priority 3)
    "vessel_motor": {"id": 5, "priority": 3, "description": "Power-driven vessel"},
    "vessel_cargo": {"id": 6, "priority": 3, "description": "Cargo vessel"},
    "vessel_tanker": {"id": 7, "priority": 3, "description": "Tanker vessel"},
    "vessel_passenger": {"id": 8, "priority": 3, "description": "Passenger vessel"},
    
    # Small craft (priority 4)
    "vessel_small": {"id": 9, "priority": 4, "description": "Small craft/boat"},
    "vessel_kayak": {"id": 10, "priority": 4, "description": "Kayak or canoe"},
    "vessel_jetski": {"id": 11, "priority": 4, "description": "Personal watercraft"},
    
    # Navigational aids (priority 5)
    "buoy_red": {"id": 12, "priority": 5, "description": "Red navigational buoy"},
    "buoy_green": {"id": 13, "priority": 5, "description": "Green navigational buoy"},
    "buoy_yellow": {"id": 14, "priority": 5, "description": "Yellow/special mark buoy"},
    "buoy_cardinal": {"id": 15, "priority": 5, "description": "Cardinal mark buoy"},
    
    # Other objects (priority 6)
    "debris": {"id": 16, "priority": 6, "description": "Floating debris"},
    "unknown": {"id": 17, "priority": 6, "description": "Unknown object"},
}


def get_colregs_priority(class_name: str) -> int:
    """
    Get COLREGS priority for a class name.
    
    Args:
        class_name: Detection class name
        
    Returns:
        Priority level 1-6 (1=highest priority)
    """
    if class_name in COLREGS_CLASSES:
        return COLREGS_CLASSES[class_name]["priority"]
    return 6  # Default to lowest priority


# ============================================================================
# MAIN DETECTOR CLASS
# ============================================================================

class MaritimeRFDETR:
    """
    RF-DETR based maritime object detector.
    
    Wraps the RF-DETR model for maritime-specific detection with COLREGS
    awareness. Designed for deployment on Jetson Orin Nano.
    
    MODEL SELECTION GUIDE:
    ----------------------
    | Model | When to Use |
    |-------|-------------|
    | Nano | Jetson Nano/Orin Nano, real-time required, power constrained |
    | Small | Jetson Orin NX, balanced performance |  
    | Medium | Jetson AGX Orin, higher accuracy needed |
    | Large | Desktop/server, accuracy priority |
    
    USAGE:
    ------
        # Basic usage
        detector = MaritimeRFDETR()
        detections = detector.detect("image.jpg")
        
        # Custom confidence threshold
        detector = MaritimeRFDETR(confidence=0.4)
        
        # Use custom trained model
        detector = MaritimeRFDETR(checkpoint_path="models/maritime_nano.pt")
    
    Attributes:
        model: RF-DETR model instance
        model_size: Size variant (nano/small/medium/large)
        confidence_threshold: Minimum confidence for detections
        device: Computation device (cuda/cpu)
        class_names: List of class names (COLREGS or custom)
    """
    
    # Map model sizes to RF-DETR classes
    MODEL_CLASSES = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall", 
        "medium": "RFDETRMedium",
        "large": "RFDETRLarge",
    }
    
    def __init__(
        self,
        model_size: str = "nano",
        checkpoint_path: Optional[str] = None,
        confidence: float = 0.5,
        device: Optional[str] = None,
        use_colregs_classes: bool = True,
    ):
        """
        Initialize the maritime RF-DETR detector.
        
        Args:
            model_size: Model variant - "nano", "small", "medium", or "large"
            checkpoint_path: Path to custom checkpoint (.pt file)
                           If None, uses pretrained COCO weights
            confidence: Detection confidence threshold [0, 1]
            device: Computation device - "cuda", "cpu", or None for auto
            use_colregs_classes: If True, map detections to COLREGS classes
        
        INITIALIZATION PROCESS:
        ----------------------
        1. Determine device (prefer CUDA on Jetson)
        2. Load RF-DETR model variant
        3. Load weights (pretrained or custom)
        4. Set up class name mapping
        
        Note: First initialization may be slow as model weights download.
        """
        self.model_size = model_size.lower()
        self.confidence_threshold = confidence
        self.checkpoint_path = checkpoint_path
        self.use_colregs_classes = use_colregs_classes
        self.model = None
        self._device = device
        
        # Set up class names
        if use_colregs_classes:
            self.class_names = list(COLREGS_CLASSES.keys())
        else:
            # Will be populated from model
            self.class_names = []
        
        # Validate model size
        if self.model_size not in self.MODEL_CLASSES:
            valid = list(self.MODEL_CLASSES.keys())
            raise ValueError(f"Invalid model_size '{model_size}'. Valid options: {valid}")
        
        logger.info(f"Initializing RF-DETR {self.model_size} detector")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Confidence threshold: {confidence}")
        
        self._load_model()
    
    @property
    def device(self) -> str:
        """Get the computation device."""
        if self._device is not None:
            return self._device
        
        # Auto-detect: prefer CUDA on Jetson
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
    
    def _load_model(self):
        """
        Load the RF-DETR model.
        
        LOADING PRIORITY:
        -----------------
        1. Custom checkpoint if provided
        2. Pretrained COCO weights (downloaded on first use)
        
        The model is moved to the target device after loading.
        """
        try:
            from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge
            
            # Get the appropriate model class
            model_classes = {
                "nano": RFDETRNano,
                "small": RFDETRSmall,
                "medium": RFDETRMedium,
                "large": RFDETRLarge,
            }
            
            ModelClass = model_classes[self.model_size]
            
            # Initialize model
            if self.checkpoint_path:
                # Load custom trained model
                logger.info(f"Loading checkpoint from: {self.checkpoint_path}")
                self.model = ModelClass(pretrained=False)
                
                # Load weights
                import torch
                state_dict = torch.load(self.checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
            else:
                # Load pretrained COCO model
                logger.info("Loading pretrained COCO weights")
                self.model = ModelClass()
            
            # Move to device
            if self.device == "cuda":
                self.model = self.model.cuda()
            
            logger.info(f"Model loaded successfully on {self.device}")
            
        except ImportError:
            logger.warning("rfdetr package not installed. Install with: pip install rfdetr")
            logger.warning("Detector will operate in stub mode (no actual detections)")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        confidence: Optional[float] = None,
    ) -> List[DetectedVessel]:
        """
        Run detection on an image.
        
        Args:
            image: Input image - file path, numpy array (HWC, BGR or RGB),
                   or PIL Image
            confidence: Override confidence threshold for this detection
        
        Returns:
            List of DetectedVessel objects with COLREGS attributes
        
        DETECTION PIPELINE:
        -------------------
        1. Load/convert image to expected format
        2. Run RF-DETR inference
        3. Filter by confidence threshold
        4. Convert to DetectedVessel with COLREGS priority
        
        Example:
            detections = detector.detect("harbor.jpg")
            for det in detections:
                print(f"{det.class_name} ({det.colregs_priority}): {det.confidence:.2f}")
        """
        conf_threshold = confidence if confidence is not None else self.confidence_threshold
        
        # Load image
        img, img_size = self._load_image(image)
        
        if self.model is None:
            logger.warning("Model not loaded, returning empty detections")
            return []
        
        try:
            # Run inference
            # RF-DETR expects PIL Image or path
            detections_raw = self.model.predict(img, threshold=conf_threshold)
            
            # Parse results
            detections = self._parse_detections(detections_raw, img_size)
            
            logger.debug(f"Detected {len(detections)} objects")
            return detections
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []
    
    def _load_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
    ) -> Tuple[Image.Image, Tuple[int, int]]:
        """
        Load and prepare image for detection.
        
        Args:
            image: Input in various formats
            
        Returns:
            Tuple of (PIL Image, (width, height))
        """
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            # Assume BGR if 3 channels (OpenCV format)
            if len(image.shape) == 3 and image.shape[2] == 3:
                import cv2
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return img, (img.width, img.height)
    
    def _parse_detections(
        self,
        detections_raw,
        img_size: Tuple[int, int],
    ) -> List[DetectedVessel]:
        """
        Parse RF-DETR output into DetectedVessel objects.
        
        RF-DETR returns a supervision.Detections object with:
        - xyxy: Bounding boxes in (x1, y1, x2, y2) format
        - confidence: Detection confidence scores
        - class_id: Class indices
        
        Args:
            detections_raw: Raw output from model.predict()
            img_size: Image dimensions (width, height)
            
        Returns:
            List of DetectedVessel objects
        """
        width, height = img_size
        results = []
        
        # RF-DETR uses supervision for output
        # Access the underlying data
        try:
            boxes = detections_raw.xyxy
            confidences = detections_raw.confidence
            class_ids = detections_raw.class_id
        except AttributeError:
            # Handle different output formats
            logger.warning("Unexpected detection format")
            return []
        
        for i in range(len(boxes)):
            box = boxes[i]
            conf = confidences[i] if confidences is not None else 1.0
            class_id = class_ids[i] if class_ids is not None else 0
            
            # Get class name
            if self.use_colregs_classes and class_id < len(self.class_names):
                class_name = self.class_names[class_id]
            else:
                class_name = COCO_CLASSES.get(int(class_id), f"class_{class_id}")
            
            # Normalize bbox
            x1, y1, x2, y2 = box
            bbox_norm = (x1/width, y1/height, x2/width, y2/height)
            
            # Create DetectedVessel with COLREGS priority
            detection = DetectedVessel(
                class_id=int(class_id),
                class_name=class_name,
                confidence=float(conf),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                bbox_normalized=bbox_norm,
                colregs_priority=get_colregs_priority(class_name),
            )
            
            results.append(detection)
        
        # Sort by COLREGS priority (highest priority first)
        results.sort(key=lambda d: (d.colregs_priority, -d.confidence))
        
        return results
    
    def detect_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        confidence: Optional[float] = None,
    ) -> List[List[DetectedVessel]]:
        """
        Run detection on multiple images.
        
        Args:
            images: List of input images
            confidence: Override confidence threshold
            
        Returns:
            List of detection lists, one per image
            
        Example:
            frames = ["frame001.jpg", "frame002.jpg", "frame003.jpg"]
            all_detections = detector.detect_batch(frames)
            for i, dets in enumerate(all_detections):
                print(f"Frame {i}: {len(dets)} detections")
        """
        return [self.detect(img, confidence) for img in images]
    
    def annotate(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        detections: Optional[List[DetectedVessel]] = None,
        confidence: Optional[float] = None,
    ) -> np.ndarray:
        """
        Draw detection boxes on an image.
        
        Args:
            image: Input image
            detections: Pre-computed detections (runs detect() if None)
            confidence: Confidence threshold if running detection
            
        Returns:
            Annotated image as numpy array (RGB format)
            
        ANNOTATION STYLE:
        -----------------
        - Box color based on COLREGS priority:
          - Priority 1-2 (restricted): Red
          - Priority 3 (power): Orange  
          - Priority 4 (small): Yellow
          - Priority 5 (buoys): Blue
          - Priority 6 (other): Gray
        - Label shows: class_name (confidence%)
        """
        # Load image
        img_pil, _ = self._load_image(image)
        img_np = np.array(img_pil)
        
        # Run detection if needed
        if detections is None:
            detections = self.detect(image, confidence)
        
        if not detections:
            return img_np
        
        # Draw annotations
        try:
            import cv2
            
            # Priority color map (BGR format for cv2)
            priority_colors = {
                1: (0, 0, 255),    # Red - highest priority
                2: (0, 0, 255),    # Red
                3: (0, 165, 255),  # Orange
                4: (0, 255, 255),  # Yellow
                5: (255, 0, 0),    # Blue - buoys
                6: (128, 128, 128), # Gray - unknown
            }
            
            # Convert to BGR for cv2
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            
            for det in detections:
                x1, y1, x2, y2 = [int(v) for v in det.bbox]
                color = priority_colors.get(det.colregs_priority, (128, 128, 128))
                
                # Draw box
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = f"{det.class_name} ({det.confidence:.0%})"
                font_scale = 0.5
                font_thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
                )
                
                # Label background
                cv2.rectangle(
                    img_bgr,
                    (x1, y1 - text_h - 8),
                    (x1 + text_w + 4, y1),
                    color,
                    -1
                )
                
                # Label text
                cv2.putText(
                    img_bgr,
                    label,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    font_thickness,
                )
            
            # Convert back to RGB
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
        except ImportError:
            logger.warning("OpenCV not available for annotation")
            return img_np
    
    def save_annotated(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        output_path: Union[str, Path],
        detections: Optional[List[DetectedVessel]] = None,
    ) -> Path:
        """
        Save annotated image to file.
        
        Args:
            image: Input image
            output_path: Path to save annotated image
            detections: Pre-computed detections (runs detect() if None)
            
        Returns:
            Path to saved image
        """
        annotated = self.annotate(image, detections)
        output_path = Path(output_path)
        
        img_pil = Image.fromarray(annotated)
        img_pil.save(output_path)
        
        logger.info(f"Saved annotated image to: {output_path}")
        return output_path
    
    def get_priority_detections(
        self,
        detections: List[DetectedVessel],
        max_priority: int = 3,
    ) -> List[DetectedVessel]:
        """
        Filter detections to only high-priority objects.
        
        Useful for focusing on vessels that require COLREGS action.
        
        Args:
            detections: List of detections to filter
            max_priority: Include priorities <= this value
                         (lower number = higher priority)
        
        Returns:
            Filtered list of high-priority detections
        
        Example:
            all_dets = detector.detect(image)
            # Get only vessels, not buoys or debris
            vessels = detector.get_priority_detections(all_dets, max_priority=4)
        """
        return [d for d in detections if d.colregs_priority <= max_priority]
    
    def __repr__(self) -> str:
        return (
            f"MaritimeRFDETR(model={self.model_size}, "
            f"device={self.device}, "
            f"conf={self.confidence_threshold})"
        )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def benchmark_detector(
    detector: MaritimeRFDETR,
    image: Union[str, Path],
    num_iterations: int = 100,
    warmup: int = 10,
) -> dict:
    """
    Benchmark detector inference speed.
    
    Useful for evaluating performance on Jetson devices.
    
    Args:
        detector: MaritimeRFDETR instance
        image: Test image path
        num_iterations: Number of timed iterations
        warmup: Warmup iterations (not timed)
        
    Returns:
        Dict with timing statistics: mean, std, min, max (in ms)
    
    Example:
        detector = MaritimeRFDETR(model_size="nano")
        stats = benchmark_detector(detector, "test_image.jpg")
        print(f"Average inference: {stats['mean']:.1f} ms")
    """
    import time
    
    # Warmup
    for _ in range(warmup):
        detector.detect(image)
    
    # Timed runs
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        detector.detect(image)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms
    
    times = np.array(times)
    return {
        "mean": float(np.mean(times)),
        "std": float(np.std(times)),
        "min": float(np.min(times)),
        "max": float(np.max(times)),
        "iterations": num_iterations,
    }


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    """
    Simple CLI for testing detector.
    
    Usage:
        python detector.py image.jpg
        python detector.py image.jpg --model small --conf 0.4
        python detector.py image.jpg --benchmark
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="RF-DETR Maritime Detector")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("--model", default="nano", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output", help="Output path for annotated image")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--checkpoint", help="Custom model checkpoint")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    # Initialize detector
    detector = MaritimeRFDETR(
        model_size=args.model,
        confidence=args.conf,
        checkpoint_path=args.checkpoint,
    )
    
    if args.benchmark:
        print(f"\nBenchmarking {args.model} model...")
        stats = benchmark_detector(detector, args.image)
        print(f"  Mean: {stats['mean']:.2f} ms")
        print(f"  Std:  {stats['std']:.2f} ms")
        print(f"  Min:  {stats['min']:.2f} ms")
        print(f"  Max:  {stats['max']:.2f} ms")
    else:
        # Run detection
        detections = detector.detect(args.image)
        
        print(f"\nDetected {len(detections)} objects:")
        for det in detections:
            print(f"  [{det.colregs_priority}] {det.class_name}: {det.confidence:.2%}")
        
        # Save annotated image if output specified
        if args.output:
            detector.save_annotated(args.image, args.output, detections)
