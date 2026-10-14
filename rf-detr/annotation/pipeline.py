"""
VLM Annotation Pipeline for RF-DETR Training

This module provides the complete pipeline for:
1. Processing images through Gemini VLM
2. Converting detections to COCO format
3. Generating visualization with bounding boxes
4. Saving annotations for RF-DETR training

Output Format:
    COCO JSON format with the following structure:
    {
        "images": [...],
        "categories": [...],
        "annotations": [...]
    }

Usage:
    from annotation.pipeline import AnnotationPipeline
    
    pipeline = AnnotationPipeline(
        input_dir="path/to/images",
        output_dir="path/to/output"
    )
    pipeline.run()
"""

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from .vessel import Vessel, VesselType, get_category_id

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    genai = None


# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Colors for visualization (one per priority level)
PRIORITY_COLORS = {
    1: "#FF0000",  # Red - restricted/cannot maneuver
    2: "#FF8C00",  # Orange - limited maneuverability
    3: "#0000FF",  # Blue - power-driven
    4: "#00FF00",  # Green - small craft
    5: "#FFFF00",  # Yellow - nav aids
    6: "#808080",  # Gray - unknown
}


@dataclass
class AnnotationStats:
    """Statistics from annotation run."""
    total_images: int = 0
    processed_images: int = 0
    failed_images: int = 0
    total_detections: int = 0
    detections_per_class: dict = field(default_factory=dict)
    processing_time_seconds: float = 0.0


def get_coco_categories() -> list[dict]:
    """
    Get COCO categories matching colregs_classes.yaml.
    
    Returns:
        List of category dictionaries with id, name, supercategory
    """
    categories = [
        {"id": 1, "name": "vessel_restricted", "supercategory": "vessel_special"},
        {"id": 2, "name": "vessel_aground", "supercategory": "vessel_special"},
        {"id": 3, "name": "vessel_not_under_command", "supercategory": "vessel_special"},
        {"id": 4, "name": "vessel_constrained", "supercategory": "vessel_special"},
        {"id": 5, "name": "vessel_fishing", "supercategory": "vessel_working"},
        {"id": 6, "name": "vessel_trawling", "supercategory": "vessel_working"},
        {"id": 7, "name": "vessel_sailing", "supercategory": "vessel"},
        {"id": 8, "name": "vessel_power_driven", "supercategory": "vessel"},
        {"id": 9, "name": "vessel_towing", "supercategory": "vessel_working"},
        {"id": 10, "name": "vessel_pushing", "supercategory": "vessel_working"},
        {"id": 11, "name": "pilot_vessel", "supercategory": "vessel_special"},
        {"id": 12, "name": "seaplane", "supercategory": "vessel"},
        {"id": 13, "name": "kayak_canoe", "supercategory": "small_craft"},
        {"id": 14, "name": "personal_watercraft", "supercategory": "small_craft"},
        {"id": 15, "name": "buoy", "supercategory": "navigation_aid"},
        {"id": 16, "name": "floating_object", "supercategory": "obstacle"},
        {"id": 17, "name": "vessel_unknown", "supercategory": "vessel"},
        {"id": 18, "name": "non_vessel_object", "supercategory": "other"},
    ]
    return categories


def convert_bbox_to_coco(
    vessel: Vessel, 
    image_width: int, 
    image_height: int
) -> tuple[float, float, float, float]:
    """
    Convert normalized bounding box to COCO format.
    
    Gemini returns: [ymin, xmin, ymax, xmax] normalized to 0-1000
    COCO expects: [x, y, width, height] in pixels
    
    Args:
        vessel: Vessel with normalized bounding box
        image_width: Image width in pixels
        image_height: Image height in pixels
        
    Returns:
        Tuple of (x, y, width, height) in pixels
    """
    ymin, xmin, ymax, xmax = vessel.bounding_box
    
    # Convert from 0-1000 to pixel coordinates
    x = (xmin / 1000) * image_width
    y = (ymin / 1000) * image_height
    w = ((xmax - xmin) / 1000) * image_width
    h = ((ymax - ymin) / 1000) * image_height
    
    return (x, y, w, h)


def vessel_to_coco_annotation(
    vessel: Vessel,
    annotation_id: int,
    image_id: int,
    image_width: int,
    image_height: int,
) -> dict:
    """
    Convert a Vessel detection to COCO annotation format.
    
    Args:
        vessel: Detected vessel
        annotation_id: Unique annotation ID
        image_id: Image ID this annotation belongs to
        image_width: Image width in pixels
        image_height: Image height in pixels
        
    Returns:
        COCO-format annotation dictionary
    """
    x, y, w, h = convert_bbox_to_coco(vessel, image_width, image_height)
    
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": get_category_id(vessel.vessel_type),
        "bbox": [x, y, w, h],
        "area": w * h,
        "iscrowd": 0,
        "attributes": {
            "underway": vessel.underway,
            "relative_bearing": vessel.relative_bearing_degrees,
            "relative_motion": vessel.relative_motion.value,
            "description": vessel.description,
            "confidence": vessel.confidence,
        }
    }


class AnnotationPipeline:
    """
    Complete VLM annotation pipeline for RF-DETR training data.
    
    This pipeline:
    1. Discovers images in input directory
    2. Sends each image to Gemini for vessel detection
    3. Converts detections to COCO format
    4. Optionally generates visualization images
    5. Saves complete COCO dataset
    
    Example:
        >>> pipeline = AnnotationPipeline(
        ...     input_dir="raw_images/",
        ...     output_dir="annotated/",
        ...     api_key="your-gemini-key"
        ... )
        >>> stats = pipeline.run()
        >>> print(f"Processed {stats.processed_images} images")
    """
    
    def __init__(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash-lite",
        confidence_threshold: float = 0.8,
        visualize: bool = True,
        copy_images: bool = True,
    ):
        """
        Initialize annotation pipeline.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory for output (annotations + visualizations)
            api_key: Gemini API key (or set GEMINI_API_KEY env var)
            model: Gemini model name
            confidence_threshold: Minimum confidence to include
            visualize: Whether to generate visualization images
            copy_images: Whether to copy original images to output
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.visualize = visualize
        self.copy_images = copy_images
        
        # API key from param or environment
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        
        # Will be initialized on run()
        self.client = None
        
    def _setup_output_dirs(self):
        """Create output directory structure."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "annotations").mkdir(exist_ok=True)
        
        if self.visualize:
            (self.output_dir / "visualizations").mkdir(exist_ok=True)
    
    def _discover_images(self) -> list[Path]:
        """Find all image files in input directory."""
        images = []
        for ext in IMAGE_EXTENSIONS:
            images.extend(self.input_dir.glob(f"*{ext}"))
            images.extend(self.input_dir.glob(f"*{ext.upper()}"))
        return sorted(images)
    
    def _analyze_image(self, image_path: Path) -> list[Vessel]:
        """Send image to Gemini for analysis."""
        from .vlm_analysis import analyze_image
        return analyze_image(
            self.client,
            image_path,
            model=self.model,
            confidence_threshold=self.confidence_threshold,
        )
    
    def _visualize_detections(
        self, 
        image_path: Path, 
        vessels: list[Vessel],
        output_path: Path,
    ):
        """Draw bounding boxes on image and save."""
        image = Image.open(image_path)
        draw = ImageDraw.Draw(image)
        width, height = image.size
        
        for vessel in vessels:
            ymin, xmin, ymax, xmax = vessel.bounding_box
            
            # Convert to pixels
            x1 = (xmin / 1000) * width
            y1 = (ymin / 1000) * height
            x2 = (xmax / 1000) * width
            y2 = (ymax / 1000) * height
            
            # Get color based on category (simplified priority mapping)
            cat_id = get_category_id(vessel.vessel_type)
            if cat_id <= 3:
                color = PRIORITY_COLORS[1]
            elif cat_id <= 7:
                color = PRIORITY_COLORS[2]
            elif cat_id <= 12:
                color = PRIORITY_COLORS[3]
            elif cat_id <= 14:
                color = PRIORITY_COLORS[4]
            elif cat_id <= 16:
                color = PRIORITY_COLORS[5]
            else:
                color = PRIORITY_COLORS[6]
            
            # Draw rectangle
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Draw label
            label = vessel.vessel_type.value[:20]  # Truncate long names
            draw.text((x1, y1 - 15), label, fill=color)
        
        image.save(output_path)
        image.close()
    
    def run(self) -> AnnotationStats:
        """
        Run the complete annotation pipeline.
        
        Returns:
            AnnotationStats with processing results
        """
        import time
        start_time = time.time()
        
        if not GENAI_AVAILABLE:
            raise ImportError(
                "google-genai not installed. Run: pip install google-genai"
            )
        
        if not self.api_key:
            raise ValueError(
                "No Gemini API key. Set GEMINI_API_KEY or pass api_key parameter."
            )
        
        # Initialize client
        self.client = genai.Client(api_key=self.api_key)
        
        # Setup directories
        self._setup_output_dirs()
        
        # Discover images
        image_paths = self._discover_images()
        
        stats = AnnotationStats(total_images=len(image_paths))
        
        if not image_paths:
            print(f"No images found in {self.input_dir}")
            return stats
        
        print(f"Found {len(image_paths)} images in {self.input_dir}")
        print(f"Output directory: {self.output_dir}")
        print("-" * 50)
        
        # COCO dataset structure
        coco_images = []
        coco_annotations = []
        annotation_id = 1
        
        # Process each image
        for idx, image_path in enumerate(image_paths, start=1):
            print(f"[{idx}/{len(image_paths)}] {image_path.name}...", end=" ")
            
            try:
                # Get image dimensions
                with Image.open(image_path) as img:
                    width, height = img.size
                
                # Analyze with VLM
                vessels = self._analyze_image(image_path)
                
                # Add to COCO images
                coco_images.append({
                    "id": idx,
                    "file_name": image_path.name,
                    "width": width,
                    "height": height,
                })
                
                # Convert vessels to COCO annotations
                for vessel in vessels:
                    coco_annotations.append(vessel_to_coco_annotation(
                        vessel=vessel,
                        annotation_id=annotation_id,
                        image_id=idx,
                        image_width=width,
                        image_height=height,
                    ))
                    annotation_id += 1
                    
                    # Update stats
                    class_name = vessel.vessel_type.name
                    stats.detections_per_class[class_name] = \
                        stats.detections_per_class.get(class_name, 0) + 1
                
                stats.total_detections += len(vessels)
                stats.processed_images += 1
                
                print(f"{len(vessels)} detections")
                
                # Copy original image
                if self.copy_images:
                    shutil.copy(
                        image_path, 
                        self.output_dir / "images" / image_path.name
                    )
                
                # Generate visualization
                if self.visualize and vessels:
                    self._visualize_detections(
                        image_path,
                        vessels,
                        self.output_dir / "visualizations" / f"viz_{image_path.name}",
                    )
                
            except Exception as e:
                print(f"FAILED: {e}")
                stats.failed_images += 1
        
        # Save COCO annotations
        coco_dataset = {
            "info": {
                "description": "RF-DETR Maritime Dataset (VLM Annotated)",
                "date_created": datetime.now().isoformat(),
                "version": "1.0",
            },
            "licenses": [],
            "images": coco_images,
            "categories": get_coco_categories(),
            "annotations": coco_annotations,
        }
        
        annotations_path = self.output_dir / "annotations" / "instances.json"
        with open(annotations_path, "w") as f:
            json.dump(coco_dataset, f, indent=2)
        
        stats.processing_time_seconds = time.time() - start_time
        
        # Print summary
        print("-" * 50)
        print(f"Completed in {stats.processing_time_seconds:.1f}s")
        print(f"Processed: {stats.processed_images}/{stats.total_images}")
        print(f"Failed: {stats.failed_images}")
        print(f"Total detections: {stats.total_detections}")
        print(f"Annotations saved to: {annotations_path}")
        
        return stats


def run_annotation(
    input_dir: str,
    output_dir: str,
    api_key: Optional[str] = None,
    visualize: bool = True,
) -> AnnotationStats:
    """
    Convenience function to run annotation pipeline.
    
    Args:
        input_dir: Directory with input images
        output_dir: Directory for output
        api_key: Gemini API key (or use GEMINI_API_KEY env var)
        visualize: Whether to generate visualization images
        
    Returns:
        AnnotationStats with results
        
    Example:
        >>> stats = run_annotation("images/", "output/")
    """
    pipeline = AnnotationPipeline(
        input_dir=input_dir,
        output_dir=output_dir,
        api_key=api_key,
        visualize=visualize,
    )
    return pipeline.run()
