#!/usr/bin/env python3
"""
================================================================================
COCO ANNOTATOR FOR RF-DETR
================================================================================

Annotation tools for creating COCO format datasets with optional LLM assistance.

ANNOTATION WORKFLOW:
-------------------
1. AUTOMATED: Run RF-DETR on images → Generate initial COCO annotations
2. LLM-ENHANCED: Send detections to Gemini → Get rich descriptions
3. REVIEW: Human review and correction of annotations
4. EXPORT: Save final COCO JSON for training

LLM INTEGRATION (GEMINI):
------------------------
The Gemini API can enhance annotations with:
- COLREGS vessel classification verification
- Distance estimation (close/medium/far)
- Threat level assessment
- Rule applicability notes

This creates a richer dataset that helps the model learn
context beyond just bounding boxes.

USAGE EXAMPLE:
--------------
    from annotation import COCOAnnotator, annotate_with_llm
    
    # Create annotator
    annotator = COCOAnnotator(
        images_dir="data/images",
        output_path="data/annotations.json",
    )
    
    # Auto-annotate with RF-DETR
    annotator.auto_annotate(confidence=0.3)  # Lower conf for more candidates
    
    # Enhance with LLM descriptions
    annotator.enhance_with_llm(api_key=GEMINI_API_KEY)
    
    # Save dataset
    annotator.save()

================================================================================
"""

from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from datetime import datetime
import json
import logging
from dataclasses import dataclass, field
from PIL import Image
import base64

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.coco_utils import COCODataset, COCOAnnotation

logger = logging.getLogger(__name__)

# ============================================================================
# COLREGS CLASSES FOR ANNOTATION
# ============================================================================

# Categories with supercategory groupings for COCO format
COLREGS_CATEGORIES = [
    # Vessels - restricted/special (priority 1-2)
    {"id": 1, "name": "vessel_restricted", "supercategory": "vessel_special"},
    {"id": 2, "name": "vessel_aground", "supercategory": "vessel_special"},
    {"id": 3, "name": "vessel_sailing", "supercategory": "vessel_sailing"},
    {"id": 4, "name": "vessel_fishing", "supercategory": "vessel_sailing"},
    {"id": 5, "name": "vessel_towing", "supercategory": "vessel_special"},
    
    # Vessels - power driven (priority 3)
    {"id": 6, "name": "vessel_motor", "supercategory": "vessel_power"},
    {"id": 7, "name": "vessel_cargo", "supercategory": "vessel_power"},
    {"id": 8, "name": "vessel_tanker", "supercategory": "vessel_power"},
    {"id": 9, "name": "vessel_passenger", "supercategory": "vessel_power"},
    
    # Small craft (priority 4)
    {"id": 10, "name": "vessel_small", "supercategory": "vessel_small"},
    {"id": 11, "name": "vessel_kayak", "supercategory": "vessel_small"},
    {"id": 12, "name": "vessel_jetski", "supercategory": "vessel_small"},
    
    # Navigation aids (priority 5)
    {"id": 13, "name": "buoy_red", "supercategory": "navigation_aid"},
    {"id": 14, "name": "buoy_green", "supercategory": "navigation_aid"},
    {"id": 15, "name": "buoy_yellow", "supercategory": "navigation_aid"},
    {"id": 16, "name": "buoy_cardinal", "supercategory": "navigation_aid"},
    
    # Other (priority 6)
    {"id": 17, "name": "debris", "supercategory": "hazard"},
    {"id": 18, "name": "unknown", "supercategory": "unknown"},
]


# ============================================================================
# COCO ANNOTATOR CLASS
# ============================================================================

class COCOAnnotator:
    """
    Interactive COCO annotator for maritime datasets.
    
    Combines automated detection with optional LLM enhancement
    for creating high-quality training datasets.
    
    WORKFLOW:
    ---------
    1. Initialize with images directory
    2. Run auto_annotate() to get initial detections
    3. Optionally run enhance_with_llm() for rich descriptions
    4. Review/correct annotations
    5. Save COCO JSON
    
    Attributes:
        images_dir: Path to images directory
        dataset: COCODataset object being built
        output_path: Where to save annotations
        processed_images: Set of processed image filenames
    """
    
    def __init__(
        self,
        images_dir: Union[str, Path],
        output_path: Union[str, Path] = "annotations.json",
        description: str = "Maritime COLREGS Dataset",
    ):
        """
        Initialize the annotator.
        
        Args:
            images_dir: Directory containing images to annotate
            output_path: Output path for COCO JSON
            description: Dataset description
        """
        self.images_dir = Path(images_dir)
        self.output_path = Path(output_path)
        
        # Initialize dataset
        self.dataset = COCODataset(description=description)
        
        # Add COLREGS categories
        for cat in COLREGS_CATEGORIES:
            self.dataset.add_category(
                name=cat["name"],
                supercategory=cat["supercategory"],
                category_id=cat["id"],
            )
        
        self.processed_images: set = set()
        
        logger.info(f"Initialized COCO Annotator")
        logger.info(f"  Images: {self.images_dir}")
        logger.info(f"  Output: {self.output_path}")
        logger.info(f"  Categories: {len(COLREGS_CATEGORIES)}")
    
    def auto_annotate(
        self,
        confidence: float = 0.3,
        model_size: str = "nano",
    ) -> Dict[str, Any]:
        """
        Automatically annotate all images using RF-DETR.
        
        Uses a lower confidence threshold to capture more candidates
        for human review.
        
        Args:
            confidence: Detection confidence threshold
            model_size: RF-DETR model size to use
            
        Returns:
            Summary of annotations created
        """
        from detection.detector import MaritimeRFDETR
        
        logger.info(f"Auto-annotating with RF-DETR {model_size}...")
        
        # Initialize detector
        detector = MaritimeRFDETR(
            model_size=model_size,
            confidence=confidence,
        )
        
        # Find all images
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_files = [
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in image_extensions
        ]
        
        total_annotations = 0
        
        for img_path in image_files:
            if img_path.name in self.processed_images:
                continue
            
            try:
                # Get image dimensions
                with Image.open(img_path) as img:
                    width, height = img.size
                
                # Add image to dataset
                image_id = self.dataset.add_image(
                    file_name=img_path.name,
                    width=width,
                    height=height,
                )
                
                # Run detection
                detections = detector.detect(str(img_path))
                
                # Add annotations
                for det in detections:
                    # Convert from xyxy to xywh
                    x1, y1, x2, y2 = det.bbox
                    bbox = [x1, y1, x2 - x1, y2 - y1]
                    
                    self.dataset.add_annotation(
                        image_id=image_id,
                        category_name=det.class_name,
                        bbox=bbox,
                    )
                    total_annotations += 1
                
                self.processed_images.add(img_path.name)
                logger.debug(f"  {img_path.name}: {len(detections)} detections")
                
            except Exception as e:
                logger.warning(f"Failed to process {img_path.name}: {e}")
        
        logger.info(f"Auto-annotation complete:")
        logger.info(f"  Images: {len(self.processed_images)}")
        logger.info(f"  Annotations: {total_annotations}")
        
        return {
            "images_processed": len(self.processed_images),
            "annotations_created": total_annotations,
        }
    
    def enhance_with_llm(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash-lite",
    ) -> Dict[str, Any]:
        """
        Enhance annotations with LLM-generated descriptions.
        
        Sends each annotated image to Gemini for rich descriptions
        including COLREGS-relevant context.
        
        Args:
            api_key: Gemini API key (uses GEMINI_API_KEY env var if None)
            model: Gemini model to use
            
        Returns:
            Summary of enhancements made
        """
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        
        if not api_key:
            logger.warning("No Gemini API key provided. Skipping LLM enhancement.")
            return {"status": "skipped", "reason": "no_api_key"}
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            llm = genai.GenerativeModel(model)
        except ImportError:
            logger.warning("google-generativeai not installed. Run: pip install google-generativeai")
            return {"status": "skipped", "reason": "missing_package"}
        
        enhanced_count = 0
        
        for img in self.dataset.images:
            img_path = self.images_dir / img.file_name
            
            if not img_path.exists():
                continue
            
            # Get annotations for this image
            image_annotations = [
                ann for ann in self.dataset.annotations
                if ann.image_id == img.id
            ]
            
            if not image_annotations:
                continue
            
            try:
                # Send to LLM for enhancement
                enhanced = self._enhance_single_image(
                    llm, img_path, image_annotations
                )
                
                # Update annotation attributes
                for ann, enhancement in zip(image_annotations, enhanced):
                    ann.attributes.update(enhancement)
                    enhanced_count += 1
                    
            except Exception as e:
                logger.warning(f"LLM enhancement failed for {img.file_name}: {e}")
        
        logger.info(f"LLM enhancement complete: {enhanced_count} annotations enhanced")
        
        return {
            "status": "success",
            "annotations_enhanced": enhanced_count,
        }
    
    def _enhance_single_image(
        self,
        llm,
        image_path: Path,
        annotations: List[COCOAnnotation],
    ) -> List[Dict[str, Any]]:
        """
        Send single image to LLM for annotation enhancement.
        
        PROMPT DESIGN:
        -------------
        The prompt asks the LLM to analyze each detected object and provide:
        1. Verification of vessel type
        2. Estimated relative distance
        3. Threat level for navigation
        4. Applicable COLREGS rules
        """
        # Read and encode image
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        
        # Build prompt with annotation info
        prompt = f"""Analyze this maritime image with {len(annotations)} detected objects.

For each detection below, provide:
1. vessel_type_verified: Confirm or correct the vessel classification
2. distance_estimate: "close" (<100m), "medium" (100-500m), or "far" (>500m)
3. threat_level: 0.0-1.0 (0=safe, 1=immediate collision risk)
4. colregs_notes: Any relevant COLREGS rules that apply

Detections:
"""
        for i, ann in enumerate(annotations):
            # Find category name
            cat_name = "unknown"
            for cat in self.dataset.categories:
                if cat.id == ann.category_id:
                    cat_name = cat.name
                    break
            
            prompt += f"\n{i+1}. {cat_name} at bbox {ann.bbox}"
        
        prompt += """

Respond in JSON format:
{
    "detections": [
        {
            "vessel_type_verified": "vessel_motor",
            "distance_estimate": "medium",
            "threat_level": 0.3,
            "colregs_notes": "Power-driven vessel, Rule 15 crossing applies"
        },
        ...
    ]
}
"""
        
        # Call LLM
        response = llm.generate_content([
            {"mime_type": "image/jpeg", "data": image_data},
            prompt
        ])
        
        # Parse response
        try:
            # Extract JSON from response
            text = response.text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            
            data = json.loads(text)
            return data.get("detections", [{}] * len(annotations))
        except (json.JSONDecodeError, IndexError):
            logger.warning(f"Failed to parse LLM response for {image_path.name}")
            return [{}] * len(annotations)
    
    def save(self, path: Optional[Union[str, Path]] = None):
        """Save the dataset to COCO JSON format."""
        output = Path(path) if path else self.output_path
        self.dataset.save(output)
    
    def load(self, path: Union[str, Path]):
        """Load existing annotations from COCO JSON."""
        self.dataset = COCODataset.load(path)
        
        # Update processed images set
        for img in self.dataset.images:
            self.processed_images.add(img.file_name)
        
        logger.info(f"Loaded {len(self.dataset.images)} images, "
                   f"{len(self.dataset.annotations)} annotations")
    
    def statistics(self) -> Dict[str, Any]:
        """Get annotation statistics."""
        return self.dataset.statistics()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def auto_annotate_with_rfdetr(
    images_dir: Union[str, Path],
    output_path: Union[str, Path],
    confidence: float = 0.3,
    model_size: str = "nano",
) -> COCODataset:
    """
    Convenience function to auto-annotate a directory of images.
    
    Args:
        images_dir: Directory containing images
        output_path: Output COCO JSON path
        confidence: Detection confidence threshold
        model_size: RF-DETR model size
        
    Returns:
        COCODataset with annotations
        
    Example:
        dataset = auto_annotate_with_rfdetr(
            "raw_images/",
            "annotations.json",
            confidence=0.3
        )
        print(f"Created {len(dataset.annotations)} annotations")
    """
    annotator = COCOAnnotator(images_dir, output_path)
    annotator.auto_annotate(confidence=confidence, model_size=model_size)
    annotator.save()
    return annotator.dataset


def annotate_with_llm(
    images_dir: Union[str, Path],
    output_path: Union[str, Path],
    api_key: Optional[str] = None,
    confidence: float = 0.3,
) -> COCODataset:
    """
    Full pipeline: auto-annotate + LLM enhancement.
    
    Args:
        images_dir: Directory containing images
        output_path: Output COCO JSON path
        api_key: Gemini API key
        confidence: Detection confidence threshold
        
    Returns:
        COCODataset with enhanced annotations
    """
    annotator = COCOAnnotator(images_dir, output_path)
    annotator.auto_annotate(confidence=confidence)
    annotator.enhance_with_llm(api_key=api_key)
    annotator.save()
    return annotator.dataset


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    """
    Annotation CLI.
    
    Usage:
        # Auto-annotate images
        python annotator.py auto --images data/images --output annotations.json
        
        # Auto-annotate with LLM enhancement
        python annotator.py full --images data/images --output annotations.json
        
        # Statistics on existing dataset
        python annotator.py stats --annotations annotations.json
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="COCO Annotator for RF-DETR")
    subparsers = parser.add_subparsers(dest="command")
    
    # Auto-annotate command
    auto_parser = subparsers.add_parser("auto", help="Auto-annotate with RF-DETR")
    auto_parser.add_argument("--images", required=True, help="Images directory")
    auto_parser.add_argument("--output", required=True, help="Output COCO JSON")
    auto_parser.add_argument("--confidence", type=float, default=0.3)
    auto_parser.add_argument("--model", default="nano")
    
    # Full pipeline command
    full_parser = subparsers.add_parser("full", help="Auto-annotate + LLM")
    full_parser.add_argument("--images", required=True, help="Images directory")
    full_parser.add_argument("--output", required=True, help="Output COCO JSON")
    full_parser.add_argument("--confidence", type=float, default=0.3)
    full_parser.add_argument("--api-key", help="Gemini API key")
    
    # Statistics command
    stats_parser = subparsers.add_parser("stats", help="Show dataset stats")
    stats_parser.add_argument("--annotations", required=True, help="COCO JSON path")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )
    
    if args.command == "auto":
        dataset = auto_annotate_with_rfdetr(
            args.images,
            args.output,
            confidence=args.confidence,
            model_size=args.model,
        )
        stats = dataset.statistics()
        print(f"\nDataset created:")
        print(f"  Images: {stats['num_images']}")
        print(f"  Annotations: {stats['num_annotations']}")
        
    elif args.command == "full":
        dataset = annotate_with_llm(
            args.images,
            args.output,
            api_key=args.api_key,
            confidence=args.confidence,
        )
        stats = dataset.statistics()
        print(f"\nDataset created with LLM enhancement:")
        print(f"  Images: {stats['num_images']}")
        print(f"  Annotations: {stats['num_annotations']}")
        
    elif args.command == "stats":
        dataset = COCODataset.load(args.annotations)
        stats = dataset.statistics()
        print(f"\nDataset Statistics:")
        print(f"  Images: {stats['num_images']}")
        print(f"  Annotations: {stats['num_annotations']}")
        print(f"  Categories: {stats['num_categories']}")
        print(f"  Annotations/Image: {stats['annotations_per_image']:.2f}")
        print(f"\n  Category counts:")
        for name, count in sorted(stats['category_counts'].items(), key=lambda x: -x[1]):
            print(f"    {name}: {count}")
    
    else:
        parser.print_help()
