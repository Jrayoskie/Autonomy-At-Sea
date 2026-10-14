"""
================================================================================
COCO DATASET UTILITIES
================================================================================

Utilities for working with COCO format datasets, including conversion from
YOLO format and validation.

COCO FORMAT REFERENCE:
---------------------
COCO JSON structure:

{
    "info": {
        "description": "Maritime Objects Dataset",
        "version": "1.0",
        "year": 2024
    },
    "images": [
        {
            "id": 1,
            "file_name": "image001.jpg",
            "width": 1920,
            "height": 1080
        }
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [100, 200, 50, 80],  # [x, y, width, height] from top-left!
            "area": 4000,
            "iscrowd": 0,
            "segmentation": []  # Optional polygon mask
        }
    ],
    "categories": [
        {
            "id": 1,
            "name": "vessel_motor",
            "supercategory": "vessel"
        }
    ]
}

KEY DIFFERENCES FROM YOLO:
--------------------------
| Aspect | COCO | YOLO |
|--------|------|------|
| Format | JSON (all images) | TXT (per image) |
| Bbox | [x, y, w, h] absolute | [cx, cy, w, h] normalized |
| Origin | Top-left | Center |
| IDs | Category ID (1-indexed) | Class index (0-indexed) |

================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Union, Any
from pathlib import Path
import json
import logging
from PIL import Image
import random

logger = logging.getLogger(__name__)


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class COCOImage:
    """Represents a single image in COCO format."""
    id: int
    file_name: str
    width: int
    height: int
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "file_name": self.file_name,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class COCOAnnotation:
    """
    Represents a single annotation in COCO format.
    
    BBOX FORMAT:
    -----------
    COCO uses [x, y, width, height] where (x, y) is the TOP-LEFT corner.
    This is different from YOLO which uses center coordinates.
    
    Attributes:
        id: Unique annotation ID
        image_id: ID of the image this annotation belongs to
        category_id: Category ID (1-indexed in COCO!)
        bbox: [x, y, width, height] in pixels
        area: Area of bounding box
        iscrowd: 0 for individual objects, 1 for crowd regions
        segmentation: Optional polygon segmentation
        attributes: Optional additional attributes (COLREGS info, etc.)
    """
    id: int
    image_id: int
    category_id: int
    bbox: List[float]  # [x, y, width, height]
    area: Optional[float] = None
    iscrowd: int = 0
    segmentation: List = field(default_factory=list)
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.area is None:
            self.area = self.bbox[2] * self.bbox[3]
    
    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "image_id": self.image_id,
            "category_id": self.category_id,
            "bbox": self.bbox,
            "area": self.area,
            "iscrowd": self.iscrowd,
        }
        if self.segmentation:
            d["segmentation"] = self.segmentation
        if self.attributes:
            d["attributes"] = self.attributes
        return d


@dataclass
class COCOCategory:
    """Represents a category in COCO format."""
    id: int
    name: str
    supercategory: str = ""
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "supercategory": self.supercategory,
        }


# ============================================================================
# COCO DATASET CLASS
# ============================================================================

class COCODataset:
    """
    Container class for COCO format dataset.
    
    Provides utilities for:
    - Loading and saving COCO JSON files
    - Adding images and annotations
    - Validation and statistics
    - Splitting into train/val sets
    
    USAGE:
    ------
        # Create new dataset
        dataset = COCODataset(
            description="Maritime Objects for COLREGS Navigation"
        )
        
        # Add categories
        dataset.add_category("vessel_motor", supercategory="vessel")
        dataset.add_category("buoy_red", supercategory="aid")
        
        # Add images and annotations
        dataset.add_image("harbor_001.jpg", width=1920, height=1080)
        dataset.add_annotation(
            image_id=1,
            category_name="vessel_motor", 
            bbox=[100, 200, 150, 80]
        )
        
        # Save
        dataset.save("annotations.json")
    """
    
    def __init__(
        self,
        description: str = "Maritime Objects Dataset",
        version: str = "1.0",
    ):
        self.info = {
            "description": description,
            "version": version,
            "year": 2024,
        }
        self.images: List[COCOImage] = []
        self.annotations: List[COCOAnnotation] = []
        self.categories: List[COCOCategory] = []
        
        # Index mappings for fast lookup
        self._image_id_counter = 0
        self._annotation_id_counter = 0
        self._category_name_to_id: Dict[str, int] = {}
        self._image_filename_to_id: Dict[str, int] = {}
    
    def add_category(
        self,
        name: str,
        supercategory: str = "",
        category_id: Optional[int] = None,
    ) -> int:
        """
        Add a category to the dataset.
        
        Args:
            name: Category name (e.g., "vessel_motor")
            supercategory: Parent category (e.g., "vessel")
            category_id: Explicit ID (auto-assigned if None)
            
        Returns:
            Assigned category ID
            
        Note: COCO category IDs typically start at 1, not 0.
        """
        if name in self._category_name_to_id:
            return self._category_name_to_id[name]
        
        if category_id is None:
            category_id = len(self.categories) + 1  # 1-indexed
        
        category = COCOCategory(
            id=category_id,
            name=name,
            supercategory=supercategory,
        )
        self.categories.append(category)
        self._category_name_to_id[name] = category_id
        
        return category_id
    
    def add_image(
        self,
        file_name: str,
        width: int,
        height: int,
        image_id: Optional[int] = None,
    ) -> int:
        """
        Add an image to the dataset.
        
        Args:
            file_name: Image filename (not full path)
            width: Image width in pixels
            height: Image height in pixels
            image_id: Explicit ID (auto-assigned if None)
            
        Returns:
            Assigned image ID
        """
        if file_name in self._image_filename_to_id:
            return self._image_filename_to_id[file_name]
        
        if image_id is None:
            self._image_id_counter += 1
            image_id = self._image_id_counter
        
        image = COCOImage(
            id=image_id,
            file_name=file_name,
            width=width,
            height=height,
        )
        self.images.append(image)
        self._image_filename_to_id[file_name] = image_id
        
        return image_id
    
    def add_annotation(
        self,
        image_id: int,
        category_name: str,
        bbox: List[float],
        segmentation: Optional[List] = None,
        iscrowd: int = 0,
        attributes: Optional[Dict] = None,
    ) -> int:
        """
        Add an annotation to the dataset.
        
        Args:
            image_id: ID of the image
            category_name: Category name (must exist)
            bbox: [x, y, width, height] from top-left corner
            segmentation: Optional polygon segmentation
            iscrowd: 0 for single object, 1 for crowd
            attributes: Optional extra attributes (COLREGS, etc.)
            
        Returns:
            Assigned annotation ID
            
        Raises:
            ValueError: If category doesn't exist
        """
        if category_name not in self._category_name_to_id:
            raise ValueError(f"Unknown category: {category_name}. Add it first.")
        
        self._annotation_id_counter += 1
        
        annotation = COCOAnnotation(
            id=self._annotation_id_counter,
            image_id=image_id,
            category_id=self._category_name_to_id[category_name],
            bbox=bbox,
            iscrowd=iscrowd,
            segmentation=segmentation or [],
            attributes=attributes or {},
        )
        self.annotations.append(annotation)
        
        return self._annotation_id_counter
    
    def get_category_id(self, name: str) -> Optional[int]:
        """Get category ID by name."""
        return self._category_name_to_id.get(name)
    
    def get_image_id(self, filename: str) -> Optional[int]:
        """Get image ID by filename."""
        return self._image_filename_to_id.get(filename)
    
    def to_dict(self) -> dict:
        """Convert dataset to COCO JSON format."""
        return {
            "info": self.info,
            "images": [img.to_dict() for img in self.images],
            "annotations": [ann.to_dict() for ann in self.annotations],
            "categories": [cat.to_dict() for cat in self.categories],
        }
    
    def save(self, path: Union[str, Path]):
        """Save dataset to JSON file."""
        path = Path(path)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved COCO dataset to {path}")
        logger.info(f"  Images: {len(self.images)}")
        logger.info(f"  Annotations: {len(self.annotations)}")
        logger.info(f"  Categories: {len(self.categories)}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "COCODataset":
        """Load dataset from JSON file."""
        with open(path) as f:
            data = json.load(f)
        
        dataset = cls(
            description=data.get("info", {}).get("description", ""),
            version=data.get("info", {}).get("version", "1.0"),
        )
        
        # Load categories first
        for cat in data.get("categories", []):
            dataset.add_category(
                name=cat["name"],
                supercategory=cat.get("supercategory", ""),
                category_id=cat["id"],
            )
        
        # Load images
        for img in data.get("images", []):
            dataset.add_image(
                file_name=img["file_name"],
                width=img["width"],
                height=img["height"],
                image_id=img["id"],
            )
        
        # Load annotations
        for ann in data.get("annotations", []):
            # Find category name
            cat_name = None
            for cat in dataset.categories:
                if cat.id == ann["category_id"]:
                    cat_name = cat.name
                    break
            
            if cat_name:
                dataset.add_annotation(
                    image_id=ann["image_id"],
                    category_name=cat_name,
                    bbox=ann["bbox"],
                    segmentation=ann.get("segmentation", []),
                    iscrowd=ann.get("iscrowd", 0),
                    attributes=ann.get("attributes", {}),
                )
        
        return dataset
    
    def statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        cat_counts = {}
        for ann in self.annotations:
            cat_id = ann.category_id
            cat_name = None
            for cat in self.categories:
                if cat.id == cat_id:
                    cat_name = cat.name
                    break
            if cat_name:
                cat_counts[cat_name] = cat_counts.get(cat_name, 0) + 1
        
        return {
            "num_images": len(self.images),
            "num_annotations": len(self.annotations),
            "num_categories": len(self.categories),
            "annotations_per_image": len(self.annotations) / max(len(self.images), 1),
            "category_counts": cat_counts,
        }


# ============================================================================
# YOLO TO COCO CONVERSION
# ============================================================================

def yolo_to_coco(
    yolo_dir: Union[str, Path],
    output_path: Union[str, Path],
    class_names: List[str],
    description: str = "Converted from YOLO format",
) -> COCODataset:
    """
    Convert YOLO format dataset to COCO format.
    
    YOLO FORMAT EXPECTED:
    --------------------
    yolo_dir/
        images/
            image001.jpg
            image002.jpg
        labels/
            image001.txt
            image002.txt
    
    Each label file contains lines:
        class_id cx cy width height
    
    Where all values are normalized [0, 1] relative to image size.
    
    CONVERSION PROCESS:
    ------------------
    1. Read each label file
    2. Convert normalized center coords to absolute top-left coords:
       - x = (cx - w/2) * image_width
       - y = (cy - h/2) * image_height  
       - width = w * image_width
       - height = h * image_height
    3. Map 0-indexed class to 1-indexed category
    
    Args:
        yolo_dir: Directory containing images/ and labels/ folders
        output_path: Output path for COCO JSON file
        class_names: List of class names in order (index = class_id)
        description: Dataset description
        
    Returns:
        COCODataset object
    
    Example:
        class_names = ["vessel_motor", "vessel_sailing", "buoy_red", "buoy_green"]
        dataset = yolo_to_coco(
            yolo_dir="data/yolo_dataset",
            output_path="data/coco_annotations.json",
            class_names=class_names,
        )
    """
    yolo_dir = Path(yolo_dir)
    images_dir = yolo_dir / "images"
    labels_dir = yolo_dir / "labels"
    
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    
    # Create COCO dataset
    dataset = COCODataset(description=description)
    
    # Add categories (COCO uses 1-indexed IDs)
    # Use supercategory based on prefix
    for i, name in enumerate(class_names):
        supercategory = name.split("_")[0] if "_" in name else ""
        dataset.add_category(name, supercategory=supercategory)
    
    # Process images
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [
        f for f in images_dir.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    logger.info(f"Processing {len(image_files)} images...")
    
    for img_path in image_files:
        # Get image dimensions
        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception as e:
            logger.warning(f"Could not read image {img_path}: {e}")
            continue
        
        # Add image
        image_id = dataset.add_image(
            file_name=img_path.name,
            width=width,
            height=height,
        )
        
        # Find corresponding label file
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        if not label_path.exists():
            logger.debug(f"No label file for {img_path.name}")
            continue
        
        # Parse YOLO label file
        with open(label_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 5:
                    continue
                
                class_id = int(parts[0])
                cx = float(parts[1])
                cy = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
                
                # Convert from normalized center to absolute top-left
                bbox = yolo_to_coco_bbox(cx, cy, w, h, width, height)
                
                # Get category name
                if class_id < len(class_names):
                    category_name = class_names[class_id]
                    
                    dataset.add_annotation(
                        image_id=image_id,
                        category_name=category_name,
                        bbox=bbox,
                    )
    
    # Save dataset
    dataset.save(output_path)
    
    # Print statistics
    stats = dataset.statistics()
    logger.info(f"Conversion complete:")
    logger.info(f"  Images: {stats['num_images']}")
    logger.info(f"  Annotations: {stats['num_annotations']}")
    logger.info(f"  Categories: {stats['num_categories']}")
    
    return dataset


def yolo_to_coco_bbox(
    cx: float, cy: float, w: float, h: float,
    img_width: int, img_height: int,
) -> List[float]:
    """
    Convert YOLO bbox format to COCO format.
    
    YOLO:  [center_x, center_y, width, height] normalized [0, 1]
    COCO:  [x, y, width, height] absolute pixels from top-left
    
    Args:
        cx, cy: Normalized center coordinates
        w, h: Normalized width and height
        img_width, img_height: Image dimensions
        
    Returns:
        [x, y, width, height] in COCO format
    """
    # Denormalize
    abs_cx = cx * img_width
    abs_cy = cy * img_height
    abs_w = w * img_width
    abs_h = h * img_height
    
    # Convert center to top-left
    x = abs_cx - (abs_w / 2)
    y = abs_cy - (abs_h / 2)
    
    return [x, y, abs_w, abs_h]


def coco_to_yolo_bbox(
    x: float, y: float, w: float, h: float,
    img_width: int, img_height: int,
) -> Tuple[float, float, float, float]:
    """
    Convert COCO bbox format to YOLO format.
    
    Args:
        x, y: Top-left corner in pixels
        w, h: Width and height in pixels
        img_width, img_height: Image dimensions
        
    Returns:
        (cx, cy, w, h) normalized to [0, 1]
    """
    # Convert top-left to center
    cx = x + (w / 2)
    cy = y + (h / 2)
    
    # Normalize
    return (
        cx / img_width,
        cy / img_height,
        w / img_width,
        h / img_height,
    )


# ============================================================================
# VALIDATION
# ============================================================================

def validate_coco_dataset(
    annotations_path: Union[str, Path],
    images_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Tuple[bool, List[str]]:
    """
    Validate a COCO dataset for common issues.
    
    Checks:
    - Valid JSON structure
    - All required fields present
    - Image files exist (if images_dir provided)
    - Annotation image_ids reference existing images
    - Annotation category_ids reference existing categories
    - Bounding boxes within image bounds
    
    Args:
        annotations_path: Path to COCO annotations JSON
        images_dir: Optional path to images directory for file checks
        verbose: Print validation progress
        
    Returns:
        Tuple of (is_valid, list_of_errors)
    
    Example:
        valid, errors = validate_coco_dataset("annotations.json", "images/")
        if not valid:
            for error in errors:
                print(f"  Error: {error}")
    """
    errors = []
    
    try:
        with open(annotations_path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"Invalid JSON: {e}"]
    except FileNotFoundError:
        return False, [f"File not found: {annotations_path}"]
    
    # Check required top-level keys
    required_keys = ["images", "annotations", "categories"]
    for key in required_keys:
        if key not in data:
            errors.append(f"Missing required key: {key}")
    
    if errors:
        return False, errors
    
    # Build lookup tables
    image_ids = {img["id"] for img in data["images"]}
    category_ids = {cat["id"] for cat in data["categories"]}
    image_dimensions = {
        img["id"]: (img["width"], img["height"])
        for img in data["images"]
    }
    
    if verbose:
        logger.info(f"Validating {len(data['images'])} images, "
                   f"{len(data['annotations'])} annotations, "
                   f"{len(data['categories'])} categories")
    
    # Check images exist if directory provided
    if images_dir:
        images_dir = Path(images_dir)
        for img in data["images"]:
            img_path = images_dir / img["file_name"]
            if not img_path.exists():
                errors.append(f"Image not found: {img['file_name']}")
    
    # Check annotations
    for ann in data["annotations"]:
        ann_id = ann.get("id", "unknown")
        
        # Check image reference
        if ann["image_id"] not in image_ids:
            errors.append(f"Annotation {ann_id}: references unknown image_id {ann['image_id']}")
            continue
        
        # Check category reference
        if ann["category_id"] not in category_ids:
            errors.append(f"Annotation {ann_id}: references unknown category_id {ann['category_id']}")
        
        # Check bbox format
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            errors.append(f"Annotation {ann_id}: bbox must have 4 values, got {len(bbox)}")
            continue
        
        # Check bbox bounds
        img_w, img_h = image_dimensions.get(ann["image_id"], (0, 0))
        x, y, w, h = bbox
        
        if x < 0 or y < 0:
            errors.append(f"Annotation {ann_id}: negative bbox coordinates")
        if w <= 0 or h <= 0:
            errors.append(f"Annotation {ann_id}: non-positive bbox dimensions")
        if x + w > img_w * 1.01 or y + h > img_h * 1.01:  # 1% tolerance
            errors.append(f"Annotation {ann_id}: bbox exceeds image bounds")
    
    is_valid = len(errors) == 0
    
    if verbose:
        if is_valid:
            logger.info("Dataset validation passed!")
        else:
            logger.warning(f"Dataset validation failed with {len(errors)} errors")
    
    return is_valid, errors


def split_coco_dataset(
    annotations_path: Union[str, Path],
    output_dir: Union[str, Path],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """
    Split a COCO dataset into train and validation sets.
    
    Creates two new annotation files:
    - output_dir/train_annotations.json
    - output_dir/val_annotations.json
    
    Args:
        annotations_path: Path to full COCO annotations
        output_dir: Output directory for split files
        train_ratio: Fraction for training (0.8 = 80% train, 20% val)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_path, val_path)
    """
    random.seed(seed)
    
    with open(annotations_path) as f:
        data = json.load(f)
    
    # Shuffle and split images
    images = data["images"].copy()
    random.shuffle(images)
    
    split_idx = int(len(images) * train_ratio)
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    # Get image IDs for each split
    train_ids = {img["id"] for img in train_images}
    val_ids = {img["id"] for img in val_images}
    
    # Split annotations
    train_annotations = [
        ann for ann in data["annotations"]
        if ann["image_id"] in train_ids
    ]
    val_annotations = [
        ann for ann in data["annotations"]
        if ann["image_id"] in val_ids
    ]
    
    # Create output files
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = output_dir / "train_annotations.json"
    val_path = output_dir / "val_annotations.json"
    
    for path, split_images, split_annotations in [
        (train_path, train_images, train_annotations),
        (val_path, val_images, val_annotations),
    ]:
        split_data = {
            "info": data.get("info", {}),
            "images": split_images,
            "annotations": split_annotations,
            "categories": data["categories"],
        }
        
        with open(path, "w") as f:
            json.dump(split_data, f, indent=2)
        
        logger.info(f"Created {path}: {len(split_images)} images, "
                   f"{len(split_annotations)} annotations")
    
    return train_path, val_path


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    """
    COCO utilities CLI.
    
    Usage:
        # Convert YOLO to COCO
        python coco_utils.py convert --input yolo_data/ --output coco.json \\
            --classes vessel_motor,vessel_sailing,buoy_red
        
        # Validate dataset
        python coco_utils.py validate --annotations coco.json --images images/
        
        # Split dataset
        python coco_utils.py split --annotations coco.json --output splits/
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="COCO Dataset Utilities")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Convert command
    convert_parser = subparsers.add_parser("convert", help="Convert YOLO to COCO")
    convert_parser.add_argument("--input", required=True, help="YOLO dataset directory")
    convert_parser.add_argument("--output", required=True, help="Output COCO JSON path")
    convert_parser.add_argument("--classes", required=True, help="Comma-separated class names")
    convert_parser.add_argument("--description", default="", help="Dataset description")
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate COCO dataset")
    validate_parser.add_argument("--annotations", required=True, help="COCO annotations path")
    validate_parser.add_argument("--images", help="Images directory (optional)")
    
    # Split command
    split_parser = subparsers.add_parser("split", help="Split dataset")
    split_parser.add_argument("--annotations", required=True, help="COCO annotations path")
    split_parser.add_argument("--output", required=True, help="Output directory")
    split_parser.add_argument("--ratio", type=float, default=0.8, help="Train ratio")
    split_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    if args.command == "convert":
        class_names = [c.strip() for c in args.classes.split(",")]
        yolo_to_coco(
            yolo_dir=args.input,
            output_path=args.output,
            class_names=class_names,
            description=args.description,
        )
    
    elif args.command == "validate":
        valid, errors = validate_coco_dataset(
            args.annotations,
            images_dir=args.images,
        )
        if not valid:
            print("\nValidation Errors:")
            for error in errors[:20]:  # Show first 20
                print(f"  - {error}")
            if len(errors) > 20:
                print(f"  ... and {len(errors) - 20} more")
    
    elif args.command == "split":
        train_path, val_path = split_coco_dataset(
            args.annotations,
            args.output,
            train_ratio=args.ratio,
            seed=args.seed,
        )
        print(f"\nCreated:")
        print(f"  Train: {train_path}")
        print(f"  Val: {val_path}")
    
    else:
        parser.print_help()
