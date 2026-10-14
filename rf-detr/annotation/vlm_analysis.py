"""
VLM-based Maritime Image Analysis

Uses Google's Gemini Vision-Language Model to automatically detect and
classify vessels in maritime images. Returns structured annotations
that can be converted to COCO format for RF-DETR training.

Requirements:
    pip install google-genai pillow

Setup:
    export GEMINI_API_KEY="your-api-key"
    
Usage:
    from google import genai
    from annotation.vlm_analysis import analyze_image, analyze_batch
    
    client = genai.Client()
    vessels = analyze_image(client, "path/to/image.jpg")
"""

import os
import json
from pathlib import Path
from typing import Optional

from PIL import Image

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    genai = None

from .vessel import Vessel


# Default Gemini model - flash-lite is fast and cost-effective
DEFAULT_MODEL = "gemini-2.5-flash-lite"

# Detection prompt optimized for maritime scenes
DETECTION_PROMPT = """
Analyze this maritime/water scene image carefully.

Detect ALL vessels and objects in or on the water, including:
- Ships, boats, and watercraft of all sizes
- Navigation buoys and markers  
- Floating debris or obstacles
- Kayaks, paddleboards, jet skis
- Anchored or moored vessels

For each detection:
1. Classify the vessel type according to COLREGS maritime rules
2. Provide a tight bounding box around the object
3. Estimate if the vessel is underway or stationary
4. Estimate the relative bearing from the camera viewpoint
5. Describe visible features (color, size, distinguishing marks)

IMPORTANT:
- Only report detections with 80% or higher confidence
- Use normalized bounding box coordinates (0-1000 scale)
- Bounding box format: [ymin, xmin, ymax, xmax]
- Relative bearing: 0=center of image, positive=right, negative=left
"""


def analyze_image(
    client: "genai.Client",
    image_path: str | Path,
    model: str = DEFAULT_MODEL,
    confidence_threshold: float = 0.8,
) -> list[Vessel]:
    """
    Analyze a single image for maritime vessels using Gemini VLM.
    
    Args:
        client: Initialized Gemini client
        image_path: Path to image file (JPG, PNG, etc.)
        model: Gemini model name (default: gemini-2.5-flash-lite)
        confidence_threshold: Minimum confidence to include (default: 0.8)
        
    Returns:
        List of Vessel objects with bounding boxes and classifications
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If Gemini returns invalid response
        
    Example:
        >>> from google import genai
        >>> client = genai.Client()
        >>> vessels = analyze_image(client, "harbor_scene.jpg")
        >>> for v in vessels:
        ...     print(f"{v.vessel_type.value}: {v.description}")
    """
    if not GENAI_AVAILABLE:
        raise ImportError(
            "google-genai package not installed. "
            "Run: pip install google-genai"
        )
    
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Load image
    image = Image.open(image_path)
    
    # Call Gemini with structured output
    response = client.models.generate_content(
        model=model,
        contents=[image, DETECTION_PROMPT],
        config={
            "response_mime_type": "application/json",
            "response_schema": list[Vessel],
        }
    )
    
    # Parse response
    try:
        json_list = json.loads(response.text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON from Gemini: {e}")
    
    # Validate and filter by confidence
    vessels = []
    for obj in json_list:
        try:
            vessel = Vessel.model_validate(obj)
            if vessel.confidence >= confidence_threshold:
                vessels.append(vessel)
        except Exception:
            # Skip invalid detections
            continue
    
    return vessels


def analyze_batch(
    client: "genai.Client",
    image_paths: list[str | Path],
    model: str = DEFAULT_MODEL,
    confidence_threshold: float = 0.8,
    on_progress: Optional[callable] = None,
) -> dict[str, list[Vessel]]:
    """
    Analyze multiple images for maritime vessels.
    
    Args:
        client: Initialized Gemini client
        image_paths: List of image file paths
        model: Gemini model name
        confidence_threshold: Minimum confidence threshold
        on_progress: Optional callback(idx, total, path) for progress updates
        
    Returns:
        Dictionary mapping image paths to lists of Vessel detections
        
    Example:
        >>> results = analyze_batch(client, ["img1.jpg", "img2.jpg"])
        >>> for path, vessels in results.items():
        ...     print(f"{path}: {len(vessels)} vessels")
    """
    results = {}
    total = len(image_paths)
    
    for idx, path in enumerate(image_paths):
        if on_progress:
            on_progress(idx + 1, total, path)
        
        try:
            vessels = analyze_image(
                client, path, model=model, 
                confidence_threshold=confidence_threshold
            )
            results[str(path)] = vessels
        except Exception as e:
            print(f"Warning: Failed to analyze {path}: {e}")
            results[str(path)] = []
    
    return results


def create_client(api_key: Optional[str] = None) -> "genai.Client":
    """
    Create a Gemini client.
    
    Args:
        api_key: Gemini API key. If None, uses GEMINI_API_KEY env var.
        
    Returns:
        Initialized Gemini client
        
    Raises:
        ValueError: If no API key provided or found in environment
    """
    if not GENAI_AVAILABLE:
        raise ImportError(
            "google-genai package not installed. "
            "Run: pip install google-genai"
        )
    
    if api_key is None:
        api_key = os.environ.get("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "No Gemini API key provided. Either pass api_key parameter "
            "or set GEMINI_API_KEY environment variable."
        )
    
    return genai.Client(api_key=api_key)
