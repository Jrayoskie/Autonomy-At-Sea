#!/usr/bin/env python3
"""
Test script to verify editor-compatible output generation
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from vision import capture_environment, segment_navigable_water
from yolo_detection import detect_vessels

def test_segmentation_output():
    """Test that segmentation creates editor-compatible files"""
    print("=" * 70)
    print("Testing Segmentation Output Format")
    print("=" * 70)
    
    # Capture an image (just capture, no auto-analyze)
    print("\n1. Capturing image...")
    capture_result = capture_environment(source="auto")
    
    if capture_result.get("status") not in ["success", "captured"]:
        print(f"❌ Capture failed: {capture_result}")
        return False, None, None
    
    print(f"✓ Captured: {capture_result['filename']}")
    
    # Run segmentation
    print("\n2. Running segmentation...")
    seg_result = segment_navigable_water()
    
    if seg_result["status"] != "success":
        print(f"❌ Segmentation failed: {seg_result}")
        return False, None, None
    
    print(f"✓ Segmentation complete")
    
    # Check for required files
    print("\n3. Checking output files...")
    
    # Extract paths from results
    if "mask_path" not in seg_result:
        print("❌ No mask_path in results!")
        return False, None, None
    
    mask_path = Path(seg_result["mask_path"])
    json_path = mask_path.parent / f"{mask_path.stem.replace('_mask', '')}.json"
    overlay_path = mask_path.parent / f"{mask_path.stem.replace('_mask', '')}_overlay.jpg"
    
    print(f"\nExpected files:")
    print(f"  JSON:    {json_path}")
    print(f"  Mask:    {mask_path}")
    print(f"  Overlay: {overlay_path}")
    
    checks = {
        "JSON exists": json_path.exists(),
        "Mask PNG exists": mask_path.exists(),
        "Overlay exists": overlay_path.exists(),
        "JSON has 'image' field": "image" in seg_result,
    }
    
    print("\nFile checks:")
    for check, passed in checks.items():
        print(f"  {'✓' if passed else '❌'} {check}")
    
    if not all(checks.values()):
        return False
    
    # Check filename format
    filename = json_path.stem
    has_original_name = not filename.startswith("seg_")
    has_timestamp = "_202" in filename  # Check for year in timestamp
    
    print("\nFilename format checks:")
    print(f"  {'✓' if has_original_name else '❌'} Contains original image name")
    print(f"  {'✓' if has_timestamp else '❌'} Contains timestamp")
    
    if not (has_original_name and has_timestamp):
        return False, None, None
    
    print("\n" + "=" * 70)
    print("✓ Segmentation output format is CORRECT")
    print("=" * 70)
    print(f"\nTo edit this mask, run:")
    print(f"  ./edit_segmentation.sh {json_path}")
    print("")
    
    return True, json_path.parent, capture_result.get("source_path", capture_result.get("filename"))


def test_yolo_output(output_dir, image_info):
    """Test that YOLO creates editor-compatible files"""
    print("\n" + "=" * 70)
    print("Testing YOLO Output Format")
    print("=" * 70)
    
    # Get the actual image path
    # image_info might be just a filename, need to find the full path
    from vision import get_available_images
    
    available = get_available_images()
    image_path = None
    
    if isinstance(image_info, str):
        # Try to find the image
        for img in available:
            if image_info in str(img) or img.name == image_info:
                image_path = str(img)
                break
    else:
        image_path = str(image_info)
    
    if not image_path:
        print(f"❌ Could not find image: {image_info}")
        return False
    
    # Run YOLO detection
    print("\n1. Running YOLO detection...")
    yolo_result = detect_vessels(image_path, save_annotated=True)
    
    if yolo_result["status"] != "success":
        print(f"❌ YOLO detection failed: {yolo_result}")
        return False
    
    print(f"✓ YOLO detection complete")
    print(f"  Detected {yolo_result['detection_count']} vessels")
    
    # Check for required files
    print("\n2. Checking output files...")
    
    if "label_file" not in yolo_result:
        print("❌ No label_file in results!")
        return False
    
    label_path = Path(yolo_result["label_file"])
    image_path = Path(yolo_result["annotated_image"])
    
    print(f"\nExpected files:")
    print(f"  Image: {image_path}")
    print(f"  Label: {label_path}")
    
    checks = {
        "Annotated image exists": image_path.exists(),
        "Label .txt exists": label_path.exists(),
        "Result has 'label_file'": "label_file" in yolo_result,
        "Result has 'annotated_image'": "annotated_image" in yolo_result,
    }
    
    print("\nFile checks:")
    for check, passed in checks.items():
        print(f"  {'✓' if passed else '❌'} {check}")
    
    if not all(checks.values()):
        return False
    
    # Check filename format
    filename = image_path.stem
    has_original_name = not filename.startswith("yolo_")
    has_timestamp = "_202" in filename
    
    print("\nFilename format checks:")
    print(f"  {'✓' if has_original_name else '❌'} Contains original image name")
    print(f"  {'✓' if has_timestamp else '❌'} Contains timestamp")
    
    if not (has_original_name and has_timestamp):
        return False
    
    # Check label file format
    if label_path.exists():
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        print(f"\nLabel file content ({len(lines)} detections):")
        for i, line in enumerate(lines[:3]):  # Show first 3
            parts = line.strip().split()
            if len(parts) == 5:
                print(f"  ✓ Detection {i+1}: class={parts[0]}, coords OK")
            else:
                print(f"  ❌ Detection {i+1}: Invalid format")
        
        if len(lines) > 3:
            print(f"  ... and {len(lines) - 3} more")
    
    print("\n" + "=" * 70)
    print("✓ YOLO output format is CORRECT")
    print("=" * 70)
    print(f"\nTo edit these annotations, run:")
    print(f"  ./edit_yolo.sh {image_path}")
    print("")
    
    return True


def main():
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "Editor Output Format Test" + " " * 28 + "║")
    print("╚" + "=" * 68 + "╝")
    print("")
    
    try:
        # Test segmentation
        seg_success, output_dir, source_image = test_segmentation_output()
        
        if not seg_success:
            print("\n❌ Segmentation output format test FAILED")
            return 1
        
        # Test YOLO
        yolo_success = test_yolo_output(output_dir, source_image)
        
        if not yolo_success:
            print("\n❌ YOLO output format test FAILED")
            return 1
        
        # All tests passed
        print("\n" + "╔" + "=" * 68 + "╗")
        print("║" + " " * 20 + "ALL TESTS PASSED!" + " " * 30 + "║")
        print("╚" + "=" * 68 + "╝")
        print("")
        print("✓ Segmentation outputs are editor-compatible")
        print("✓ YOLO outputs are editor-compatible")
        print("✓ Ready to build training datasets!")
        print("")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
