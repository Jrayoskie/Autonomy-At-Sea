# MCP Output Editor Integration Guide

## Overview

The MCP server has been updated to generate output files that are compatible with both the segmentation mask editor and YOLO annotation editor. This allows you to correct model outputs and build training datasets.

## What Changed

### 1. Segmentation Output (vision.py)
**Before:**
- JSON: `seg_20260106_083932.json` (timestamp only)
- Overlay: `seg_overlay_20260106_093221.jpg` (timestamp only)
- ❌ No mask PNG file
- ❌ No reference to original image

**After:**
- JSON: `IMG_2163_20260106_083932.json` (original name + timestamp)
- Mask: `IMG_2163_20260106_083932_mask.png` ✅
- Overlay: `IMG_2163_20260106_083932_overlay.jpg` (consistent naming)
- ✅ JSON includes `"image": "IMG_2163.jpg"` field
- ✅ JSON includes `"mask_path"` field

### 2. YOLO Output (yolo_detection.py)
**Before:**
- Annotated: `yolo_20260106_093317.jpg` (timestamp only)
- ❌ No label .txt file

**After:**
- Annotated: `IMG_2163_20260106_083932.jpg` (original name + timestamp)
- Label: `IMG_2163_20260106_083932.txt` ✅ (YOLO format)
- ✅ JSON includes `"label_file"` field

### 3. Web Mask Editor (web_mask_editor.py)
- Now searches multiple locations for original images:
  - `../input/` (water_segment default)
  - `../captures/` (MCP captures)
  - `/home/jetson/Desktop/Pictures/`
  - `/home/jetson/projects/water_segment/input/`
  - `/home/jetson/Pictures/`

## File Structure

After running the autonomous pipeline, you'll have:

```
jetson-mcp-maritime/
  output/
    IMG_2163_20260106_083932.json       # Segmentation results
    IMG_2163_20260106_083932_mask.png   # Binary mask (for editor)
    IMG_2163_20260106_083932_overlay.jpg # Visualization
    IMG_2163_20260106_083933.jpg        # YOLO annotated image
    IMG_2163_20260106_083933.txt        # YOLO labels (for editor)
```

## Using the Editors

### Segmentation Mask Editor

**Option 1: Helper Script (Recommended)**
```bash
cd ~/projects/jetson-mcp-maritime
./edit_segmentation.sh output/IMG_2163_20260106_083932.json
```

**Option 2: Direct Command**
```bash
cd ~/projects/water_segment
python3 web_mask_editor.py /home/jetson/projects/jetson-mcp-maritime/output/IMG_2163_20260106_083932.json
```

Then:
1. Open http://localhost:5000 in your browser or VSCode
2. Use brush/eraser tools to correct the water/obstacle mask
3. Click "Save" - this will:
   - Update the mask PNG in `output/`
   - Create training dataset in `water_segment/training_data/`

### YOLO Annotation Editor

**Option 1: Helper Script (Recommended)**
```bash
cd ~/projects/jetson-mcp-maritime
./edit_yolo.sh output/IMG_2163_20260106_083933.jpg
# or
./edit_yolo.sh output/IMG_2163_20260106_083933.txt
```

**Option 2: Direct Command**
```bash
cd ~/projects/yolo
python3 edit_annotations.py \
  -i /home/jetson/projects/jetson-mcp-maritime/output/IMG_2163_20260106_083933.jpg \
  -l /home/jetson/projects/jetson-mcp-maritime/output/IMG_2163_20260106_083933.txt
```

Then:
1. Qt window opens with the annotated image
2. Drag boxes to move them
3. Drag corners to resize
4. Click "Add Box" to add new detections
5. Click "Delete Selected Box" to remove false positives
6. Click "Save" to update the label file

## YOLO Label Format

The `.txt` files use YOLO format:
```
class_id center_x center_y width height
```

Where all values are normalized (0-1) and class IDs are:
- 0: Power Driven Vessel
- 1: Sailing Vessel
- 2: Vessel Engaged In Fishing
- 3: Seaplane
- 4: Vessel Not Under Command
- 5: Vessel Restricted In Her Ability To Manoeuvre
- 6: Vessel Constrained By Her Draught
- 7: Non Vessel Object

## Building Training Datasets

### Segmentation Dataset
After editing masks, they're automatically saved to:
```
water_segment/training_data/
  images/
    IMG_2163.png
  masks/
    IMG_2163_mask.png
```

### YOLO Dataset
After editing annotations, manually organize them:
```bash
cd ~/projects/yolo
mkdir -p training_data/images training_data/labels

# Copy edited files
cp ~/projects/jetson-mcp-maritime/output/IMG_2163_20260106_083933.jpg \
   training_data/images/IMG_2163.jpg
   
cp ~/projects/jetson-mcp-maritime/output/IMG_2163_20260106_083933.txt \
   training_data/labels/IMG_2163.txt
```

## Testing the Changes

To verify the new output format works:

```bash
cd ~/projects/jetson-mcp-maritime/src

# Run a test capture and segmentation
python3 test_autonomous_pipeline.py

# Check the output files
ls -lh ../output/*.png ../output/*.txt

# You should see:
# - {original_name}_{timestamp}.json
# - {original_name}_{timestamp}_mask.png
# - {original_name}_{timestamp}_overlay.jpg
# - {original_name}_{timestamp}.txt (if YOLO was triggered)
```

## Backward Compatibility

Old files with timestamp-only naming (e.g., `seg_20260106_083932.json`) will still exist but won't be editable. Only files generated after this update will have the proper structure for editing.

## Troubleshooting

### "Mask file not found"
- The segmentation must have been run with the updated code
- Re-run the pipeline to generate new output with mask PNGs

### "Original image not found"
- The web mask editor searches multiple locations
- Ensure the original image exists in one of:
  - Desktop/Pictures
  - water_segment/input
  - Pictures folder
- Or copy it to one of these locations

### "Label file not found"
- The YOLO detection must have been run with `save_annotated=True`
- The helper script will create an empty label file if needed

## Implementation Files Changed

1. `src/vision.py` - Added mask PNG saving and consistent naming
2. `src/yolo_detection.py` - Added label .txt file generation
3. `water_segment/web_mask_editor.py` - Enhanced path searching
4. `edit_segmentation.sh` - NEW helper script
5. `edit_yolo.sh` - NEW helper script

---

**Date:** January 14, 2026  
**Status:** ✅ Complete and Ready to Use
