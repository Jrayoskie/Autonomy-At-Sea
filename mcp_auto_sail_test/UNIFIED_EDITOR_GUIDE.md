# Unified Web Editor - Segmentation & YOLO Annotations

## Overview

A single web-based editor that automatically switches between:
- **Segmentation mask editing** (for water/obstacle masks)
- **YOLO annotation editing** (for vessel bounding boxes)

Navigate through all files in a directory with arrow keys or on-screen buttons!

## Features

✅ **Auto-detection** - Automatically determines if a file is for mask editing or YOLO editing  
✅ **Directory navigation** - Browse through all editable files with ← → arrows  
✅ **Unified interface** - One tool for both segmentation and YOLO work  
✅ **VSCode compatible** - Works in browser, no X11 required  
✅ **Keyboard shortcuts** - Full keyboard navigation support  

## Usage

### Launch the Editor

```bash
cd ~/projects/jetson-mcp-maritime
./edit_unified.sh output/
```

This will:
1. Scan the `output/` directory
2. Find all segmentation masks (JSON + mask PNG files)
3. Find all YOLO annotations (JPG + TXT files)
4. Launch web server at http://localhost:5000

### Navigation

- **← → Arrow Keys** - Previous/Next file
- **On-screen buttons** - Previous/Next buttons in header
- **Auto-switch** - Automatically switches between mask/YOLO editor

### Mask Editor Mode (Blue Badge)

When viewing a segmentation mask file:

**Brush Controls:**
- **W + Click/Drag** - Paint Water (blue)
- **N + Click/Drag** - Paint Land (red)
- **Shift+C** - Switch to Circle brush
- **Shift+D** - Switch to Diamond brush
- **Brush size slider** - Adjust from 5-100px

**Actions:**
- **Z** - Undo
- **Y** - Redo
- **Save** - Saves mask and creates training dataset

### YOLO Editor Mode (Red Badge)

When viewing a YOLO annotation file:

**Box Controls:**
- **Click & Drag** - Create new bounding box
- **Drag box** - Move box
- **Drag corners** - Resize box
- **A key** - Add box at center
- **Delete key** - Delete selected box

**Vessel Classes:**
- 0: Power Driven Vessel
- 1: Sailing Vessel
- 2: Vessel Engaged In Fishing
- 3: Seaplane
- 4: Vessel Not Under Command
- 5: Vessel Restricted In Her Ability To Manoeuvre
- 6: Vessel Constrained By Her Draught
- 7: Non Vessel Object

**Actions:**
- **Save** - Saves annotations to .txt file

## File Detection

The editor automatically finds:

**Segmentation files:**
- `IMG_1234_20260114_120000.json` ✓
- `IMG_1234_20260114_120000_mask.png` ✓
- Auto-locates original image

**YOLO files:**
- `IMG_1234_20260114_120001.jpg` ✓
- `IMG_1234_20260114_120001.txt` ✓

## Workflow

1. **Run autonomous pipeline** to generate outputs
2. **Launch unified editor** on output directory
3. **Navigate through files** with arrow keys
4. **Edit as needed** - automatically switches between modes
5. **Save frequently** - creates training datasets
6. **Train models** with corrected data

## Example Session

```bash
# Generate some outputs
cd ~/projects/jetson-mcp-maritime/src
python3 demo_client.py --demo

# Edit them all
cd ..
./edit_unified.sh output/

# Now in browser at http://localhost:5000:
# - First file: Segmentation mask (blue badge)
#   → Paint corrections
#   → Click Save
#   → Press → arrow
# 
# - Second file: YOLO annotations (red badge)
#   → Drag boxes to correct positions
#   → Add missing vessels
#   → Click Save
#   → Press → arrow
#
# - Continue through all files...
```

## Advantages Over Separate Editors

| Feature | Old Way | Unified Editor |
|---------|---------|----------------|
| **Launch** | 2 different commands | 1 command for all |
| **Navigation** | Manual file selection | Arrow key navigation |
| **Mode switching** | Close/reopen different tools | Automatic |
| **Workflow** | Fragmented | Streamlined |
| **Learning curve** | 2 tools to learn | 1 interface |

## Tips

- **Save often** - Saves are fast and create training datasets automatically
- **Use arrow keys** - Fastest way to navigate between files
- **Watch the badge** - Blue = Mask, Red = YOLO
- **Keyboard shortcuts** - Learn them for maximum efficiency

## Technical Details

- **Port:** 5000
- **Framework:** Flask + HTML5 Canvas
- **Format:** Auto-detects based on file pairs
- **Training data:** Auto-created on save for masks
- **Dependencies:** Flask, PIL, numpy

---

**Created:** January 14, 2026  
**Status:** ✅ Ready to Use
