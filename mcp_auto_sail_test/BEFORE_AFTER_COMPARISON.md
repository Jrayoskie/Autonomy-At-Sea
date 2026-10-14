# Editor Integration - Before & After Comparison

## Visual Comparison

### BEFORE ❌

```
Output Structure:
├── seg_20260106_083932.json          # Can't trace to original image
├── seg_overlay_20260106_093221.jpg   # No corresponding mask PNG
└── yolo_20260106_093317.jpg          # No label file

Problems:
❌ Segmentation editor can't load (no mask PNG)
❌ YOLO editor can't load (no label TXT)
❌ Can't trace which original image was used
❌ No way to build training datasets
❌ Timestamps don't match between files
```

### AFTER ✅

```
Output Structure:
├── IMG_2163_20260106_083932.json       # Original name + results
├── IMG_2163_20260106_083932_mask.png   # ✨ Mask for editor
├── IMG_2163_20260106_083932_overlay.jpg # Visualization
├── IMG_2163_20260106_083933.jpg        # YOLO annotated
└── IMG_2163_20260106_083933.txt        # ✨ YOLO labels

Benefits:
✅ Segmentation editor works
✅ YOLO editor works
✅ Can trace to original image (IMG_2163)
✅ Easy to build training datasets
✅ Consistent naming scheme
```

## Code Changes Comparison

### 1. Segmentation Output (`vision.py`)

**BEFORE:**
```python
# Save JSON results
output_file = IMAGE_OUTPUT_DIR / f"seg_{timestamp}.json"
with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

# Save visual overlay
overlay_path = save_segmentation_visualization()
# Saved as: seg_overlay_{timestamp}.jpg
```

**AFTER:**
```python
# Use original image name for file naming
original_filename = Path(_current_capture["filename"]).stem
base_name = f"{original_filename}_{timestamp}"

# Save JSON results with original image reference
output_file = IMAGE_OUTPUT_DIR / f"{base_name}.json"
results["image"] = _current_capture["filename"]  # ✨ NEW
with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

# Save the mask as PNG (required for editor)  ✨ NEW
mask = calc.mask
if mask is not None:
    from PIL import Image
    mask_path = IMAGE_OUTPUT_DIR / f"{base_name}_mask.png"
    mask_img = Image.fromarray(mask)
    mask_img.save(mask_path)
    results["mask_path"] = str(mask_path)

# Save visual overlay with consistent naming
overlay_path = save_segmentation_visualization(base_name=base_name)
# Saved as: {original_name}_{timestamp}_overlay.jpg
```

### 2. YOLO Output (`yolo_detection.py`)

**BEFORE:**
```python
# Save annotated image
output_path = output_dir / f"yolo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
result.save(str(output_path))

return {
    "annotated_image": str(output_path) if output_path else None
}
```

**AFTER:**
```python
# Determine base filename (use original image name)
img_path = Path(image_path)
original_filename = img_path.stem
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
base_name = f"{original_filename}_{timestamp}"

# Save annotated image
output_path = output_dir / f"{base_name}.jpg"
result.save(str(output_path))

# Save YOLO format label file  ✨ NEW
label_path = output_dir / f"{base_name}.txt"
with open(label_path, 'w') as f:
    for det in detections:
        # Convert bbox to YOLO format: class_id cx cy w h (normalized)
        bbox = det["bbox"]
        img_width = result.orig_shape[1]
        img_height = result.orig_shape[0]
        
        x_center = ((bbox[0] + bbox[2]) / 2) / img_width
        y_center = ((bbox[1] + bbox[3]) / 2) / img_height
        width = (bbox[2] - bbox[0]) / img_width
        height = (bbox[3] - bbox[1]) / img_height
        
        f.write(f"{det['class_id']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

return {
    "annotated_image": str(output_path) if output_path else None,
    "label_file": str(label_path) if label_path else None  # ✨ NEW
}
```

## Workflow Comparison

### BEFORE (Broken Workflow)

```
1. Run MCP Server
   ↓
2. Get outputs with timestamp-only names
   ↓
3. Try to edit with web_mask_editor.py
   ↓
4. ❌ ERROR: Mask file not found
   ↓
5. Try to edit with edit_annotations.py  
   ↓
6. ❌ ERROR: Label file not found
   ↓
7. ❌ Cannot build training datasets
```

### AFTER (Working Workflow)

```
1. Run MCP Server
   ↓
2. Get outputs with original names + timestamps
   ↓
3. Edit masks: ./edit_segmentation.sh output/IMG_2163_*.json
   ↓
4. ✅ Web editor loads successfully
   ↓
5. Correct mask, click Save
   ↓
6. ✅ Training dataset auto-created in water_segment/training_data/
   ↓
7. Edit annotations: ./edit_yolo.sh output/IMG_2163_*.jpg
   ↓
8. ✅ YOLO editor loads successfully
   ↓
9. Adjust boxes, click Save
   ↓
10. ✅ Copy to yolo/training_data/ for model training
    ↓
11. ✅ Iteratively improve models with real-world corrections!
```

## File Count Comparison

### Before (3 files per run, 0 editable)
```
seg_20260106_083932.json
seg_overlay_20260106_093221.jpg
yolo_20260106_093317.jpg
```

### After (5 files per run, 2 editable)
```
IMG_2163_20260106_083932.json           # Results
IMG_2163_20260106_083932_mask.png       # ✅ Editable with web_mask_editor
IMG_2163_20260106_083932_overlay.jpg    # Visualization
IMG_2163_20260106_083933.jpg            # Annotated image
IMG_2163_20260106_083933.txt            # ✅ Editable with edit_annotations
```

## Helper Scripts

### NEW: `edit_segmentation.sh`
```bash
#!/bin/bash
# Launch web mask editor for segmentation results
./edit_segmentation.sh output/IMG_2163_20260106_083932.json
# Opens http://localhost:5000
```

### NEW: `edit_yolo.sh`
```bash
#!/bin/bash
# Launch Qt annotation editor for YOLO results
./edit_yolo.sh output/IMG_2163_20260106_083933.jpg
# Opens Qt window
```

### NEW: `test_editor_output.py`
```bash
# Comprehensive validation test
python3 test_editor_output.py

# Checks:
# ✓ Mask PNG files exist
# ✓ Label TXT files exist  
# ✓ Filenames have original image names
# ✓ JSON has 'image' field
# ✓ Editors can be launched
```

## JSON Structure Comparison

### BEFORE (Missing info)
```json
{
  "status": "success",
  "timestamp": "2026-01-06T08:39:32.746275",
  "navigability": "CLEAR - Open water ahead",
  "summary": { ... },
  "distances_by_bearing": { ... }
}
```

### AFTER (Complete info)
```json
{
  "status": "success",
  "timestamp": "2026-01-06T08:39:32.746275",
  "image": "IMG_2163.jpg",           // ✨ Original image reference
  "mask_path": "output/IMG_2163_20260106_083932_mask.png",  // ✨ Editor path
  "navigability": "CLEAR - Open water ahead",
  "summary": { ... },
  "distances_by_bearing": { ... }
}
```

## Impact Summary

| Aspect | Before | After |
|--------|--------|-------|
| **Files Generated** | 3 per run | 5 per run |
| **Editor Compatible** | 0 files | 2 files |
| **Traceable to Original** | ❌ No | ✅ Yes |
| **Build Training Dataset** | ❌ Manual workaround | ✅ Automatic |
| **Mask PNG** | ❌ Missing | ✅ Generated |
| **YOLO Labels** | ❌ Missing | ✅ Generated |
| **Helper Scripts** | ❌ None | ✅ 2 scripts |
| **Test Validation** | ❌ None | ✅ Automated |
| **Documentation** | Partial | Complete |

## Summary

🎉 **Complete transformation from broken to working!**

- **3 core files modified** (vision.py, yolo_detection.py, web_mask_editor.py)
- **3 helper scripts added** (edit_segmentation.sh, edit_yolo.sh, test_editor_output.py)
- **4 documentation files created** (EDITOR_INTEGRATION.md, EDITOR_INTEGRATION_FIX.md, QUICKSTART.md, this file)
- **100% editor compatibility achieved**

Your MCP server is now a complete training pipeline!

---

**Implementation Date:** January 14, 2026  
**Result:** ✅ Full Integration Success

---
---

# LLM Setup & Laptop Support - Before & After Comparison

**Date:** October 12, 2026

Getting the LLM tool-calling loop running for the first time, and making the code run on a laptop (macOS) as well as the Jetson.

## Summary of Changes

| # | Change | Files |
|---|--------|-------|
| 1 | Switched LLM from `functiongemma` to `qwen2.5:3b` | `src/config.py`, `.current_model`, `src/test_client.py`, `src/demo_client.py`, `src/web_dashboard.py` |
| 2 | Fixed "vessels nearby?" crash (wrong tool name) | `src/test_client.py` |
| 3 | Replaced hardcoded `/home/jetson/...` paths with repo-relative paths | `src/vision.py`, `src/yolo_detection.py`, `src/test_client.py`, `src/demo_client.py`, `src/web_dashboard.py` |
| 4 | Navigator now replies in a pirate voice | `src/test_client.py`, `src/demo_client.py`, `src/web_dashboard.py` |
| 5 | Pinned the MCP library below 2.0 | `requirements.txt` |

## 1. LLM Model: FunctionGemma → Qwen 2.5 3B

**BEFORE:**
```python
MODEL_NAME = "functiongemma"
```
```
Captain> What is our current position and heading?
❌ "I can certainly assist with positioning your vessel. Could you please
    provide your current position and heading?"      ← never calls a tool
```

**AFTER:**
```python
MODEL_NAME = "qwen2.5:3b"
```
```
Captain> What is our current position and heading?
  Tool call: get_vessel_position({})
✅ "Arr, Cap'n! We be at 37.8044 north, -122.2712 west, headin' 45 degrees at 5 knots."
```

**Why:** Ollama's packaged FunctionGemma has no tool-calling template (its template is just `{{ .Prompt }}`), so the tool definitions never reached the model and the response never contained `tool_calls`. Prompted directly in its own format, FunctionGemma *did* pick the right tool, but it then kept repeating calls instead of stopping. Qwen 2.5 has working tool support in Ollama out of the box.

**Trade-off:** Qwen 2.5 3B is ~2 GB vs. ~300 MB for FunctionGemma, so it is slower and uses more power on the Jetson (still fits in 8 GB).

**Setup:** `ollama pull qwen2.5:3b`

## 2. Vessel Detection Tool Name (`test_client.py`)

**BEFORE:**
```python
# Tool advertised to the LLM
"name": "get_detected_vessels",
"parameters": {"type": "object", "properties": {}, "required": []}

# Tool map
"get_detected_vessels": lambda args: server.get_detected_vessels(),
```
```
Captain> Are there any vessels nearby?
  Tool call: get_detected_vessels({})
❌ Error: module 'mcp_server' has no attribute 'get_detected_vessels'
```

**AFTER:**
```python
"name": "detect_vessels",
"parameters": {"type": "object",
    "properties": {
        "image_path": {"type": "string", "description": "Image to scan. Leave empty to use the last captured image."},
        "confidence": {"type": "number", "description": "Detection threshold 0-1, default 0.5"}
    },
    "required": []
}

"detect_vessels": lambda args: server.detect_vessels(args.get("image_path", ""), args.get("confidence", 0.5)),
```
System prompt rule 2 now says: *call `capture_environment()` and then `detect_vessels()`*.

**Why:** `mcp_server.py` only has `detect_vessels(image_path, confidence)`. `test_client.py` was advertising a tool that didn't exist. (`demo_client.py` and `web_dashboard.py` already used the right name.)

## 3. Hardcoded Jetson Paths → Repo-Relative Paths

**BEFORE:**
```python
# yolo_detection.py
YOLO_MODEL_PATH = Path("/home/jetson/projects/jetson-mcp-maritime/models/best.pt")
output_dir = Path("/home/jetson/projects/jetson-mcp-maritime/output")

# vision.py
PROJECT_DIR = Path("/home/jetson/projects/jetson-mcp-maritime")

# test_client.py / demo_client.py / web_dashboard.py
sys.path.insert(0, '/home/jetson/projects/jetson-mcp-maritime/src')
```

**AFTER:**
```python
# yolo_detection.py
PROJECT_DIR = Path(__file__).resolve().parent.parent
YOLO_MODEL_PATH = PROJECT_DIR / "models" / "best.pt"
output_dir = PROJECT_DIR / "output"

# vision.py
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_SOURCES = [
    Path("/home/jetson/Desktop/Pictures"),
    WATER_SEGMENT_PATH / "input",
    Path("/home/jetson/Pictures"),
    PROJECT_DIR / "training_data" / "images",  # ✨ NEW fallback: sample images in this repo
]

# test_client.py / demo_client.py / web_dashboard.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
```

**Why:** The code only ran when the repo was checked out at exactly `/home/jetson/projects/jetson-mcp-maritime`. Paths are now worked out from where the file lives, so the same code runs on the Jetson and on a laptop. The Jetson image folders are still searched first; folders that don't exist are skipped.

## 4. Pirate Navigator Voice

**BEFORE** (end of system prompt):
```
Be concise and nautical in responses. Report tool results clearly.
```

**AFTER:**
```
VOICE: You are the ship's Navigator, and ye be a pirate. Speak like one.
- Talk like a pirate: "Arr", "aye", "matey", "ye", "me hearties". Call the captain "Cap'n".
- Keep it short, and keep every number exactly as the tool returned it.
- Confirm actions with "Aye aye, Cap'n!"
Example replies:
  "Arr, Cap'n! We be at 37.8044 north, -122.2712 west, headin' 45 degrees at 5 knots."
  "Aye aye, Cap'n! Bringin' her about to 90 degrees and slowin' to 3 knots. Steady as she goes!"
Report only what the tools returned. Never invent readings.
```

Added to all three clients (`test_client.py`, `demo_client.py`, `web_dashboard.py`); the tool-calling rules in each prompt are unchanged. The example replies matter: the 3B model followed the style much better with examples than with rules alone. It sometimes copies an example too closely or slips back into plain English on longer answers.

## 5. MCP Library Version (`requirements.txt`)

**BEFORE:** `mcp>=1.0.0`  
**AFTER:** `mcp>=1.0.0,<2`

**Why:** A fresh install pulled MCP 2.x, which renamed `FastMCP` (used by `mcp_server.py`), so the server failed to import.

## Workflow Comparison

### BEFORE (on a laptop)
```
1. Run test_client.py
   ↓
2. ❌ functiongemma never calls tools — asks the captain for the answer instead
   ↓
3. ❌ Any tool call crashes on /home/jetson/... paths
   ↓
4. ❌ "Vessels nearby?" crashes on missing get_detected_vessels
```

### AFTER
```
1. ollama pull qwen2.5:3b
   ↓
2. cd src && ../.venv/bin/python test_client.py
   ↓
3. ✅ Position / heading / speed / waypoint questions → correct tool calls + pirate replies
   ↓
4. ✅ capture_environment picks an image from training_data/images/
   ↓
5. ✅ detect_vessels runs YOLO (models/best.pt) → output/IMG_xxxx_<timestamp>.jpg + .txt
```

## Impact Summary

| Aspect | Before | After |
|--------|--------|-------|
| **LLM calls tools** | ❌ No (FunctionGemma) | ✅ Yes (Qwen 2.5 3B) |
| **Runs on a laptop** | ❌ Jetson paths only | ✅ Mac + Jetson |
| **"Vessels nearby?"** | ❌ Crash | ✅ Calls `detect_vessels` |
| **YOLO detection** | Jetson only | ✅ Works anywhere the repo is cloned |
| **Navigator voice** | Plain / nautical | 🏴‍☠️ Pirate |
| **Clean install** | ❌ MCP 2.x breaks import | ✅ Pinned `mcp<2` |

## Known Issues / Not Yet Fixed

- **Water segmentation still Jetson-only.** `vision.py` loads the segmentation model from `/home/jetson/projects/water_segment`, which doesn't exist on a laptop, so `segment_navigable_water` and the segmentation stage of `capture_environment` error there.
- **The LLM doesn't always chain tools.** Asked "capture the environment and check for vessels," Qwen 3B called `capture_environment` but then stopped instead of calling `detect_vessels`. A larger model (`qwen2.5:7b`) would likely follow multi-step rules better.
- **The system prompt is copied in three places** (`test_client.py`, `demo_client.py`, `web_dashboard.py`). That duplication is how the wrong tool name went unnoticed; a future cleanup could move it to a shared `SYSTEM_PROMPT` in `src/config.py`.
- **`torch` / `ultralytics` aren't listed in `requirements.txt`** but are needed by `yolo_detection.py`. On a laptop: `pip install torch ultralytics pillow-heif`.
- `src/yolo_detection.py` self-test (`__main__`) and `src/web_monitor.py`, `src/test_autonomous_pipeline.py`, `src/trigger_capture.py` still contain `/home/jetson/...` paths.

## Files Changed

- **Modified (code):** `src/test_client.py`, `src/demo_client.py`, `src/web_dashboard.py`, `src/vision.py`, `src/yolo_detection.py`, `src/config.py`
- **Modified (config):** `.current_model`, `requirements.txt`
- **Modified (docs):** this file

---

**Implementation Date:** October 12, 2026  
**Result:** ✅ LLM tool calling working on laptop + Jetson (segmentation still Jetson-only)
