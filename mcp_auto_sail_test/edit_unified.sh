#!/bin/bash
# Unified editor launcher - handles both mask and YOLO editing with directory navigation

if [ $# -eq 0 ]; then
    echo "Usage: $0 <output_directory>"
    echo ""
    echo "Example: $0 output/"
    echo ""
    echo "This will launch a unified web editor that can handle:"
    echo "  - Segmentation masks (*.json with *_mask.png)"
    echo "  - YOLO annotations (*.jpg with *.txt)"
    echo ""
    echo "Navigate between files with arrow keys or on-screen buttons."
    echo "The editor automatically switches between mask/YOLO mode."
    exit 1
fi

OUTPUT_DIR="$1"

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Error: Directory not found: $OUTPUT_DIR"
    exit 1
fi

echo "Starting unified web editor for: $OUTPUT_DIR"
echo ""
cd "$(dirname "$0")"
python3 web_unified_editor.py "$OUTPUT_DIR"
