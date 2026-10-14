#!/bin/bash
# Helper script to edit segmentation results with web_mask_editor.py

if [ $# -eq 0 ]; then
    echo "Usage: $0 <json_file>"
    echo ""
    echo "Example: $0 output/IMG_2163_20260106_083932.json"
    echo ""
    echo "This will open the web-based mask editor for correcting segmentation results."
    echo "The editor will be available at http://localhost:5000"
    exit 1
fi

JSON_FILE="$1"

if [ ! -f "$JSON_FILE" ]; then
    echo "Error: File not found: $JSON_FILE"
    exit 1
fi

# Check if mask file exists
BASE_NAME=$(basename "$JSON_FILE" .json)
DIR_NAME=$(dirname "$JSON_FILE")
MASK_FILE="$DIR_NAME/${BASE_NAME}_mask.png"

if [ ! -f "$MASK_FILE" ]; then
    echo "Error: Mask file not found: $MASK_FILE"
    echo ""
    echo "The segmentation must have been run with the updated code that saves mask files."
    echo "Please re-run the segmentation to generate the mask PNG."
    exit 1
fi

echo "Starting web mask editor for: $JSON_FILE"
echo ""
cd /home/jetson/projects/water_segment
python3 web_mask_editor.py "$JSON_FILE"
