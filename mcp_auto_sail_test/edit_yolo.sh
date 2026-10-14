#!/bin/bash
# Helper script to edit YOLO detection results with edit_annotations.py

if [ $# -eq 0 ]; then
    echo "Usage: $0 <annotated_image_or_label_file>"
    echo ""
    echo "Example: $0 output/IMG_2163_20260106_083932.jpg"
    echo "     or: $0 output/IMG_2163_20260106_083932.txt"
    echo ""
    echo "This will open the Qt-based YOLO annotation editor for correcting detections."
    exit 1
fi

INPUT_FILE="$1"

if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: File not found: $INPUT_FILE"
    exit 1
fi

# Determine image and label files
BASE_NAME="${INPUT_FILE%.*}"
IMAGE_FILE="${BASE_NAME}.jpg"
LABEL_FILE="${BASE_NAME}.txt"

if [ ! -f "$IMAGE_FILE" ]; then
    echo "Error: Image file not found: $IMAGE_FILE"
    exit 1
fi

if [ ! -f "$LABEL_FILE" ]; then
    echo "Warning: Label file not found: $LABEL_FILE"
    echo "Creating empty label file..."
    touch "$LABEL_FILE"
fi

echo "Starting YOLO annotation editor..."
echo "Image: $IMAGE_FILE"
echo "Label: $LABEL_FILE"
echo ""
cd /home/jetson/projects/yolo
python3 edit_annotations.py -i "$IMAGE_FILE" -l "$LABEL_FILE"
