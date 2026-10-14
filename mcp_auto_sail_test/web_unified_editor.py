#!/usr/bin/env python3
"""
Unified Web-based Editor - Segmentation Masks & YOLO Annotations
Works over SSH without X11 - Opens at http://localhost:5000
Automatically switches between mask editing and YOLO annotation based on available files
"""

from flask import Flask, render_template, request, jsonify
from pathlib import Path
import json
import base64
import io
from PIL import Image
import numpy as np
import sys

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB limit
app.config['MAX_FORM_MEMORY_SIZE'] = 500 * 1024 * 1024
app.config['MAX_FORM_PARTS'] = 10000

# Global state
editor_state = {
    'output_dir': None,
    'current_index': 0,
    'json_files': [],
    'image_files': []
}

def get_available_files(output_dir):
    """Get all JSON files with masks and corresponding images"""
    output_path = Path(output_dir)
    
    # Find all JSON files with corresponding mask files
    json_files = []
    for json_file in sorted(output_path.glob("*.json")):
        mask_file = json_file.parent / f"{json_file.stem}_mask.png"
        if mask_file.exists():
            json_files.append(json_file)
    
    # Also find all YOLO annotated images (jpg with txt)
    image_files = []
    for img_file in sorted(output_path.glob("*.jpg")):
        if not img_file.stem.endswith("_overlay"):  # Skip overlay images
            txt_file = img_file.with_suffix('.txt')
            if txt_file.exists():
                image_files.append(img_file)
    
    return json_files, image_files

def find_original_image(json_path, original_name):
    """Find the original image in various locations"""
    possible_paths = [
        json_path.parent.parent / 'input' / original_name,
        json_path.parent.parent / 'captures' / original_name,
        Path("/home/jetson/Desktop/Pictures") / original_name,
        Path("/home/jetson/projects/water_segment/input") / original_name,
        Path("/home/jetson/Pictures") / original_name,
        Path(original_name) if Path(original_name).is_absolute() else None
    ]
    
    for path in possible_paths:
        if path and path.exists():
            return path
    return None

@app.route('/')
def index():
    """Serve the unified editor page"""
    current_idx = editor_state['current_index']
    json_files = editor_state['json_files']
    image_files = editor_state['image_files']
    
    # Determine what type of file we're editing
    total_files = len(json_files) + len(image_files)
    
    if current_idx < len(json_files):
        # Editing a segmentation mask
        return serve_mask_editor(current_idx)
    elif current_idx < total_files:
        # Editing YOLO annotations
        return serve_yolo_editor(current_idx - len(json_files))
    else:
        return "No files to edit", 404

def serve_mask_editor(json_idx):
    """Serve the mask editor for a specific JSON file"""
    json_path = editor_state['json_files'][json_idx]
    
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    original_name = json_data.get('image', json_data.get('source_image', ''))
    if not original_name:
        return f"Error: JSON file doesn't contain 'image' field: {json_path}", 400
    
    mask_path = json_path.parent / f"{json_path.stem}_mask.png"
    original_path = find_original_image(json_path, original_name)
    
    if not original_path or not mask_path.exists():
        return "Error: Required files not found", 404
    
    # Load images
    original = Image.open(original_path).convert('RGB')
    mask = Image.open(mask_path).convert('L')
    
    if mask.size != original.size:
        mask = mask.resize(original.size, Image.Resampling.NEAREST)
    
    # Convert to base64 PNG
    img_buffer = io.BytesIO()
    original.save(img_buffer, format='PNG')
    img_b64 = base64.b64encode(img_buffer.getvalue()).decode()
    
    mask_buffer = io.BytesIO()
    mask.save(mask_buffer, format='PNG')
    mask_b64 = base64.b64encode(mask_buffer.getvalue()).decode()
    
    # Navigation info
    nav_info = {
        'current': editor_state['current_index'] + 1,
        'total': len(editor_state['json_files']) + len(editor_state['image_files']),
        'filename': json_path.name,
        'has_prev': editor_state['current_index'] > 0,
        'has_next': editor_state['current_index'] < (len(editor_state['json_files']) + len(editor_state['image_files']) - 1),
        'mode': 'mask'
    }
    
    return render_template('unified_editor.html',
                         editor_mode='mask',
                         image_data=f"data:image/png;base64,{img_b64}",
                         mask_data=f"data:image/png;base64,{mask_b64}",
                         nav_info=nav_info)

def serve_yolo_editor(img_idx):
    """Serve the YOLO editor for a specific image file"""
    image_path = editor_state['image_files'][img_idx]
    label_path = image_path.with_suffix('.txt')
    
    # Load image
    original = Image.open(image_path).convert('RGB')
    
    # Convert to base64 PNG
    img_buffer = io.BytesIO()
    original.save(img_buffer, format='PNG')
    img_b64 = base64.b64encode(img_buffer.getvalue()).decode()
    
    # Load annotations
    annotations = []
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    annotations.append({
                        'class_id': int(parts[0]),
                        'center_x': float(parts[1]),
                        'center_y': float(parts[2]),
                        'width': float(parts[3]),
                        'height': float(parts[4])
                    })
    
    # Navigation info
    nav_info = {
        'current': editor_state['current_index'] + 1,
        'total': len(editor_state['json_files']) + len(editor_state['image_files']),
        'filename': image_path.name,
        'has_prev': editor_state['current_index'] > 0,
        'has_next': editor_state['current_index'] < (len(editor_state['json_files']) + len(editor_state['image_files']) - 1),
        'mode': 'yolo'
    }
    
    return render_template('unified_editor.html',
                         editor_mode='yolo',
                         image_data=f"data:image/png;base64,{img_b64}",
                         annotations=annotations,
                         nav_info=nav_info)

@app.route('/navigate/<direction>')
def navigate(direction):
    """Navigate to previous or next file"""
    total = len(editor_state['json_files']) + len(editor_state['image_files'])
    
    if direction == 'prev' and editor_state['current_index'] > 0:
        editor_state['current_index'] -= 1
    elif direction == 'next' and editor_state['current_index'] < total - 1:
        editor_state['current_index'] += 1
    
    return index()

@app.route('/save_mask', methods=['POST'])
def save_mask():
    """Save edited segmentation mask"""
    current_idx = editor_state['current_index']
    
    if current_idx >= len(editor_state['json_files']):
        return jsonify({'status': 'error', 'message': 'Not a mask file'})
    
    json_path = editor_state['json_files'][current_idx]
    mask_path = json_path.parent / f"{json_path.stem}_mask.png"
    
    # Receive mask as base64 PNG
    mask_b64 = request.form['maskData']
    mask_bytes = base64.b64decode(mask_b64.split(',')[1] if ',' in mask_b64 else mask_b64)
    mask_img = Image.open(io.BytesIO(mask_bytes)).convert('L')
    
    # Save mask
    mask_img.save(mask_path)
    
    # Create training dataset
    base_path = json_path.parent.parent
    training_dir = base_path / 'training_data'
    images_dir = training_dir / 'images'
    masks_dir = training_dir / 'masks'
    
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    
    # Get original image
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    original_name = json_data.get('image', json_data.get('source_image', ''))
    original_path = find_original_image(json_path, original_name)
    
    if original_path:
        import shutil
        original_filename = original_path.stem
        training_image_path = images_dir / f"{original_filename}.png"
        training_mask_path = masks_dir / f"{original_filename}_mask.png"
        
        shutil.copy2(original_path, training_image_path)
        mask_img.save(training_mask_path)
        
        # Update JSON
        json_data['manually_edited'] = True
        json_data['training_ready'] = True
        json_data['training_image'] = str(training_image_path)
        json_data['training_mask'] = str(training_mask_path)
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
    
    return jsonify({'status': 'success', 'message': 'Mask saved and training dataset created'})

@app.route('/save_yolo', methods=['POST'])
def save_yolo():
    """Save edited YOLO annotations"""
    current_idx = editor_state['current_index']
    json_file_count = len(editor_state['json_files'])
    
    if current_idx < json_file_count:
        return jsonify({'status': 'error', 'message': 'Not a YOLO file'})
    
    image_path = editor_state['image_files'][current_idx - json_file_count]
    label_path = image_path.with_suffix('.txt')
    
    # Receive annotations as JSON
    annotations = request.json.get('annotations', [])
    
    # Save to label file
    with open(label_path, 'w') as f:
        for ann in annotations:
            f.write(f"{ann['class_id']} {ann['center_x']:.6f} {ann['center_y']:.6f} {ann['width']:.6f} {ann['height']:.6f}\n")
    
    return jsonify({'status': 'success', 'message': f'Saved {len(annotations)} annotations'})

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python web_unified_editor.py <output_directory>")
        print("Example: python web_unified_editor.py output/")
        sys.exit(1)
    
    output_dir = Path(sys.argv[1])
    
    if not output_dir.exists():
        print(f"Error: {output_dir} not found")
        sys.exit(1)
    
    # Find all editable files
    json_files, image_files = get_available_files(output_dir)
    
    if not json_files and not image_files:
        print(f"Error: No editable files found in {output_dir}")
        print("Looking for:")
        print("  - *.json files with corresponding *_mask.png (for segmentation)")
        print("  - *.jpg files with corresponding *.txt (for YOLO)")
        sys.exit(1)
    
    editor_state['output_dir'] = str(output_dir)
    editor_state['json_files'] = json_files
    editor_state['image_files'] = image_files
    editor_state['current_index'] = 0
    
    print(f"\n{'='*60}")
    print("🎨 Unified Web-based Editor")
    print(f"{'='*60}")
    print(f"Found {len(json_files)} segmentation masks")
    print(f"Found {len(image_files)} YOLO annotation files")
    print(f"Total files: {len(json_files) + len(image_files)}")
    print(f"\nServer starting on http://localhost:5000")
    print(f"\nIn VSCode:")
    print(f"  1. The PORTS tab should show port 5000")
    print(f"  2. Click the 🌐 icon to open in browser")
    print(f"  3. Or Ctrl+Click: http://localhost:5000")
    print(f"\nNavigation:")
    print(f"  - Use ← → arrow keys or on-screen buttons")
    print(f"  - Auto-switches between mask/YOLO editor")
    print(f"\n{'='*60}")
    print("Press Ctrl+C to stop the server")
    print(f"{'='*60}\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)
