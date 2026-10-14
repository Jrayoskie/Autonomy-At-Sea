#!/usr/bin/env python3
"""
Maritime MCP Monitor Dashboard
================================
Passive monitoring dashboard that displays the autonomous agent's activity.
Shows what the agent is doing in real-time without human intervention.
Monitors log files and output directory for updates.
"""

import json
import base64
import time
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO
import threading
import sys

sys.path.insert(0, '/home/jetson/projects/jetson-mcp-maritime/src')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'maritime-mcp-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Configuration
OUTPUT_DIR = Path("/home/jetson/projects/jetson-mcp-maritime/output")
CAPTURE_LOG = Path("/home/jetson/projects/jetson-mcp-maritime/capture_log.json")

# Import MCP server for status
import mcp_server as server

# Monitoring state
last_image_time = {}
last_capture_count = 0
monitoring = True


def image_to_base64(image_path: str) -> Optional[str]:
    """Convert image to base64 for HTML display."""
    try:
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except:
        return None


def get_latest_images():
    """Get the most recent segmentation and YOLO images."""
    if not OUTPUT_DIR.exists():
        return None, None
    
    seg_images = sorted(OUTPUT_DIR.glob("seg_overlay*.jpg"), 
                       key=lambda p: p.stat().st_mtime, reverse=True)
    yolo_images = sorted(OUTPUT_DIR.glob("yolo_*.jpg"), 
                        key=lambda p: p.stat().st_mtime, reverse=True)
    
    seg_path = str(seg_images[0]) if seg_images else None
    yolo_path = str(yolo_images[0]) if yolo_images else None
    
    return seg_path, yolo_path


def get_latest_segmentation_result():
    """Get the most recent segmentation JSON result."""
    if not OUTPUT_DIR.exists():
        return None
    
    json_files = sorted(OUTPUT_DIR.glob("seg_*.json"), 
                       key=lambda p: p.stat().st_mtime, reverse=True)
    
    if json_files:
        try:
            with open(json_files[0]) as f:
                return json.load(f)
        except:
            pass
    return None


def monitor_system():
    """Background thread that monitors system activity."""
    global last_image_time, last_capture_count, monitoring
    
    while monitoring:
        try:
            # Check for new images
            seg_path, yolo_path = get_latest_images()
            
            # Check segmentation image
            if seg_path:
                mtime = os.path.getmtime(seg_path)
                if seg_path not in last_image_time or last_image_time[seg_path] != mtime:
                    last_image_time[seg_path] = mtime
                    img_data = image_to_base64(seg_path)
                    if img_data:
                        # Get associated JSON data
                        seg_result = get_latest_segmentation_result()
                        socketio.emit('new_segmentation', {
                            'timestamp': datetime.now().isoformat(),
                            'image': img_data,
                            'path': str(seg_path),
                            'data': seg_result
                        })
            
            # Check YOLO image
            if yolo_path:
                mtime = os.path.getmtime(yolo_path)
                if yolo_path not in last_image_time or last_image_time[yolo_path] != mtime:
                    last_image_time[yolo_path] = mtime
                    img_data = image_to_base64(yolo_path)
                    if img_data:
                        socketio.emit('new_yolo_detection', {
                            'timestamp': datetime.now().isoformat(),
                            'image': img_data,
                            'path': str(yolo_path)
                        })
            
            # Check capture log for activity
            if CAPTURE_LOG.exists():
                try:
                    with open(CAPTURE_LOG) as f:
                        log_data = json.load(f)
                        capture_count = len(log_data.get('capture_history', []))
                        
                        if capture_count > last_capture_count:
                            last_capture_count = capture_count
                            recent = log_data['capture_history'][-1]
                            socketio.emit('new_capture', {
                                'timestamp': recent.get('timestamp'),
                                'filename': recent.get('filename'),
                                'total_captures': capture_count
                            })
                except:
                    pass
            
            # Get current vessel status
            try:
                vessel_state = server.get_vessel_position()
                socketio.emit('vessel_update', vessel_state)
            except:
                pass
            
        except Exception as e:
            print(f"Monitor error: {e}")
        
        time.sleep(2)  # Check every 2 seconds


@app.route('/')
def index():
    """Serve the monitoring dashboard."""
    return render_template('monitor.html')


@app.route('/api/status')
def status():
    """Get current system status."""
    seg_path, yolo_path = get_latest_images()
    seg_result = get_latest_segmentation_result()
    
    return jsonify({
        'latest_segmentation': str(seg_path) if seg_path else None,
        'latest_yolo': str(yolo_path) if yolo_path else None,
        'segmentation_data': seg_result,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/vessel')
def vessel_status():
    """Get current vessel state."""
    try:
        state = server.get_vessel_position()
        return jsonify(state)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/latest_images')
def latest_images():
    """Get the latest images as base64."""
    seg_path, yolo_path = get_latest_images()
    
    result = {}
    if seg_path:
        result['segmentation'] = {
            'path': str(seg_path),
            'data': image_to_base64(seg_path),
            'timestamp': datetime.fromtimestamp(os.path.getmtime(seg_path)).isoformat()
        }
    
    if yolo_path:
        result['yolo'] = {
            'path': str(yolo_path),
            'data': image_to_base64(yolo_path),
            'timestamp': datetime.fromtimestamp(os.path.getmtime(yolo_path)).isoformat()
        }
    
    return jsonify(result)


if __name__ == '__main__':
    print("=" * 70)
    print("MARITIME MCP MONITORING DASHBOARD")
    print("=" * 70)
    print("\n📊 Passive monitoring of autonomous agent activity")
    print(f"🌐 Dashboard: http://localhost:5000")
    print(f"👁️  Monitoring: {OUTPUT_DIR}")
    print(f"\nDisplays:")
    print("  • Real-time segmentation results")
    print("  • YOLO vessel detections")
    print("  • Capture activity")
    print("  • Vessel status")
    print("\n⚠️  This is a DISPLAY ONLY dashboard")
    print("   Run demo_client.py separately to see activity\n")
    print("Starting monitor thread...")
    
    # Start monitoring thread
    monitor_thread = threading.Thread(target=monitor_system, daemon=True)
    monitor_thread.start()
    
    print("Starting server...\n")
    
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=False)
    finally:
        monitoring = False
