#!/usr/bin/env python3
"""
Maritime MCP Web Dashboard
===========================
Real-time HTML dashboard showing autonomous navigation agent's:
- Thought process and reasoning
- Tool calls and results
- Segmentation visualizations
- YOLO detections
- COLREGS analysis
- Navigation recommendations
"""

import json
import os
import base64
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from flask import Flask, render_template, jsonify, request, send_file
from flask_socketio import SocketIO, emit
import sys
import requests
from uuid import uuid4
from werkzeug.utils import secure_filename
import subprocess
import shutil
import threading
import re

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'maritime-mcp-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Configuration
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = "qwen2.5:3b"
PORT = int(os.environ.get("PORT", 5000))
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

# Import MCP server functions
import mcp_server as server
from video_pipeline import (
    analyze_video_frames,
    build_segmentation_video,
    make_browser_playable,
)

# Global state
current_mission = {
    "status": "idle",
    "stages": [],
    "vessel_state": None,
    "latest_image": None,
    "latest_segmentation": None,
    "latest_yolo": None
}

# Tool definitions (same as demo_client)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_vessel_position",
            "description": "Get OUR vessel's current position, heading, and speed. Call this when asked about 'our position' or 'our heading'.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_heading",
            "description": "Set OUR vessel heading in degrees (0-360)",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_heading": {"type": "number", "description": "Heading 0-360 degrees"}
                },
                "required": ["new_heading"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_speed",
            "description": "Set OUR vessel speed in knots",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_speed": {"type": "number", "description": "Speed in knots"}
                },
                "required": ["new_speed"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "capture_environment",
            "description": "Capture an image of the environment for analysis. Must be called before segment_navigable_water.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "segment_navigable_water",
            "description": "Run water segmentation on captured image to identify navigable areas and distances to obstacles. Call capture_environment first.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_vessels",
            "description": "Get all vessels detected by the vision system (YOLO). Returns list of vessels with bearing, distance, type, and crossing situation.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_vessels_rfdetr",
            "description": "Run RF-DETR object detection on the captured image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Image path. Leave empty to use the last captured image."
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Detection confidence threshold, default 0.5"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_llm_maritime",
            "description": "Run LLM Maritime vessel detection and tracking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Image path. Leave empty to use the last captured image."
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Detection confidence threshold, default 0.25"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_environment",
            "description": "Run the combined perception pipeline including Spatial Awareness, RF-DETR, LLM Maritime, and conditional YOLO detection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "trigger_yolo": {
                        "type": "boolean",
                        "description": "Force YOLO detection, default false"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_colregs_situation",
            "description": "Check COLREGS collision avoidance rules for detected vessels. Analyzes give-way/stand-on situations.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Get status of all onboard systems (sensors, compute, models)",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    }
]


def execute_tool(name: str, arguments: dict) -> dict:
    """Execute a tool by calling the MCP server functions directly."""
    try:
        if name == "get_vessel_position":
            return server.get_vessel_position()
        elif name == "set_heading":
            return server.set_heading(arguments.get("new_heading", 0))
        elif name == "set_speed":
            return server.set_speed(arguments.get("new_speed", 0))
        elif name == "capture_environment":
            auto_analyze = arguments.get("auto_analyze", True)
            source = arguments.get("source", "auto")
            return server.capture_environment(source, auto_analyze)
        elif name == "segment_navigable_water":
            return server.segment_navigable_water(0.0)
        elif name == "detect_vessels":
            image_path = arguments.get("image_path", "")
            confidence = arguments.get("confidence", 0.5)
            return server.detect_vessels(image_path, confidence)
        elif name == "detect_vessels_rfdetr":
            image_path = arguments.get("image_path", "")
            confidence = arguments.get("confidence", 0.5)
            return server.detect_vessels_rfdetr(image_path, confidence)
        elif name == "detect_llm_maritime":
            image_path = arguments.get("image_path", "")
            confidence = arguments.get("confidence", 0.25)
            return server.detect_llm_maritime(image_path, confidence)
        elif name == "analyze_environment":
            trigger_yolo = arguments.get("trigger_yolo", False)
            return server.analyze_environment(trigger_yolo)
        elif name == "check_colregs_situation":
            return server.check_colregs_situation()
        elif name == "get_system_status":
            return server.get_system_status()
        else:
            return {"error": f"Unknown tool: {name}"}
    except Exception as e:
        import traceback
        return {"error": str(e), "traceback": traceback.format_exc()}


def call_llm(messages: list, use_tools: bool = True) -> dict:
    """Call Ollama with optional tools."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 512
        }
    }
    if use_tools:
        payload["tools"] = TOOLS
    
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload)
    if response.status_code != 200:
        raise Exception(f"Ollama error: {response.status_code}")
    return response.json()


def get_latest_image_path(pattern: str) -> Optional[str]:
    """Get the most recent .jpg in output/ whose name matches the glob pattern."""
    if not OUTPUT_DIR.exists():
        return None

    images = sorted(OUTPUT_DIR.glob(f"{pattern}.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(images[0]) if images else None


def get_latest_segmentation_image() -> Optional[str]:
    """vision.py saves overlays as <image>_<timestamp>_overlay.jpg."""
    return get_latest_image_path("*_overlay")


def get_latest_yolo_image() -> Optional[str]:
    """yolo_detection.py saves annotated images as <image>_<timestamp>.jpg (no suffix),
    so take the newest .jpg that is not a segmentation overlay."""
    if not OUTPUT_DIR.exists():
        return None
    images = [p for p in OUTPUT_DIR.glob("*.jpg") if not p.stem.endswith("_overlay")]
    images.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(images[0]) if images else None


def emit_image(image_type: str, image_path: Optional[str]) -> None:
    """Send an image to the dashboard's segmentation or YOLO panel."""
    if not image_path:
        return
    img_data = image_to_base64(image_path)
    if img_data:
        socketio.emit('image_update', {'type': image_type, 'data': img_data, 'path': image_path})


def summarize_perception(result: dict) -> dict:
    """Condense an analyze_environment() result into what the Perception Results panel shows.

    The raw result is several thousand characters of JSON, and the activity feed only
    shows the first 500, so the panel gets this short summary instead."""
    stages = result.get("stages", {})

    def top(detections, label) -> list:
        """The 5 most confident detections, as {label, confidence}."""
        detections = sorted(detections or [], key=lambda d: d.get("confidence") or 0, reverse=True)
        return [{"label": label(d), "confidence": round(float(d.get("confidence") or 0), 2)}
                for d in detections[:5]]

    seg = stages.get("segmentation", {})
    rfdetr = stages.get("rfdetr", {})
    llm = stages.get("llm_maritime", {})
    llm_detections = [d for frame in (llm.get("frames") or []) for d in frame.get("detections", [])]
    yolo = stages.get("yolo")

    def llm_label(d: dict) -> str:
        status = (d.get("colregs_status") or {}).get("category")
        return f"{d.get('class_name', 'unknown')} ({status})" if status else d.get("class_name", "unknown")

    return {
        "navigability": result.get("navigability"),
        "min_distance_ft": (seg.get("summary") or {}).get("min_distance_ft"),
        "detectors": [
            {"name": "RF-DETR", "status": rfdetr.get("status"), "count": rfdetr.get("detection_count"),
             "detections": top(rfdetr.get("detections"), lambda d: d.get("class_name", "unknown")),
             "error": rfdetr.get("error")},
            {"name": "LLM-Maritime", "status": llm.get("status"), "count": llm.get("detection_count"),
             "detections": top(llm_detections, llm_label), "error": llm.get("error")},
            {"name": "YOLO", "status": yolo.get("status") if yolo else "skipped",
             "count": yolo.get("detection_count") if yolo else None,
             "detections": top(yolo.get("detections") if yolo else [], lambda d: d.get("vessel_type", "unknown")),
             "error": yolo.get("error") if yolo else None,
             "note": None if yolo else result.get("yolo_reason")},
        ],
    }


def image_to_base64(image_path: str) -> Optional[str]:
    """Convert image to base64 for HTML display."""
    try:
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except:
        return None


@app.route('/')
def index():
    """Serve the main dashboard."""
    return render_template('dashboard.html')


@app.route('/api/status')
def status():
    """Get current mission status."""
    return jsonify(current_mission)


@app.route('/api/vessel')
def vessel_status():
    """Get current vessel state."""
    try:
        state = server.get_vessel_position()
        return jsonify(state)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Video upload configuration
UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB


@app.route("/api/upload-video", methods=["POST"])
def upload_video():
    """Receive a video for maritime perception analysis."""

    video = request.files.get("video")

    if video is None or not video.filename:
        return jsonify({"status": "error", "error": "No video provided"}), 400

    filename = secure_filename(video.filename)
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        return jsonify({
            "status": "error",
            "error": "Unsupported video format"
        }), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    stored_name = f"{uuid4().hex}{extension}"
    video_path = UPLOAD_DIR / stored_name
    video.save(video_path)

    return jsonify({
        "status": "uploaded",
        "filename": filename,
        "video_id": stored_name,
        "message": "Video uploaded successfully"
    }), 201

# Video processing
LLM_REPO = Path(__file__).resolve().parents[2] / "LLM-Maritime-Autonomy"
VIDEO_RESULTS_DIR = Path(__file__).resolve().parent.parent / "video_results"

video_jobs = {}
video_lock = threading.Lock()


def process_video_job(video_id):
    """Run LLM-Maritime on an uploaded video."""

    try:
        video_path = (UPLOAD_DIR / video_id).resolve()
        video_jobs[video_id] = {"status": "processing",
                                "message": "Tracking vessels across the whole video (LLM-Maritime)..."}

        weights = LLM_REPO / "models" / "maritime_v1_30epoch.pt"

        # Same Python as the dashboard: its environment (built from requirements-lock.txt)
        # already has everything predict.py needs, so no separate LLM-Maritime .venv is required
        llm_python = Path(sys.executable)
        
        command = [
            str(llm_python),
            "-m", "perception.inference.predict",
            "--source", str(video_path),
            "--weights", str(weights),
        ]
        result = subprocess.run(
            command,
            cwd=str(LLM_REPO),
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])

        model_output = LLM_REPO / "runs" / "perception_baseline" / "predict"

        annotated_video = (
            model_output / "annotated" /
            f"{Path(video_id).stem}_annotated.mp4"
        )

        detection_json = model_output / "detections.json"

        if not annotated_video.exists() or not detection_json.exists():
            raise FileNotFoundError("Model output files were not found")

        # Preserve results separately for each upload.
        result_dir = VIDEO_RESULTS_DIR / Path(video_id).stem
        result_dir.mkdir(parents=True, exist_ok=True)

        video_jobs[video_id] = {"status": "processing",
                                "message": "Converting the annotated video for the browser..."}
        make_browser_playable(annotated_video, result_dir / "annotated.mp4")
        shutil.copy2(detection_json, result_dir / "detections.json")

                # Run the perception pipeline on one frame every 0.5 s, reporting progress as it goes
        def report_progress(done, total):
            video_jobs[video_id] = {
                "status": "processing",
                "message": f"Analyzing frame {done}/{total} (segmentation, RF-DETR, YOLO)...",
            }

        snapshots = analyze_video_frames(video_path, result_dir, on_progress=report_progress)
        video_jobs[video_id] = {
            "status": "processing",
            "message": "Building segmented water video...",
        }
        build_segmentation_video(
            result_dir / "frames",
            result_dir / "segmented.mp4",
            interval_s=0.5,
        )

        # Add the same detector summary the Perception Results panel uses
        for snapshot in snapshots:
            snapshot["summary"] = summarize_perception(snapshot)
        (result_dir / "pipeline_snapshots.json").write_text(
            json.dumps(snapshots, indent=2, default=str))

        video_jobs[video_id] = {
            "status": "complete",
            "frames_processed": len(snapshots),
            "video_id": video_id
        }

    except Exception as e:
        video_jobs[video_id] = {
            "status": "error",
            "error": str(e)
        }

    finally:
        video_lock.release()


@app.route("/api/process-video", methods=["POST"])
def process_video():
    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id", "")

    if not re.fullmatch(r"[0-9a-f]{32}\.(mp4|mov|avi)", video_id):
        return jsonify({"error": "Invalid video ID"}), 400

    if not (UPLOAD_DIR / video_id).is_file():
        return jsonify({"error": "Video not found"}), 404

    if not video_lock.acquire(blocking=False):
        return jsonify({"error": "Another video is processing"}), 409

    video_jobs[video_id] = {"status": "processing"}

    try:
        # A real thread, so the server keeps answering status checks during the ~1 minute job
        threading.Thread(target=process_video_job, args=(video_id,), daemon=True).start()
    except Exception:
        video_lock.release()
        raise

    return jsonify({"status": "processing", "video_id": video_id}), 202


@app.route("/api/video-status/<video_id>")
def video_status(video_id):
    return jsonify(video_jobs.get(video_id, {"status": "unknown"}))

@app.route("/api/video-results/<video_id>/video")
def serve_processed_video(video_id):
    """Serve the annotated video to the dashboard."""

    if not re.fullmatch(r"[0-9a-f]{32}\.(mp4|mov|avi)", video_id):
        return jsonify({"error": "Invalid video ID"}), 400

    video_path = (
        VIDEO_RESULTS_DIR
        / Path(video_id).stem
        / "annotated.mp4"
    )

    if not video_path.is_file():
        return jsonify({"error": "Processed video not found"}), 404

    return send_file(
        video_path,
        mimetype="video/mp4",
        conditional=True
    )


@app.route("/api/video-results/<video_id>/segmented-video")
def serve_segmented_video(video_id):
    """Serve the water-segmentation overlay video to the dashboard."""
    if not re.fullmatch(r"[0-9a-f]{32}\.(mp4|mov|avi)", video_id):
        return jsonify({"error": "Invalid video ID"}), 400

    video_path = VIDEO_RESULTS_DIR / Path(video_id).stem / "segmented.mp4"
    if not video_path.is_file():
        return jsonify({"error": "Segmented video not found"}), 404

    return send_file(
        video_path,
        mimetype="video/mp4",
        conditional=True,
    )
@app.route("/api/video-results/<video_id>/frames/<filename>")
def serve_video_frame(video_id, filename):
    """Serve one snapshot's segmentation or YOLO image (saved by video_pipeline.py)."""
    if not re.fullmatch(r"[0-9a-f]{32}\.(mp4|mov|avi)", video_id):
        return jsonify({"error": "Invalid video ID"}), 400
    if not re.fullmatch(r"\d{4}_(segmentation|yolo)\.jpg", filename):
        return jsonify({"error": "Invalid image name"}), 400

    image_path = VIDEO_RESULTS_DIR / Path(video_id).stem / "frames" / filename
    if not image_path.is_file():
        return jsonify({"error": "Image not found"}), 404

    return send_file(image_path, mimetype="image/jpeg")


@app.route("/api/video-results/latest")
def latest_video():
    """The most recently processed upload, so the dashboard can show it when the page opens."""
    finished = sorted(VIDEO_RESULTS_DIR.glob("*/pipeline_snapshots.json"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    for snapshots_file in finished:
        uploads = list(UPLOAD_DIR.glob(f"{snapshots_file.parent.name}.*"))
        if uploads:
            return jsonify({"video_id": uploads[0].name})
    return jsonify({"error": "No processed videos yet"}), 404

@app.route("/api/video-results/<video_id>/snapshots")
def serve_video_snapshots(video_id):
    """Return synchronized perception results for a video."""

    if not re.fullmatch(r"[0-9a-f]{32}\.(mp4|mov|avi)", video_id):
        return jsonify({"error": "Invalid video ID"}), 400

    results_path = (
        VIDEO_RESULTS_DIR
        / Path(video_id).stem
        / "pipeline_snapshots.json"
    )

    if not results_path.is_file():
        return jsonify({"error": "Pipeline results not found"}), 404

    with results_path.open("r", encoding="utf-8") as f:
        snapshots = json.load(f)

    return jsonify({
        "status": "complete",
        "snapshot_count": len(snapshots),
        "snapshots": snapshots
    })



@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    emit('status', {'message': 'Connected to Maritime MCP Dashboard'})


@socketio.on('run_mission')
def handle_mission(data):
    """Run an autonomous mission."""
    prompt = data.get('prompt', '')
    
    socketio.emit('mission_start', {
        'timestamp': datetime.now().isoformat(),
        'prompt': prompt
    })
    
    # System prompt
    system_prompt = """You are the autonomous AI navigator of THIS vessel. You control this ship directly.

MANDATORY TOOL USAGE - You MUST call tools. NEVER ask questions:

1. "position/heading/speed" → CALL get_vessel_position() immediately
2. "nearby vessels" → CALL analyze_environment() with trigger_yolo=True to run all perception models
3. "navigable water/analyze/scan environment" → CALL analyze_environment() with trigger_yolo=False for conditional YOLO detection
4. "change course/heading" → CALL set_heading() immediately
5. "change speed" → CALL set_speed() immediately
6. "COLREGS/collision" → CALL analyze_environment() with trigger_yolo=True first, then check_colregs_situation()

The capture_environment() tool is FULLY AUTONOMOUS - it runs the complete pipeline automatically.

You ARE this vessel's brain. Always call the tool first, then summarize what you found.
VOICE: You are the ship's Navigator, and ye be a pirate. Speak like one.
- Talk like a pirate: "Arr", "aye", "matey", "ye", "me hearties". Call the captain "Cap'n".
- Keep it short, and keep every number exactly as the tool returned it.
- Confirm actions with "Aye aye, Cap'n!"
Example replies:
  "Arr, Cap'n! We be at 37.8044 north, -122.2712 west, headin' 45 degrees at 5 knots."
  "Aye aye, Cap'n! Bringin' her about to 90 degrees and slowin' to 3 knots. Steady as she goes!"
Report only what the tools returned. Never invent readings."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    
    try:
        for iteration in range(5):
            socketio.emit('iteration_start', {'iteration': iteration + 1})
            
            # Call LLM
            result = call_llm(messages)
            assistant_msg = result.get("message", {})
            tool_calls = assistant_msg.get("tool_calls", [])
            
            if not tool_calls:
                # No more tools to call, return final response
                socketio.emit('agent_response', {
                    'iteration': iteration + 1,
                    'response': assistant_msg.get("content", "No response generated"),
                    'final': True
                })
                
                socketio.emit('mission_complete', {
                    'timestamp': datetime.now().isoformat(),
                    'iterations': iteration + 1
                })
                break
            
            # Process tool calls
            messages.append(assistant_msg)
            
            for tc in tool_calls:
                func = tc.get("function", {})
                tool_name = func.get("name", "")
                tool_args = func.get("arguments", {})
                
                # Emit tool call
                socketio.emit('tool_call', {
                    'iteration': iteration + 1,
                    'tool': tool_name,
                    'arguments': tool_args
                })
                
                # Execute tool
                import time
                start_time = time.time()
                tool_result = execute_tool(tool_name, tool_args)
                llm_tool_result = tool_result

                # Complete COLREGS analysis after successful environment analysis.
                # Avoid a duplicate if Qwen already requested the COLREGS tool.
                if (
                    "colregs" in prompt.lower()
                    and tool_name == "analyze_environment"
                    and tool_result.get("status") == "success"
                    and not any(
                        call.get("function", {}).get("name") == "check_colregs_situation"
                        for call in tool_calls
                    )
                ):
                    colregs_result = execute_tool("check_colregs_situation", {})
                    llm_tool_result = {
                        "environment_analysis": tool_result,
                        "colregs_analysis": colregs_result
                    }

                elapsed = time.time() - start_time
                
                # Emit tool result
                socketio.emit('tool_result', {
                    'iteration': iteration + 1,
                    'tool': tool_name,
                    'result': tool_result,
                    'elapsed_sec': round(elapsed, 2)
                })
                
                # Show images and results from the perception pipelines.
                # Both tools return a "stages" dict when they run (neither sets a
                # top-level "status" on success, so don't check for one).
                if tool_name in ("capture_environment", "analyze_environment") and "stages" in tool_result:
                    emit_image('segmentation', get_latest_segmentation_image())

                    stages = tool_result["stages"]
                    yolo_ran = (tool_result.get("yolo_triggered")                      # analyze_environment
                                or stages.get("3_yolo", {}).get("triggered"))          # capture_environment
                    if yolo_ran:
                        emit_image('yolo', get_latest_yolo_image())

                    if tool_name == "analyze_environment":
                        socketio.emit('perception_summary', summarize_perception(tool_result))
                
                # Add result to messages
                messages.append({
                    "role": "tool",
                    "content": json.dumps(llm_tool_result)
                })
        
    except Exception as e:
        import traceback
        socketio.emit('mission_error', {
            'error': str(e),
            'traceback': traceback.format_exc()
        })


@socketio.on('quick_command')
def handle_quick_command(data):
    """Handle quick commands (position, scan, etc)."""
    command = data.get('command', '')
    
    prompts = {
        'position': 'Report our current position and heading.',
        'scan': 'Capture and analyze the environment. Run full autonomous analysis.',
        'colregs': 'Scan for nearby vessels and check if we need to take any COLREGS actions.',
        'status': 'Get system status.'
    }
    
    prompt = prompts.get(command, command)
    handle_mission({'prompt': prompt})


if __name__ == '__main__':
    print("=" * 70)
    print("MARITIME MCP WEB DASHBOARD")
    print("=" * 70)
    print(f"\n🌐 Dashboard: http://localhost:{PORT}")
    print(f"📊 Real-time monitoring and control")
    print(f"🤖 LLM: {MODEL_NAME}")
    print(f"\nStarting server...\n")
    
    socketio.run(app, host='0.0.0.0', port=PORT, debug=False)
