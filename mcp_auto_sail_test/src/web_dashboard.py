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
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import sys
import requests

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'maritime-mcp-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Configuration
OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:3b"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

# Import MCP server functions
import mcp_server as server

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
            "description": "Capture camera image and run full autonomous analysis: segmentation → edge detection → YOLO (if needed) → COLREGS. This is the primary perception tool.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "segment_navigable_water",
            "description": "Analyze water segmentation from the most recently captured image. Call capture_environment first.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_vessels",
            "description": "Run YOLO to detect vessels near OUR position. Call this when asked about nearby vessels or vessels in vicinity.",
            "parameters": {"type": "object", "properties": {}, "required": []}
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


def get_latest_image_path(pattern: str = "seg_overlay") -> Optional[str]:
    """Get the most recent image matching pattern."""
    if not OUTPUT_DIR.exists():
        return None
    
    images = sorted(OUTPUT_DIR.glob(f"{pattern}*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(images[0]) if images else None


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
2. "analyze/scan/capture environment" → CALL capture_environment() immediately  
3. "change course/heading" → CALL set_heading() immediately
4. "change speed" → CALL set_speed() immediately
5. "COLREGS/collision/vessels" → CALL check_colregs_situation() immediately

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
                elapsed = time.time() - start_time
                
                # Emit tool result
                socketio.emit('tool_result', {
                    'iteration': iteration + 1,
                    'tool': tool_name,
                    'result': tool_result,
                    'elapsed_sec': round(elapsed, 2)
                })
                
                # Check for images to display
                if tool_name == "capture_environment" and tool_result.get("status") == "success":
                    # Get the latest segmentation overlay
                    seg_overlay = get_latest_image_path("seg_overlay")
                    if seg_overlay:
                        img_data = image_to_base64(seg_overlay)
                        if img_data:
                            socketio.emit('image_update', {
                                'type': 'segmentation',
                                'data': img_data,
                                'path': seg_overlay
                            })
                    
                    # Check for YOLO annotated image
                    if tool_result.get("stages", {}).get("3_yolo", {}).get("triggered"):
                        yolo_image = get_latest_image_path("yolo")
                        if yolo_image:
                            img_data = image_to_base64(yolo_image)
                            if img_data:
                                socketio.emit('image_update', {
                                    'type': 'yolo',
                                    'data': img_data,
                                    'path': yolo_image
                                })
                
                # Add result to messages
                messages.append({
                    "role": "tool",
                    "content": json.dumps(tool_result)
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
        'colregs': 'Check if we need to take any COLREGS actions.',
        'status': 'Get system status.'
    }
    
    prompt = prompts.get(command, command)
    handle_mission({'prompt': prompt})


if __name__ == '__main__':
    print("=" * 70)
    print("MARITIME MCP WEB DASHBOARD")
    print("=" * 70)
    print(f"\n🌐 Dashboard: http://localhost:5000")
    print(f"📊 Real-time monitoring and control")
    print(f"🤖 LLM: {MODEL_NAME}")
    print(f"\nStarting server...\n")
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
