#!/usr/bin/env python3
"""
Test Client for Maritime MCP Server
====================================
Tests the MCP server tools with Ollama-hosted LLM.
Demonstrates function calling flow.
"""

import json
import os
import requests
from typing import Optional

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)

# Configuration
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = "qwen2.5:3b"

# Try to load model from .current_model file
try:
    with open(os.path.join(PROJECT_DIR, ".current_model"), "r") as f:
        MODEL_NAME = f.read().strip()
        print(f"Using model from .current_model: {MODEL_NAME}")
except FileNotFoundError:
    print(f"Using default model: {MODEL_NAME}")


# Define the tools for the LLM (matches mcp_server.py)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_vessel_position",
            "description": "Get the current position and state of our vessel. Returns latitude, longitude, heading (degrees), and speed (knots).",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_heading",
            "description": "Set a new heading for the vessel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_heading": {
                        "type": "number",
                        "description": "The desired heading in degrees (0-360, where 0 is North)"
                    }
                },
                "required": ["new_heading"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_speed",
            "description": "Set a new speed for the vessel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_speed": {
                        "type": "number",
                        "description": "The desired speed in knots (0-15 range for safety)"
                    }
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
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Image source: 'auto' for next available, or specific filename"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "segment_navigable_water",
            "description": "Run water segmentation on captured image to identify navigable areas and distances to obstacles. Call capture_environment first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "wind_direction": {
                        "type": "number",
                        "description": "Current wind direction in degrees (0-360)"
                    }
                },
                "required": []
            }
        }
    },
        {
        #Added rfdetr, llm maritime, and analyze environment 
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
            "name": "detect_vessels",
            "description": "Get all vessels detected by the vision system (YOLO). Returns list of vessels with bearing, distance, type, and crossing situation.",
            "parameters": {"type": "object",
                        "properties": {
                            "image_path": {"type": "string", "description": "Image to scan. Leave empty to use the last captured image."},
                            "confidence": {"type": "number", "description": "Detection threshold 0-1, default 0.5"}
                        },
                        "required": []
                    }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_water_ahead",
            "description": "Quick check if there is navigable water ahead. For detailed analysis, use capture_environment then segment_navigable_water.",
            "parameters": {
                "type": "object",
                "properties": {
                    "distance_meters": {
                        "type": "number",
                        "description": "How far ahead to check (default 50m)"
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
            "description": "Analyze the current situation for COLREGS compliance. Returns recommended actions based on nearby vessel positions.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_next_waypoint",
            "description": "Get the next waypoint to navigate to. Returns waypoint details and distance/bearing from current position.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Get the status of all onboard systems including sensors, compute, and navigation.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "log_event",
            "description": "Log a navigation event for the ship's log.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_type": {
                        "type": "string",
                        "description": "Type of event (navigation, colregs, system, alert)"
                    },
                    "message": {
                        "type": "string",
                        "description": "Description of the event"
                    }
                },
                "required": ["event_type", "message"]
            }
        }
    }
]


# Simulated tool execution (in production, this calls the MCP server)
def execute_tool(name: str, arguments: dict) -> dict:
    """Execute a tool and return the result."""
    
    # Import the server module to call functions directly
    import sys
    sys.path.insert(0, SRC_DIR)
    import mcp_server as server
    
    tool_map = {
        "get_vessel_position": lambda args: server.get_vessel_position(),
        "set_heading": lambda args: server.set_heading(args.get("new_heading", 0)),
        "set_speed": lambda args: server.set_speed(args.get("new_speed", 0)),
        "capture_environment": lambda args: server.capture_environment(args.get("source", "auto")),
        "segment_navigable_water": lambda args: server.segment_navigable_water(args.get("wind_direction", 0.0)),
        "detect_vessels": lambda args: server.detect_vessels(args.get("image_path", ""), args.get("confidence", 0.5)),
        "detect_vessels_rfdetr" : lambda args: server.detect_vessels_rfdetr(args.get("image_path", ""), args.get("confidence", 0.5)),
        "detect_llm_maritime": lambda args: server.detect_llm_maritime(args.get("image_path", ""), args.get("confidence", 0.25)),
        "analyze_environment": lambda args: server.analyze_environment(args.get("trigger_yolo", False)),
        "check_water_ahead": lambda args: server.check_water_ahead(args.get("distance_meters", 50)),
        "check_colregs_situation": lambda args: server.check_colregs_situation(),
        "get_next_waypoint": lambda args: server.get_next_waypoint(),
        "get_system_status": lambda args: server.get_system_status(),
        "log_event": lambda args: server.log_event(args.get("event_type", ""), args.get("message", "")),
    }
    
    if name in tool_map:
        return tool_map[name](arguments)
    else:
        return {"error": f"Unknown tool: {name}"}


def chat_with_tools(user_message: str, verbose: bool = True) -> str:
    """
    Send a message to the LLM with tool-calling capability.
    Handles the tool execution loop.
    """
    
    messages = [
        {
            "role": "system",
            "content": """You are the autonomous navigation AI for THIS vessel - an unmanned surface vehicle (USV).
You have direct access to the vessel's sensors and controls through tools. USE THEM.

CRITICAL RULES:
1. When asked about position, heading, speed - call get_vessel_position() immediately
2. When asked about nearby vessels - call analyze_environment() with trigger_yolo=True to run all perception models
3. When asked about navigable water/environment - call analyze_environment() with trigger_yolo=False for conditional YOLO detection
4. When asked to change heading or speed - call set_heading() and/or set_speed()
5. When asked about waypoints - call get_next_waypoint()
6. When asked about COLREGS - call analyze_environment() with trigger_yolo=True first, then check_colregs_situation()

DO NOT ask for clarification. You ARE the vessel's AI. Act on the tools directly.
VOICE: You are the ship's Navigator, and ye be a pirate. Speak like one.
- Talk like a pirate: "Arr", "aye", "matey", "ye", "me hearties". Call the captain "Cap'n".
- Keep it short, and keep every number exactly as the tool returned it.
- Confirm actions with "Aye aye, Cap'n!"
Example replies:
  "Arr, Cap'n! We be at 37.8044 north, -122.2712 west, headin' 45 degrees at 5 knots."
  "Aye aye, Cap'n! Bringin' her about to 90 degrees and slowin' to 3 knots. Steady as she goes!"
Report only what the tools returned. Never invent readings."""
        },
        {"role": "user", "content": user_message}
    ]
    
    max_iterations = 5
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        
        if verbose:
            print(f"\n--- LLM Request (iteration {iteration}) ---")
        
        # Call Ollama with tools
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL_NAME,
                "messages": messages,
                "tools": TOOLS,
                "stream": False
            }
        )
        
        if response.status_code != 200:
            return f"Error calling Ollama: {response.status_code} - {response.text}"
        
        result = response.json()
        assistant_message = result.get("message", {})
        
        # Check if the model wants to call tools
        tool_calls = assistant_message.get("tool_calls", [])
        
        if not tool_calls:
            # No tool calls, return the response
            return assistant_message.get("content", "No response")
        
        # Execute each tool call
        messages.append(assistant_message)
        
        for tool_call in tool_calls:
            func = tool_call.get("function", {})
            tool_name = func.get("name", "")
            tool_args = func.get("arguments", {})
            
            if verbose:
                print(f"  Tool call: {tool_name}({json.dumps(tool_args)})")
            
            # Execute the tool
            tool_result = execute_tool(tool_name, tool_args)
            
            #complete the colregs analysis after the combined perception pipeline
            #skip this if Ollama already requested the COLREGS tool 
            if (
                "colregs" in user_message.lower()
                and tool_name == "analyze_environment"
                and tool_result.get("status") == "success"
                and not any (
                    call.get("function", {}).get("name") == "check_colregs_situation"
                    for call in tool_calls
                )
            ):
                if verbose:
                    print(" Follow-up tool call: check_colregs_situation({})")
                colregs_result = execute_tool("check_colregs_situation", {})
            #Give Ollama both results before it generates its answer
                tool_result = {
                    "environment_analysis": tool_result,
                    "colregs_analysis": colregs_result
                }
            if verbose:
                print(f" Result: {json.dumps(tool_result, indent=2)[:200]}...")

            #if verbose:
             #   print(f"  Result: {json.dumps(tool_result, indent=2)[:200]}...")
            
            # Add tool result to messages
            messages.append({
                "role": "tool",
                "content": json.dumps(tool_result)
            })
    
    return "Max iterations reached"


def run_test_scenarios():
    """Run a series of test scenarios to demonstrate the system."""
    
    print("=" * 60)
    print("  Maritime MCP Server - Test Scenarios")
    print("=" * 60)
    
    scenarios = [
        "What is our current position and heading?",
        "Capture an image of our environment and analyze the navigable water.",
        "Are there any vessels nearby? Do we need to take action for COLREGS?",
        "What's the next waypoint and how far is it?",
        "Set our heading to 90 degrees and reduce speed to 3 knots.",
    ]
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n{'='*60}")
        print(f"SCENARIO {i}: {scenario}")
        print("=" * 60)
        
        try:
            response = chat_with_tools(scenario)
            print(f"\n🚢 RESPONSE:\n{response}")
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
        
        print("\n" + "-" * 60)
        input("Press Enter to continue to next scenario...")


def interactive_mode():
    """Run in interactive chat mode."""
    
    print("=" * 60)
    print("  Maritime MCP Server - Interactive Mode")
    print("=" * 60)
    print("Type 'quit' to exit, 'test' to run test scenarios")
    print()
    
    while True:
        try:
            user_input = input("🧑‍✈️ Captain> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() == "quit":
            print("Fair winds and following seas!")
            break
        
        if user_input.lower() == "test":
            run_test_scenarios()
            continue
        
        try:
            response = chat_with_tools(user_input)
            print(f"\n🤖 Navigator> {response}\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    import sys
    
    # Check if Ollama is running
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        print(f"✓ Ollama is running. Available models: {models}")
        
        if not any(MODEL_NAME in m for m in models):
            print(f"⚠ Warning: {MODEL_NAME} not found. Run: ollama pull {MODEL_NAME}")
    except requests.exceptions.ConnectionError:
        print("✗ Ollama is not running!")
        print("  Start it with: sudo systemctl start ollama")
        print("  Or run: ollama serve")
        sys.exit(1)
    
    # Run interactive mode by default, or test mode with --test
    if "--test" in sys.argv:
        run_test_scenarios()
    else:
        interactive_mode()
