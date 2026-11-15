#!/usr/bin/env python3
"""
Demo Client for Maritime MCP Server
====================================
Optimized for demonstrations with FunctionGemma.
Uses direct prompting to ensure reliable tool calls.
"""

import json
import os
import requests
import sys
import time

# Configuration
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = "qwen2.5:3b"

# ANSI colors for demo
class Colors:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    END = '\033[0m'

def cprint(color, text):
    print(f"{color}{text}{Colors.END}")

# Define tools - simplified for reliable calling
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
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mcp_server as server
    
    try:
        if name == "get_vessel_position":
            return server.get_vessel_position()
        elif name == "set_heading":
            return server.set_heading(arguments.get("new_heading", 0))
        elif name == "set_speed":
            return server.set_speed(arguments.get("new_speed", 0))
        elif name == "capture_environment":
            # Use autonomous mode by default
            auto_analyze = arguments.get("auto_analyze", True)
            source = arguments.get("source", "auto")
            return server.capture_environment(source, auto_analyze)
        elif name == "segment_navigable_water":
            return server.segment_navigable_water(0.0)
        elif name == "detect_vessels":
            # Use detect_vessels with optional arguments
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
        return {"error": str(e)}


def call_llm(messages: list, use_tools: bool = True) -> dict:
    """Call Ollama with optional tools."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.1,  # Lower temperature for more deterministic responses
            "num_predict": 512
        }
    }
    if use_tools:
        payload["tools"] = TOOLS
    
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload)
    if response.status_code != 200:
        raise Exception(f"Ollama error: {response.status_code}")
    return response.json()


def run_with_tools(user_prompt: str, show_thinking: bool = True) -> str:
    """Run a prompt through the LLM with tool calling loop."""
    
    # Strong system prompt to encourage tool use
    system_prompt = """You are the autonomous AI navigator of THIS vessel. You control this ship directly.

MANDATORY TOOL USAGE - You MUST call tools. NEVER ask questions:

1. "position/heading/speed" → CALL get_vessel_position() immediately
2. "nearby vessels" → CALL analyze_environment() with trigger_yolo=True to run all perception models
3. "navigable water/analyze/scan environment" → CALL analyze_environment() with trigger_yolo=False for conditional YOLO detection
4. "change course/heading" → CALL set_heading() immediately
5. "change speed" → CALL set_speed() immediately
6. "COLREGS/collision" → CALL analyze_environment() with trigger_yolo=True first, then check_colregs_situation()

The capture_environment() tool is FULLY AUTONOMOUS:
- Selects image automatically
- Runs segmentation automatically  
- Triggers YOLO if needed (edge detection decides)
- Analyzes COLREGS automatically
- Returns complete navigation recommendations

You ARE this vessel's brain. "Our position" means YOUR position. "Our heading" means YOUR heading.
The sensors are YOUR sensors. The cameras are YOUR cameras.

DO NOT ask "which vessel?" - YOU are the vessel.
DO NOT ask "which location?" - YOUR location.
DO NOT say "I don't have that information" - CALL THE TOOL to get it.

Always call the tool first, then summarize what you found.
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
        {"role": "user", "content": user_prompt}
    ]
    
    for iteration in range(5):
        if show_thinking:
            cprint(Colors.CYAN, f"  [Iteration {iteration + 1}]")
        
        result = call_llm(messages)
        assistant_msg = result.get("message", {})
        tool_calls = assistant_msg.get("tool_calls", [])
        
        if not tool_calls:
            # No more tools to call, return final response
            return assistant_msg.get("content", "No response generated")
        
        # Process tool calls
        messages.append(assistant_msg)
        
        for tc in tool_calls:
            func = tc.get("function", {})
            tool_name = func.get("name", "")
            tool_args = func.get("arguments", {})
            
            if show_thinking:
                cprint(Colors.YELLOW, f"  → Calling: {tool_name}({json.dumps(tool_args)})")
            
            # Execute the tool
            start = time.time()
            tool_result = execute_tool(tool_name, tool_args)

            # Complete COLREGS analysis after successful environment analysis.
            # Avoid a duplicate if Qwen already requested the COLREGS tool.
            if (
                "colregs" in user_prompt.lower()
                and tool_name == "analyze_environment"
                and tool_result.get("status") == "success"
                and not any(
                    call.get("function", {}).get("name") == "check_colregs_situation"
                    for call in tool_calls
                )
            ):
                if show_thinking:
                    cprint(Colors.YELLOW, "  -> Follow-up: check_colregs_situation({})")

                colregs_result = execute_tool("check_colregs_situation", {})
                tool_result = {
                    "environment_analysis": tool_result,
                    "colregs_analysis": colregs_result
                }

            elapsed = time.time() - start
            
            if show_thinking:
                result_preview = json.dumps(tool_result)[:150]
                cprint(Colors.GREEN, f"  ← Result ({elapsed:.1f}s): {result_preview}...")
            
            messages.append({
                "role": "tool",
                "content": json.dumps(tool_result)
            })
    
    return "Max iterations reached"


def demo_scenario(title: str, prompt: str):
    """Run a demo scenario with nice formatting."""
    print()
    cprint(Colors.BOLD + Colors.BLUE, "=" * 60)
    cprint(Colors.BOLD + Colors.BLUE, f"  {title}")
    cprint(Colors.BOLD + Colors.BLUE, "=" * 60)
    cprint(Colors.CYAN, f"\n📣 Command: \"{prompt}\"\n")
    
    try:
        response = run_with_tools(prompt)
        cprint(Colors.GREEN, f"\n🚢 Navigator Response:")
        print(f"   {response}\n")
    except Exception as e:
        cprint(Colors.RED, f"\n❌ Error: {e}\n")


def run_demo():
    """Run the full demonstration in autonomous mode (no user interaction)."""
    cprint(Colors.BOLD, "\n" + "=" * 60)
    cprint(Colors.BOLD, "  MARITIME AUTONOMOUS NAVIGATION DEMO")
    cprint(Colors.BOLD, "  Jetson Orin Nano + Ollama + FunctionGemma")
    cprint(Colors.BOLD, "=" * 60)
    
    print("\nThis demo shows LLM-based autonomous navigation with:")
    print("  • Real-time vessel position and control")
    print("  • U-Net water segmentation")
    print("  • Autonomous YOLO triggering based on edge detection")
    print("  • COLREGS vessel classification and collision avoidance")
    print("  • MCP tool calling for full autonomy")
    print("\n  NEW: capture_environment() now runs the FULL autonomous pipeline!")
    print("       (capture → segment → edge detect → YOLO if needed → COLREGS)")
    print("\nRunning fully autonomous demo...\n")
    
    import time
    time.sleep(2)  # Brief pause for readability
    
    # Demo 1: Position Check
    demo_scenario(
        "DEMO 1: Vessel Status",
        "Report our current position and heading."
    )
    time.sleep(1)
    
    # Demo 2: Autonomous Environment Analysis with YOLO
    demo_scenario(
        "DEMO 2: Autonomous Perception Pipeline", 
        "Capture and analyze the environment. Run full autonomous analysis including vessel detection if needed."
    )
    time.sleep(1)
    
    # Demo 3: Another Environment Sample
    demo_scenario(
        "DEMO 3: Continuous Monitoring",
        "Capture and analyze another environmental sample."
    )
    time.sleep(1)
    
    # Demo 4: Course Change
    demo_scenario(
        "DEMO 4: Navigation Command",
        "Turn to heading 270 and set speed to 5 knots."
    )
    time.sleep(1)
    
    # Demo 5: COLREGS Check
    demo_scenario(
        "DEMO 5: COLREGS Compliance",
        "Check if we need to take any COLREGS actions."
    )
    
    cprint(Colors.BOLD + Colors.GREEN, "\n" + "=" * 60)
    cprint(Colors.BOLD + Colors.GREEN, "  DEMO COMPLETE")
    cprint(Colors.BOLD + Colors.GREEN, "=" * 60 + "\n")


def interactive_mode():
    """Interactive chat mode."""
    cprint(Colors.BOLD, "\n  Maritime Navigator - Interactive Mode")
    cprint(Colors.BOLD, "  " + "-" * 40)
    print("  Commands: 'demo' for full demo, 'quit' to exit\n")
    
    while True:
        try:
            user_input = input(f"{Colors.CYAN}Captain> {Colors.END}").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("Fair winds!")
            break
        if user_input.lower() == "demo":
            run_demo()
            continue
        
        try:
            response = run_with_tools(user_input)
            cprint(Colors.GREEN, f"\n🚢 {response}\n")
        except Exception as e:
            cprint(Colors.RED, f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    # Check Ollama
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        if not any(MODEL_NAME in m for m in models):
            cprint(Colors.RED, f"⚠ {MODEL_NAME} not found. Run: ollama pull {MODEL_NAME}")
            sys.exit(1)
        cprint(Colors.GREEN, f"✓ Ollama ready with {MODEL_NAME}")
    except:
        cprint(Colors.RED, "✗ Ollama not running!")
        sys.exit(1)
    
    if "--demo" in sys.argv:
        run_demo()
    else:
        interactive_mode()
