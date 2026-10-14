#!/usr/bin/env python3
"""
Simple test to trigger autonomous capture for monitoring dashboard.
Run this in a separate terminal while web_monitor.py is running.
"""
import sys
sys.path.insert(0, '/home/jetson/projects/jetson-mcp-maritime/src')
import mcp_server as server

print("\n" + "="*60)
print("AUTONOMOUS CAPTURE TEST")
print("="*60)
print("\nRunning autonomous pipeline...")
print("Watch your browser at http://localhost:5000\n")

result = server.capture_environment('auto', auto_analyze=True)

print("\n" + "="*60)
print("RESULTS:")
print("="*60)
print(f"Status: {result.get('status')}")
print(f"Navigability: {result.get('summary', {}).get('navigability')}")
print(f"YOLO Triggered: {result.get('summary', {}).get('yolo_triggered')}")
print(f"Vessels Detected: {result.get('summary', {}).get('vessels_detected')}")
print(f"\n✓ Check your browser - images should appear now!")
print("="*60 + "\n")
