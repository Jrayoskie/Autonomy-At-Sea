#!/usr/bin/env python3
"""
Test the Autonomous Perception Pipeline
========================================
Tests the new capture_environment() autonomous mode that chains:
  capture → segment → edge detect → YOLO (if should_invoke_yolo) → COLREGS
"""

import sys
import json
sys.path.insert(0, '/home/jetson/projects/jetson-mcp-maritime/src')

import mcp_server as server

def print_json(obj, indent=2):
    """Pretty print JSON."""
    print(json.dumps(obj, indent=indent))

def test_autonomous_pipeline():
    """Test the autonomous perception pipeline."""
    
    print("=" * 70)
    print("TESTING AUTONOMOUS PERCEPTION PIPELINE")
    print("=" * 70)
    
    print("\n[TEST 1] Autonomous mode (default) - Full pipeline")
    print("-" * 70)
    result = server.capture_environment(source="auto", auto_analyze=True)
    
    print(f"\n✓ Status: {result.get('status')}")
    print(f"✓ Pipeline Mode: {result.get('pipeline_mode')}")
    
    stages = result.get('stages', {})
    
    # Stage 1: Capture
    capture = stages.get('1_capture', {})
    print(f"\n[STAGE 1: CAPTURE]")
    print(f"  Status: {capture.get('status')}")
    print(f"  Filename: {capture.get('filename')}")
    print(f"  Remaining unused: {capture.get('remaining_unused')}")
    
    # Stage 2: Segmentation
    seg = stages.get('2_segmentation', {})
    print(f"\n[STAGE 2: SEGMENTATION]")
    print(f"  Status: {seg.get('status')}")
    print(f"  Navigability: {seg.get('navigability')}")
    print(f"  Min distance: {seg.get('min_distance_ft')} ft")
    print(f"  Avg distance: {seg.get('avg_distance_ft')} ft")
    print(f"  Should invoke YOLO: {seg.get('should_invoke_yolo')}")
    print(f"  Urgency: {seg.get('urgency')}")
    
    if seg.get('closest_obstacles'):
        print(f"  Closest obstacles:")
        for obs in seg.get('closest_obstacles', [])[:3]:
            print(f"    - {obs.get('angle_deg')}° at {obs.get('distance_ft')} ft")
    
    # Stage 3: YOLO
    yolo = stages.get('3_yolo', {})
    print(f"\n[STAGE 3: YOLO DETECTION]")
    print(f"  Triggered: {yolo.get('triggered')}")
    
    if yolo.get('triggered'):
        print(f"  Status: {yolo.get('status')}")
        print(f"  Vessels detected: {yolo.get('detection_count', 0)}")
        
        if yolo.get('detections'):
            print(f"  Detected vessels:")
            for det in yolo.get('detections', []):
                print(f"    - {det.get('vessel_type')} at {det.get('estimated_bearing_deg'):+.1f}° "
                      f"(confidence: {det.get('confidence'):.2f}, priority: {det.get('colregs_priority')})")
        
        print(f"  COLREGS action required: {yolo.get('colregs_action_required')}")
        print(f"  COLREGS message: {yolo.get('colregs_message')}")
    else:
        print(f"  Reason: {yolo.get('reason')}")
    
    # Stage 4: Navigation
    nav = stages.get('4_navigation', {})
    if nav:
        print(f"\n[STAGE 4: NAVIGATION]")
        print(f"  Recommendation: {nav.get('recommendation')}")
        print(f"  Action: {nav.get('action')}")
        if nav.get('vessels_to_avoid'):
            print(f"  Vessels to avoid: {len(nav.get('vessels_to_avoid'))}")
    
    # Summary
    summary = result.get('summary', {})
    print(f"\n[SUMMARY]")
    print(f"  Navigability: {summary.get('navigability')}")
    print(f"  YOLO triggered: {summary.get('yolo_triggered')}")
    print(f"  Vessels detected: {summary.get('vessels_detected')}")
    print(f"  Navigation action: {summary.get('navigation_action')}")
    
    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)
    
    return result

def test_simple_mode():
    """Test simple capture without auto-analysis."""
    print("\n\n[TEST 2] Simple mode (auto_analyze=False)")
    print("-" * 70)
    result = server.capture_environment(source="auto", auto_analyze=False)
    print_json(result)
    print()

if __name__ == "__main__":
    try:
        # Test autonomous pipeline
        result = test_autonomous_pipeline()
        
        # Optionally test simple mode
        # test_simple_mode()
        
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
