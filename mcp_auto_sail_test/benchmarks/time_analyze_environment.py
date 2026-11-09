"""Time analyze_environment() and each of its stages against SP-01-01 (500 ms budget)."""

import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR)) # lets Python find mcp_server.py

import mcp_server as server # noqa: E402
# tells linters not to complain about an import that isnt at the very top

BUDGET_MS = 500
RUNS = 3 # the first run is "cold"

# TIMING HELPER

def timed(fn, *args):
    """Call fn(*args); return (result, elapsed milliseconds)."""
    start = time.perf_counter()
    result = fn(*args)
    return result, (time.perf_counter() - start) * 1000
# time.perf_counter() is pythons high-precision stopwatch, tool for measuring short durations

#TIME EACH STAGE IN PIPELINE ORDER

def time_stages() -> dict:
    """Run the same stages as analyze_environment(), timing each one."""
    ms = {}
    capture, ms["1 capture"] = timed(server._capture_environment, "auto")
    if capture.get("status") != "captured":
        raise SystemExit(f"Capture failed: {capture}")

    seg, ms["2 segmentation (U-Net)"] = timed(server._segment_navigable_water)
    distances = {float(k): v for k, v in seg.get("distances_by_angle", {}).items()}

    _, ms["3 edge detection"] = timed(server.analyze_for_obstacles, distances)
    _, ms["4 RF-DETR"] = timed(server.detect_vessels_rfdetr)
    _, ms["5 LLM-Maritime (predict.py subprocess)"] = timed(server.detect_llm_maritime) # sav's adapter launches predict.py as a separate program 
    # each time so a new Python process and reloading the YOLO model on every call, not just the first. probably gonna be slow on warm runs
    _, ms["6 YOLO (only if triggered)"] = timed(server._detect_vessels_from_capture)
    return ms

# here i am mirroring the pipeline by hand because analyze_environment() doesn't record how long each stage takes
# so this calls the same functions in the same order as in mcp_server.py with a stopwatch around each. it DOES NOT change any already
# existing code

# RUNNING IT AND PRINTING A REPORT

# a cold run is the first time something runs after the program starts and a warm one is warmed up and runs smoothly

def main() -> None:
    for run in range(1, RUNS + 1):
        label = "cold (includes model loading)" if run == 1 else "warm"
        print(f"\n=== Run {run} of {RUNS}: {label} ===")
        stages = time_stages()
        for name, elapsed in stages.items():
            print(f"  {name:<42} {elapsed:>9.0f} ms")

    print("\n=== Full analyze_environment(trigger_yolo=False), warm ===")
    _, total = timed(server.analyze_environment, False)
    verdict = "PASS" if total <= BUDGET_MS else "FAIL"
    print(f"  total: {total:.0f} ms  (budget {BUDGET_MS} ms)  -> {verdict}")


if __name__ == "__main__":
    main()