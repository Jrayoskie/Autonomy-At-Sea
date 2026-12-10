"""
Benchmark environment analysis and COLREGS execution.

Measures cold-start and warm execution times while
allowing verification of per-capture YOLO cache reuse.
"""

import sys
import time
import statistics
from pathlib import Path

# Allow importing the MCP server from the parent directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mcp_server as server


def benchmark_pipeline(runs=6):
    runtimes = []
    successful = 0

    print("=" * 60)
    print("MCP PIPELINE PERFORMANCE BENCHMARK")
    print("=" * 60)

    for i in range(runs):
        start = time.perf_counter()

        result = server.analyze_environment(trigger_yolo=True)
        colregs = server.check_colregs_situation()

        elapsed = time.perf_counter() - start

        pipeline_status = result.get("status")
        colregs_status = colregs.get("status")

        passed = (
            pipeline_status == "success"
            and colregs_status == "analyzed"
        )

        if passed:
            successful += 1
            runtimes.append((i, elapsed))

        print(f"\nRun {i + 1}: {elapsed:.3f} seconds")
        print("Pipeline status:", pipeline_status)
        print("COLREGS status:", colregs_status)
        print("Result:", "PASS" if passed else "FAIL")

    # Exclude the cold-start run from warm statistics
    warm_runs = [elapsed for i, elapsed in runtimes if i > 0]

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    if runtimes and runtimes[0][0] == 0:
        print(f"Cold start: {runtimes[0][1]:.3f} seconds")

    if warm_runs:
        print(f"Successful warm runs: {len(warm_runs)}")
        print(f"Warm average: {statistics.mean(warm_runs):.3f} seconds")
        print(f"Warm median: {statistics.median(warm_runs):.3f} seconds")
        print(f"Fastest warm run: {min(warm_runs):.3f} seconds")
        print(f"Slowest warm run: {max(warm_runs):.3f} seconds")

    print(f"Successful runs: {successful}/{runs}")
    print("=" * 60)


if __name__ == "__main__":
    benchmark_pipeline()