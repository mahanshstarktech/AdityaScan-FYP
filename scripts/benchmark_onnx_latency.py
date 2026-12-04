"""
AdityaScan ONNX Runtime Inference Latency Benchmark Harness.

Measures end-to-end 28-feature physics extraction + ONNX Runtime CPU forward pass
execution latency across 500 consecutive cycles and computes P50, P95, and P99 latencies.
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from pipeline.ml.inference_engine import get_inference_engine


def run_benchmark(num_iterations: int = 500) -> dict:
    engine = get_inference_engine()
    print(f"[*] Engine Type: {engine.engine_type} | Iterations: {num_iterations}")

    solexs_mock = np.array([2.5e-5, 4.1, 1.0], dtype=np.float32)
    helios_mock = np.array([120.0, 75.0], dtype=np.float32)
    mag_mock = np.array([4.2, 1.0, 2.0, -2.5, -9.5, 60.0, 45.0, 14.5], dtype=np.float32)
    regions = [
        {"ar_id": 13664, "latitude_deg": -18.0, "longitude_deg": -40.0, "total_flux": 4.82, "shear_angle_pct": 84.6, "polarity": -1},
        {"ar_id": 13668, "latitude_deg": -15.0, "longitude_deg": -28.0, "total_flux": 2.90, "shear_angle_pct": 64.0, "polarity": 1},
    ]

    for _ in range(25):
        engine.predict(solexs_features=solexs_mock, helios_features=helios_mock, mag_features=mag_mock, active_regions=regions)

    latencies_ms = []
    for _ in range(num_iterations):
        t0 = time.perf_counter()
        engine.predict(solexs_features=solexs_mock, helios_features=helios_mock, mag_features=mag_mock, active_regions=regions)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = {
        "engine_type": engine.engine_type,
        "mean_ms": round(float(np.mean(latencies_ms)), 3),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 3),
    }

    print("\n" + "=" * 54)
    print("   ADITYASCAN ONNX RUNTIME CPU INFERENCE BENCHMARK   ")
    print("=" * 54)
    print(f"Engine Backend:    {stats['engine_type']}")
    print(f"Iterations:        {num_iterations}")
    print(f"Mean Latency:      {stats['mean_ms']:.3f} ms")
    print(f"P50 (Median):      {stats['p50_ms']:.3f} ms")
    print(f"P95:               {stats['p95_ms']:.3f} ms")
    print(f"P99:               {stats['p99_ms']:.3f} ms")
    print("=" * 54)
    return stats


if __name__ == "__main__":
    run_benchmark()
