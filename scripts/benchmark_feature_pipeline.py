"""
Multi-Modal Physics Feature Extraction & Coronal Graph Throughput Benchmark.
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from pipeline.ml.feature_extractor import MultiModalFeatureExtractor


def run_benchmark(num_iterations: int = 1000) -> None:
    extractor = MultiModalFeatureExtractor()
    sxr_hist = np.array([1.2e-6, 1.8e-6, 3.1e-6, 8.4e-6, 2.5e-5])
    regions = [
        {"ar_id": 13664, "latitude_deg": -18.0, "longitude_deg": -40.0, "total_flux": 4.82, "shear_angle_pct": 84.6, "polarity": -1},
        {"ar_id": 13668, "latitude_deg": -15.0, "longitude_deg": -28.0, "total_flux": 2.90, "shear_angle_pct": 64.0, "polarity": 1},
        {"ar_id": 13663, "latitude_deg": 12.0, "longitude_deg": -35.0, "total_flux": 2.10, "shear_angle_pct": 52.0, "polarity": 1},
    ]

    for _ in range(25):
        extractor.extract(goes_flux_1_8=2.5e-5, sxr_history=sxr_hist, active_regions=regions)

    t0 = time.perf_counter()
    for _ in range(num_iterations):
        extractor.extract(
            goes_flux_1_8=2.5e-5,
            goes_flux_05_4=6.5e-6,
            sxr_history=sxr_hist,
            solexs_counts=5400.0,
            solexs_z=4.2,
            helios_cdte=260.0,
            helios_czt=115.0,
            hope_triggered=True,
            mag_bx=-2.5,
            mag_by=3.0,
            mag_bz=-12.0,
            swis_density_cm3=14.0,
            swis_speed_kms=620.0,
            active_regions=regions,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_call_ms = elapsed_ms / num_iterations

    print(f"Iterations: {num_iterations} | Mean Extraction Latency: {per_call_ms:.4f} ms ({1000.0/per_call_ms:.0f} vec/s)")


if __name__ == "__main__":
    run_benchmark()
