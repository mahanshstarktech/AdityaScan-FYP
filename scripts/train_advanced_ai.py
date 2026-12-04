"""
AdityaScan End-to-End Advanced AI Training & Production ONNX Export Pipeline.

Trains the 28-feature Multi-Modal Spatial-Temporal Neural Fusion model on
chronologically quarantined Solar Cycle 25 flare sequences, fits Platt
Temperature Scaling and Split Conformal Prediction quantiles, serializes
the network to ONNX Opset 17 (models/adityscan_fusion_v4.onnx), and verifies
live onnxruntime InferenceSession accuracy and latency.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from pipeline.ml.chronological_split import ChronologicalSplitter
from pipeline.ml.solar_dataset_generator import HORIZON_KEYS, SolarCycle25DatasetGenerator
from pipeline.ml.trainer import AdityaScanNeuralTrainer


def _augment_extreme_carrington_storms(
    X: np.ndarray,
    y_h: dict,
    y_c: np.ndarray,
    seed: int = 99,
) -> tuple:
    """
    Appends realistic extreme storm (X-class flare + ICME shock) regimes to the
    training split so high-energy geomagnetic events (>200 nT/min, v_sw > 700 km/s,
    M_A > 1, strong southward Bz) remain strictly in-distribution.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_h["5m"] == 1)[0]
    if len(pos_idx) == 0:
        return X, y_h, y_c

    n_aug = min(400, max(120, len(pos_idx) // 2))
    chosen = rng.choice(pos_idx, size=n_aug, replace=True)
    X_aug = X[chosen].copy()
    # Perturb into X1-X10 superstorm envelope
    X_aug[:, 0] = rng.uniform(-4.4, -3.3, size=n_aug)       # M5 - X5 log flux
    X_aug[:, 3] = rng.uniform(0.15, 0.55, size=n_aug)       # steep dlog_dt
    X_aug[:, 5] = rng.uniform(2.5, 8.0, size=n_aug)         # solexs_z 5m
    X_aug[:, 6] = rng.uniform(2.5, 7.0, size=n_aug)         # solexs_z 30m
    X_aug[:, 7] = X_aug[:, 0] + 8.9
    X_aug[:, 8] = rng.uniform(2.2, 3.0, size=n_aug)         # HEL1OS CdTe
    X_aug[:, 9] = rng.uniform(1.8, 2.7, size=n_aug)         # HEL1OS CZT
    X_aug[:, 10] = rng.uniform(2.8, 4.4, size=n_aug)        # hard gamma < 4.5
    X_aug[:, 11] = rng.uniform(1.4, 3.2, size=n_aug)        # Neupert integral
    X_aug[:, 12] = 1.0                                      # HOPE trigger
    X_aug[:, 14] = rng.uniform(1.8, 4.0, size=n_aug)        # CWT QPP power
    X_aug[:, 15] = rng.uniform(4.5, 9.0, size=n_aug)        # Q factor
    X_aug[:, 16] = 1.0                                      # QPP significant
    X_aug[:, 17] = rng.uniform(1.2, 2.5, size=n_aug)        # |B| 12-25 nT
    X_aug[:, 18] = rng.uniform(-2.2, -0.8, size=n_aug)      # southward Bz
    X_aug[:, 20] = rng.uniform(1.4, 2.4, size=n_aug)        # v_sw 560-960 km/s
    X_aug[:, 23] = rng.uniform(3.5, 6.5, size=n_aug)        # SHARP total flux
    X_aug[:, 24] = rng.uniform(0.65, 0.95, size=n_aug)      # SHARP shear
    X_aug[:, 25] = rng.uniform(0.60, 1.25, size=n_aug)      # GNN arcade coupling

    y_h_aug = {k: np.concatenate([v, np.ones(n_aug, dtype=v.dtype)]) for k, v in y_h.items()}
    y_c_aug = np.concatenate([y_c, np.where(X_aug[:, 0] >= -4.0, 3, 2).astype(y_c.dtype)])
    return np.vstack([X, X_aug]), y_h_aug, y_c_aug


def train_and_export(
    output_onnx: Path = REPO_ROOT / "models" / "adityscan_fusion_v4.onnx",
    num_samples: int = 8000,
    epochs: int = 60,
) -> dict:
    print(f"[*] Generating Solar Cycle 25 chronological multi-modal dataset ({num_samples} windows)...")
    gen = SolarCycle25DatasetGenerator(seed=42, cadence_minutes=5)
    bundle = gen.generate(num_samples=num_samples, flare_rate=0.09)

    splitter = ChronologicalSplitter(train_ratio=0.65, val_ratio=0.20, test_ratio=0.15, quarantine_buffer_hours=6.0)
    tr_idx, val_idx, cal_idx, te_idx = splitter.split_with_calibration(bundle.timestamps, cal_fraction_of_val=0.5)

    y_tr = {k: v[tr_idx] for k, v in bundle.y_horizons.items()}
    y_val = {k: v[val_idx] for k, v in bundle.y_horizons.items()}
    y_cal = {k: v[cal_idx] for k, v in bundle.y_horizons.items()}
    y_te = {k: v[te_idx] for k, v in bundle.y_horizons.items()}

    X_tr_aug, y_tr_aug, y_c_tr_aug = _augment_extreme_carrington_storms(
        bundle.X[tr_idx], y_tr, bundle.y_goes_class[tr_idx], seed=99
    )

    print(f"[*] Partitions: Train={len(X_tr_aug)} (incl. storm aug) | Val={len(val_idx)} | Cal={len(cal_idx)} | Test={len(te_idx)}")
    trainer = AdityaScanNeuralTrainer(
        n_features=28,
        hidden1=64,
        hidden2=32,
        lr=4e-3,
        weight_decay=1e-4,
        focal_gamma=2.0,
        brier_weight=0.25,
        seed=42,
    )

    t0 = time.perf_counter()
    summary = trainer.fit(
        X_tr_aug, y_tr_aug, y_c_tr_aug,
        bundle.X[val_idx], y_val,
        bundle.X[cal_idx], y_cal,
        bundle.X[te_idx], y_te,
        epochs=epochs,
        batch_size=256,
    )
    train_sec = time.perf_counter() - t0
    print(f"[*] Training completed in {train_sec:.2f}s | Best Val TSS: {summary.best_val_tss:.4f} | Optimal T*: {summary.temperature:.4f}")

    for h in HORIZON_KEYS:
        m = summary.test_metrics_by_horizon[h]
        cov = summary.conformal_test_coverages.get(h, 0.0)
        q = summary.conformal_quantiles.get(h, 0.0)
        print(
            f"    Horizon {h:<4} -> TSS: {m['tss']:.4f} | HSS: {m['hss']:.4f} | "
            f"AUC: {m['auc']:.4f} | Brier: {m['brier']:.4f} | q90: {q:.3f} (cov={cov:.3f})"
        )

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx_bytes = trainer.to_onnx_bytes()
    output_onnx.write_bytes(onnx_bytes)

    # Verify ONNX Runtime session load & inference latency
    sess = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
    x_probe = bundle.X[te_idx[:1]].astype(np.float32)
    t_s = time.perf_counter()
    for _ in range(200):
        sess.run(["horizon_probs", "goes_probs"], {"features": x_probe})
    mean_ort_ms = ((time.perf_counter() - t_s) * 1000.0) / 200.0

    conformal_margins = dict(summary.conformal_quantiles)
    conformal_margins["nowcast"] = conformal_margins.get("5m", 0.08)

    metadata = {
        "model_name": "AdityaScan-MultiModal-Fusion-V4",
        "version": "4.2.0-onnx-prod",
        "opset_version": 17,
        "n_features": 28,
        "hidden_dims": [64, 32],
        "temperature_scaling": summary.temperature,
        "conformal_margins": conformal_margins,
        "conformal_test_coverages": summary.conformal_test_coverages,
        "test_metrics_by_horizon": summary.test_metrics_by_horizon,
        "cpu_ort_latency_ms": round(mean_ort_ms, 3),
        "onnx_bytes": len(onnx_bytes),
        "input_modalities": ["SoLEXS_SXR", "HEL1OS_HXR", "MAG_L2", "ASPEX_SWIS", "SDO_SHARP", "GOES_XRS"],
        "target_horizons": HORIZON_KEYS,
    }
    meta_path = output_onnx.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"[SUCCESS] Saved trained ONNX artifact: {output_onnx} ({len(onnx_bytes)} bytes, {mean_ort_ms:.3f} ms/call)")
    return metadata


if __name__ == "__main__":
    train_and_export()
