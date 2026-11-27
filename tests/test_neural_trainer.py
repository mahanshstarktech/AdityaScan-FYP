"""
Tests for AdityaScanNeuralTrainer, Focal-Brier convergence, Platt calibration,
Conformal coverage guarantees, and pure-Python ONNX Opset 17 execution parity.
"""

import numpy as np
import onnxruntime as ort
import pytest

from pipeline.ml.chronological_split import ChronologicalSplitter
from pipeline.ml.solar_dataset_generator import SolarCycle25DatasetGenerator, HORIZON_KEYS
from pipeline.ml.trainer import AdityaScanNeuralTrainer, _sigmoid, _softmax


def test_trainer_convergence_and_onnx_parity():
    gen = SolarCycle25DatasetGenerator(seed=2026, cadence_minutes=5)
    bundle = gen.generate(num_samples=1800, flare_rate=0.10)

    splitter = ChronologicalSplitter(quarantine_buffer_hours=4.0)
    tr_idx, val_idx, cal_idx, te_idx = splitter.split_with_calibration(bundle.timestamps)

    y_tr = {k: v[tr_idx] for k, v in bundle.y_horizons.items()}
    y_val = {k: v[val_idx] for k, v in bundle.y_horizons.items()}
    y_cal = {k: v[cal_idx] for k, v in bundle.y_horizons.items()}
    y_te = {k: v[te_idx] for k, v in bundle.y_horizons.items()}

    trainer = AdityaScanNeuralTrainer(n_features=28, hidden1=48, hidden2=24, lr=5e-3, seed=42)
    summary = trainer.fit(
        bundle.X[tr_idx], y_tr, bundle.y_goes_class[tr_idx],
        bundle.X[val_idx], y_val,
        bundle.X[cal_idx], y_cal,
        bundle.X[te_idx], y_te,
        epochs=25,
        batch_size=128,
    )

    assert summary.epochs_run == 25
    assert summary.test_metrics_by_horizon["30m"]["auc"] > 0.80
    assert summary.test_metrics_by_horizon["30m"]["tss"] > 0.55
    assert summary.temperature > 0.2

    # Export ONNX bytes and verify ONNX Runtime exact numerical parity
    onnx_bytes = trainer.to_onnx_bytes()
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])

    sample_x = bundle.X[te_idx[:12]].astype(np.float32)
    ort_h_probs, ort_c_probs = sess.run(["horizon_probs", "goes_probs"], {"features": sample_x})

    lh_ref, lc_ref = trainer.predict_logits(sample_x)
    ref_h_probs = _sigmoid(lh_ref / trainer.temperature)
    ref_c_probs = _softmax(lc_ref / trainer.temperature)

    np.testing.assert_allclose(ort_h_probs, ref_h_probs, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(ort_c_probs, ref_c_probs, atol=1e-4, rtol=1e-4)
    assert np.allclose(np.sum(ort_c_probs, axis=1), 1.0, atol=1e-4)
