"""
End-to-End Integration Tests for Real ONNX Hybrid AI Pipeline,
FastAPI Diagnostics Endpoints, and Expanding-Window Walk-Forward Backtester.
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from pipeline.api.main import app, ADMIN_KEY
from pipeline.ml.walk_forward_backtest import run_walk_forward_backtest


def test_ai_diagnostics_endpoint():
    client = TestClient(app)
    resp = client.get("/api/ai/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine_type"] in ["onnx_hybrid_ensemble", "onnxruntime", "pytorch", "fallback_calibrated"]
    assert 0.2 <= data["temperature_scaling"] <= 2.0
    assert "conformal_margins" in data
    assert "feature_attributions" in data
    assert data["latency_ms"] < 50.0


def test_demo_storm_step_uses_real_ai_engine():
    client = TestClient(app)
    # Advance demo several steps into elevated/storm onset and verify real nowcast fields
    for _ in range(10):
        step_resp = client.post("/api/admin/demo-step", headers={"x-admin-key": ADMIN_KEY})
        assert step_resp.status_code == 200

    diag = client.get("/api/ai/diagnostics").json()
    assert diag["flare_nowcast_prob"] > 0.30
    assert "SoLEXS" in diag["active_modalities"] or "GOES-XRS" in diag["active_modalities"]

    # Turn demo back off cleanly
    off = client.post("/api/admin/demo-off", headers={"x-admin-key": ADMIN_KEY})
    assert off.status_code == 200


def test_walk_forward_backtester_folds():
    folds = run_walk_forward_backtest(num_samples=4800, n_folds=3, target_horizon="30m", epochs_per_fold=15)
    assert len(folds) >= 2
    for fold in folds:
        assert fold.tss > 0.60
        assert fold.auc > 0.85
        assert fold.conformal_coverage >= 0.82
