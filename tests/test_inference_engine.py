import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from pipeline.ml.inference_engine import (
    AdityaScanInferenceEngine,
    FORECAST_HORIZONS,
    GOES_CLASSES,
    get_inference_engine,
)


def test_inference_engine_onnx_initialization():
    engine = AdityaScanInferenceEngine()
    assert engine.engine_type in ["onnx_hybrid_ensemble", "onnxruntime", "pytorch", "fallback_calibrated"]
    assert 0.2 <= engine.temperature <= 2.0
    assert engine.conformal_alpha == pytest.approx(0.10, abs=1e-4)
    if os.path.exists("models/adityscan_fusion_v4.onnx"):
        assert engine.engine_type in ["onnx_hybrid_ensemble", "onnxruntime"]


def test_inference_predict_defaults_and_calibration():
    engine = AdityaScanInferenceEngine()
    result = engine.predict()

    assert result.timestamp_unix > 0
    assert 0.0 <= result.flare_nowcast_prob <= 1.0
    p_low, p_high = result.flare_nowcast_interval
    assert 0.0 <= p_low <= result.flare_nowcast_prob <= p_high <= 1.0

    # Quiet default sun should remain below alarm threshold
    assert result.flare_nowcast_prob < 0.35

    assert len(result.goes_class_distribution) == 5
    for cls in GOES_CLASSES:
        assert cls in result.goes_class_distribution
        assert 0.0 <= result.goes_class_distribution[cls] <= 1.0
    assert pytest.approx(sum(result.goes_class_distribution.values()), abs=1e-2) == 1.0

    assert len(result.multi_horizon_forecast) == 5
    for h in FORECAST_HORIZONS:
        pred = result.multi_horizon_forecast[h]
        ci_low, ci_high = pred.confidence_interval
        assert 0.0 <= ci_low <= ci_high <= 1.0
        assert pred.risk_level in ["quiet", "elevated", "high", "extreme"]

    assert result.latency_ms < 50.0


def test_inference_severe_flare_vs_quiet_separation():
    engine = AdityaScanInferenceEngine()

    quiet_res = engine.predict(
        solexs_features=np.array([1.2e-7, 0.2, 1.0], dtype=np.float32),
        helios_features=np.array([10.0, 4.0], dtype=np.float32),
        mag_features=np.array([4.0, 0.5, 1.0, 1.0, 0.2, 20.0, 15.0, 0.8], dtype=np.float32),
    )

    sxr_hist = np.array([2.5e-6, 7.0e-6, 2.5e-5, 8.5e-5, 2.2e-4])
    active_regions = [
        {"ar_id": 13664, "latitude_deg": -18.0, "longitude_deg": -40.0, "total_flux": 5.2, "shear_angle_pct": 88.0, "polarity": -1},
        {"ar_id": 13668, "latitude_deg": -15.0, "longitude_deg": -28.0, "total_flux": 3.4, "shear_angle_pct": 66.0, "polarity": 1},
    ]
    storm_res = engine.predict(
        solexs_features=np.array([2.2e-4, 6.2, 1.0], dtype=np.float32),
        helios_features=np.array([380.0, 220.0], dtype=np.float32),
        mag_features=np.array([18.5, 4.2, -3.5, 4.1, -15.2, 175.0, 40.0, 24.0], dtype=np.float32),
        active_regions=active_regions,
        sxr_history=sxr_hist,
        swis_features=(18.0, 720.0, 45000.0),
        qpp_metrics=(42.0, 110.0, 6.4, True),
    )

    assert "SoLEXS" in storm_res.active_modalities
    assert "HEL1OS" in storm_res.active_modalities
    assert "MAG" in storm_res.active_modalities
    assert "ASPEX-SWIS" in storm_res.active_modalities
    assert "SDO-SHARP" in storm_res.active_modalities
    assert storm_res.flare_nowcast_prob > quiet_res.flare_nowcast_prob + 0.45
    assert storm_res.flare_nowcast_prob > 0.65
    assert len(storm_res.feature_attributions) >= 4


def test_singleton_getter():
    engine1 = get_inference_engine()
    engine2 = get_inference_engine()
    assert engine1 is engine2
