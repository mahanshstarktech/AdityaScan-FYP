"""
Tests for Hybrid ONNX + Gradient-Boosted Ensemble, XAI Occlusion Attributions,
Epistemic Uncertainty Estimation, and AsyncInferenceWorker snapshot ingestion.
"""

import numpy as np
import pytest

from pipeline.ml.aditya_ensemble import AdityaScanHybridEnsemble
from pipeline.ml.async_inference_worker import AsyncInferenceWorker
from pipeline.ml.feature_extractor import MultiModalFeatureExtractor


def test_hybrid_ensemble_predictions_and_xai():
    ens = AdityaScanHybridEnsemble()
    ext = MultiModalFeatureExtractor()

    storm_vec = ext.extract(
        goes_flux_1_8=1.8e-4,
        goes_flux_05_4=4.5e-5,
        sxr_history=np.array([2.0e-6, 5.0e-6, 1.5e-5, 6.0e-5, 1.8e-4]),
        solexs_counts=250000.0,
        solexs_z=6.0,
        helios_cdte=350.0,
        helios_czt=195.0,
        hope_triggered=True,
        qpp_period_sec=48.0,
        qpp_energy=115.0,
        qpp_q_factor=6.0,
        qpp_significant=True,
        mag_bx=-3.0,
        mag_by=4.0,
        mag_bz=-15.0,
        swis_density_cm3=16.0,
        swis_speed_kms=700.0,
        active_regions=[
            {"ar_id": 13664, "latitude_deg": -18.0, "longitude_deg": -40.0, "total_flux": 5.0, "shear_angle_pct": 85.0, "polarity": -1},
            {"ar_id": 13668, "latitude_deg": -15.0, "longitude_deg": -28.0, "total_flux": 3.2, "shear_angle_pct": 65.0, "polarity": 1},
        ],
    ).values

    out = ens.predict(storm_vec, compute_xai=True)
    assert out.horizon_probs.shape == (5,)
    assert out.goes_probs.shape == (5,)
    assert 0.0 <= out.epistemic_std <= 1.0
    assert out.horizon_probs[3] > 0.65  # 30m high risk for severe storm
    assert len(out.attributions) == 6
    assert max(out.attributions.values()) > 0.0


def test_async_worker_snapshot_ingestion():
    worker = AsyncInferenceWorker()
    res = worker.submit_telemetry_snapshot(
        solexs_features=np.array([1.2e-4, 5.2, 1.0], dtype=np.float32),
        helios_features=np.array([220.0, 110.0], dtype=np.float32),
    )
    cached = worker.get_latest_inference()
    assert cached.flare_nowcast_prob == res.flare_nowcast_prob
    assert "SoLEXS" in cached.active_modalities
