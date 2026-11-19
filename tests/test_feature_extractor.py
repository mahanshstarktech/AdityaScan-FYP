"""
Unit tests for MultiModalFeatureExtractor and SolarCycle25DatasetGenerator.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline.ml.chronological_split import ChronologicalSplitter
from pipeline.ml.feature_extractor import (
    FEATURE_NAMES,
    N_MULTIMODAL_FEATURES,
    MultiModalFeatureExtractor,
)
from pipeline.ml.solar_dataset_generator import (
    HORIZON_KEYS,
    SolarCycle25DatasetGenerator,
)


def test_feature_extractor_full_multimodal_inputs():
    extractor = MultiModalFeatureExtractor()
    sxr_hist = np.array([1.2e-6, 2.0e-6, 5.5e-6, 1.8e-5, 4.2e-5])
    active_regions = [
        {"ar_id": 13664, "latitude_deg": -18.0, "longitude_deg": -40.0, "total_flux": 4.82, "shear_angle_pct": 84.6, "polarity": -1},
        {"ar_id": 13668, "latitude_deg": -15.0, "longitude_deg": -28.0, "total_flux": 2.90, "shear_angle_pct": 64.0, "polarity": 1},
    ]

    out = extractor.extract(
        goes_flux_1_8=4.2e-5,
        goes_flux_05_4=1.1e-5,
        sxr_history=sxr_hist,
        solexs_counts=8400.0,
        solexs_z=5.2,
        helios_cdte=380.0,
        helios_czt=210.0,
        hope_triggered=True,
        qpp_period_sec=45.0,
        qpp_energy=120.0,
        qpp_q_factor=6.2,
        qpp_significant=True,
        mag_bx=-3.0,
        mag_by=4.5,
        mag_bz=-16.0,
        mag_variance=18.5,
        swis_density_cm3=18.0,
        swis_speed_kms=680.0,
        swis_temp_k=45000.0,
        active_regions=active_regions,
    )

    assert out.values.shape == (N_MULTIMODAL_FEATURES,)
    assert out.values.dtype == np.float32
    assert not np.any(np.isnan(out.values))
    assert out.feature_map["modality_completeness"] == pytest.approx(1.0, abs=1e-3)
    assert out.feature_map["hope_trigger_flag"] == 1.0
    assert out.feature_map["gnn_arcade_max_coupling"] > 0.5
    assert "SoLEXS" in out.active_modalities
    assert "HEL1OS" in out.active_modalities
    assert "SDO-SHARP" in out.active_modalities


def test_feature_extractor_missing_modalities_resilient():
    extractor = MultiModalFeatureExtractor()
    out = extractor.extract(goes_flux_1_8=2.0e-7)

    assert out.values.shape == (len(FEATURE_NAMES),)
    assert not np.any(np.isnan(out.values))
    assert out.feature_map["modality_completeness"] == pytest.approx(0.35, abs=1e-3)
    assert out.active_modalities == ["GOES-XRS"]


def test_dataset_generator_and_calibration_split():
    gen = SolarCycle25DatasetGenerator(seed=101, cadence_minutes=5)
    bundle = gen.generate(num_samples=1200, flare_rate=0.10)

    assert bundle.X.shape == (1200, N_MULTIMODAL_FEATURES)
    assert bundle.y_goes_class.shape == (1200,)
    for k in HORIZON_KEYS:
        assert k in bundle.y_horizons
        assert len(bundle.y_horizons[k]) == 1200

    # Ensure monotonically broader event coverage across longer horizons
    assert bundle.y_horizons["60m"].sum() >= bundle.y_horizons["5m"].sum() > 0

    splitter = ChronologicalSplitter(quarantine_buffer_hours=6.0)
    tr, val, cal, te = splitter.split_with_calibration(bundle.timestamps)
    assert len(tr) > 0 and len(val) > 0 and len(cal) > 0 and len(te) > 0
    assert bundle.timestamps.iloc[te].min() > bundle.timestamps.iloc[cal].max()
