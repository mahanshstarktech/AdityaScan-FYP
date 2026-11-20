"""
Physics-Coupled Solar Cycle 25 Multi-Modal Dataset Generator for AdityaScan.

Synthesizes chronologically ordered multi-month solar active episodes grounded in
documented flare physics:
  - Quiet Sun background with red-noise thermal fluctuations (A/B flux 1e-8 to 5e-7 W/m^2)
  - Non-eruptive C-class micro-flares (realistic hard negatives preventing high FAR)
  - M-class and X-class eruptions preceded by:
      * SXR exponential pre-heating & derivative steepening (Neupert effect)
      * Prompt HEL1OS hard X-ray electron acceleration & spectral hardening (gamma < 4.5)
      * Coronal loop QPP sausage/kink oscillations (Morlet CWT 10-300s band)
      * Elevated active region magnetic free energy & shear (>45 deg)
      * Sympathetic coronal arcade magnetic coupling across neighboring ARs
  - Random sensor dropout masks mirroring operational Aditya-L1 PRADAN / GOES outages

Produces standardized 28-feature matrices (matching MultiModalFeatureExtractor),
5 binary forecast horizon targets (5m, 10m, 15m, 30m, 60m), GOES class labels (0..4),
and strict UTC timestamps for leakage-free chronological splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pipeline.ml.feature_extractor import FEATURE_NAMES, N_MULTIMODAL_FEATURES

GOES_CLASS_INDEX = {"B": 0, "C": 1, "M": 2, "X": 3, "X+": 4}
FORECAST_HORIZONS_MIN = [5, 10, 15, 30, 60]
HORIZON_KEYS = ["5m", "10m", "15m", "30m", "60m"]


@dataclass
class SolarDatasetBundle:
    X: np.ndarray                         # [N, 28] float32
    y_horizons: Dict[str, np.ndarray]     # horizon -> [N] binary int (M+ flare within horizon)
    y_goes_class: np.ndarray              # [N] int in {0..4} (B, C, M, X, X+)
    timestamps: pd.Series                 # [N] chronological UTC pd.Timestamp
    event_ids: np.ndarray                 # [N] int regime/flare identifier


class SolarCycle25DatasetGenerator:
    """
    Generates realistic Solar Cycle 25 time-series datasets for training,
    calibration, and walk-forward validation of AdityaScan multi-horizon models.
    """

    def __init__(self, seed: int = 42, cadence_minutes: int = 5) -> None:
        self.seed = seed
        self.cadence_minutes = cadence_minutes

    def generate(
        self,
        num_samples: int = 6000,
        start_iso: str = "2024-03-01T00:00:00Z",
        flare_rate: float = 0.08,
    ) -> SolarDatasetBundle:
        rng = np.random.default_rng(self.seed)
        timestamps = pd.date_range(
            start=start_iso,
            periods=num_samples,
            freq=f"{self.cadence_minutes}min",
            tz="UTC",
        )

        # Latent solar active region magnetic free-energy stress [0, 1] following slow random walk + active episodes
        stress = np.zeros(num_samples, dtype=np.float64)
        base_walk = 0.20
        for i in range(num_samples):
            base_walk = 0.992 * base_walk + 0.008 * 0.22 + rng.normal(0.0, 0.025)
            stress[i] = np.clip(base_walk, 0.05, 0.95)

        # Inject distinct flare episodes & non-eruptive C-class false-alarm traps
        n_major = max(12, int(num_samples * flare_rate / 12.0))
        flare_peaks = rng.choice(np.arange(30, num_samples - 20), size=n_major, replace=False)
        flare_peaks.sort()

        X = np.zeros((num_samples, N_MULTIMODAL_FEATURES), dtype=np.float32)
        y_m_plus_now = np.zeros(num_samples, dtype=np.int32)
        y_goes_class = np.zeros(num_samples, dtype=np.int32)
        event_ids = np.zeros(num_samples, dtype=np.int32)

        # Baseline quiet-to-active curve
        sxr_log = -7.1 + 1.1 * stress + rng.normal(0.0, 0.14, size=num_samples)
        flux_ratio = 0.14 + 0.16 * stress + rng.normal(0.0, 0.02, size=num_samples)
        cdte_log = 1.05 + 0.65 * stress + rng.normal(0.0, 0.12, size=num_samples)
        czt_log = 0.70 + 0.55 * stress + rng.normal(0.0, 0.12, size=num_samples)
        qpp_energy = np.clip(0.3 + 1.2 * stress + rng.normal(0.0, 0.35, size=num_samples), 0.0, 5.5)
        qpp_period = rng.uniform(0.05, 0.85, size=num_samples)
        qpp_q = np.clip(1.5 + 3.0 * stress + rng.normal(0.0, 0.8, size=num_samples), 0.2, 12.0)
        mag_bt = np.clip(0.55 + 0.6 * stress + rng.normal(0.0, 0.12, size=num_samples), 0.1, 4.5)
        mag_bz = -0.15 - 0.55 * stress + rng.normal(0.0, 0.25, size=num_samples)
        sharp_flux = np.clip(0.8 + 3.6 * stress + rng.normal(0.0, 0.3, size=num_samples), 0.1, 8.5)
        sharp_shear = np.clip(0.22 + 0.58 * stress + rng.normal(0.0, 0.06, size=num_samples), 0.05, 0.98)
        gnn_coupling = np.clip(0.15 + 0.70 * stress + rng.normal(0.0, 0.10, size=num_samples), 0.0, 1.35)

        # Inject physically consistent flare precursors & peaks
        for ev_id, pk in enumerate(flare_peaks, start=1):
            is_x_class = rng.random() < 0.28
            is_non_eruptive_c = (not is_x_class) and (rng.random() < 0.30)

            precursor_len = int(rng.integers(6, 15))  # 30-75 min precursor buildup
            start = max(0, pk - precursor_len)
            end = min(num_samples, pk + 8)

            # Build realistic ramp: HXR & QPP peak 2-5 steps BEFORE SXR peak (Neupert effect)
            for idx in range(start, end):
                dt = idx - pk  # negative before peak
                # Ramp amplitude
                if is_non_eruptive_c:
                    amp = 0.65 * np.exp(-((dt + 1) ** 2) / 18.0)
                elif is_x_class:
                    amp = 2.85 * np.exp(-(dt ** 2) / (28.0 if dt <= 0 else 45.0))
                else:
                    amp = 1.95 * np.exp(-(dt ** 2) / (22.0 if dt <= 0 else 36.0))

                hxr_lead = np.exp(-((dt + 2.5) ** 2) / 12.0)

                sxr_log[idx] = max(sxr_log[idx], -6.5 + amp + rng.normal(0.0, 0.07))
                flux_ratio[idx] = np.clip(flux_ratio[idx] + 0.18 * hxr_lead, 0.05, 1.2)
                cdte_log[idx] = max(cdte_log[idx], 1.5 + (1.3 if is_x_class else 0.95) * hxr_lead)
                czt_log[idx] = max(czt_log[idx], 1.1 + (1.25 if is_x_class else 0.85) * hxr_lead)

                if not is_non_eruptive_c:
                    qpp_energy[idx] = min(5.8, qpp_energy[idx] + 2.1 * np.exp(-((dt + 3.0) ** 2) / 16.0))
                    qpp_q[idx] = min(14.0, qpp_q[idx] + 4.5 * np.exp(-((dt + 3.0) ** 2) / 16.0))
                    sharp_flux[idx] = min(9.5, sharp_flux[idx] + (2.4 if is_x_class else 1.4))
                    sharp_shear[idx] = min(0.98, sharp_shear[idx] + 0.25)
                    gnn_coupling[idx] = min(1.35, gnn_coupling[idx] + 0.40)

                # Assign labels from true GOES flux threshold (M >= 1e-5 => log >= -5.0, X >= 1e-4 => log >= -4.0)
                if not is_non_eruptive_c and (-4 <= dt <= 3):
                    event_ids[idx] = ev_id
                    if sxr_log[idx] >= -5.0:
                        y_m_plus_now[idx] = 1

        # Compute temporal derivatives & Z-scores from noisy sxr_log curve
        dlog_dt = np.zeros(num_samples, dtype=np.float32)
        d2log_dt2 = np.zeros(num_samples, dtype=np.float32)
        z_5m = np.zeros(num_samples, dtype=np.float32)
        z_30m = np.zeros(num_samples, dtype=np.float32)
        for i in range(2, num_samples):
            dlog_dt[i] = float(sxr_log[i] - sxr_log[i - 1])
            d2log_dt2[i] = float(sxr_log[i] - 2.0 * sxr_log[i - 1] + sxr_log[i - 2])
            w5 = sxr_log[max(0, i - 5):i + 1]
            w30 = sxr_log[max(0, i - 12):i + 1]
            z_5m[i] = float((sxr_log[i] - np.mean(w5)) / max(0.05, np.std(w5)))
            z_30m[i] = float((sxr_log[i] - np.mean(w30)) / max(0.05, np.std(w30)))

        # Assign exact GOES classes
        for i in range(num_samples):
            lf = sxr_log[i]
            if lf >= -3.5:
                y_goes_class[i] = 4  # X+
            elif lf >= -4.0:
                y_goes_class[i] = 3  # X
            elif lf >= -5.0:
                y_goes_class[i] = 2  # M
            elif lf >= -6.0:
                y_goes_class[i] = 1  # C
            else:
                y_goes_class[i] = 0  # B / Quiet

            # Derived features matching FEATURE_NAMES order [0..27]
            temp_mk = float(np.clip(4.0 + 28.0 * np.sqrt(max(0.01, flux_ratio[i])), 2.0, 35.0)) / 10.0
            hardness = (10 ** czt_log[i]) / max(1.0, 10 ** cdte_log[i])
            gamma_idx = float(np.clip(6.2 - 3.0 * min(1.2, hardness), 2.0, 7.5))
            hope_flag = 1.0 if (cdte_log[i] > 2.05 and dlog_dt[i] > 0.08) else 0.0
            neupert = float(np.clip(cdte_log[i] * max(0.05, dlog_dt[i] + 0.15) + 0.8 * hope_flag, 0.0, 10.0))
            qpp_sig = 1.0 if (qpp_energy[i] > 2.4 and qpp_q[i] > 4.2) else 0.0
            mag_var = float(np.clip(0.5 + 1.8 * mag_bt[i] + rng.normal(0.0, 0.25), 0.0, 4.0))
            swis_speed = float(np.clip(0.95 + 0.45 * stress[i] + rng.normal(0.0, 0.1), 0.4, 4.5))
            beta_log = float(np.clip(-0.15 - 0.85 * mag_bt[i] + rng.normal(0.0, 0.15), -2.8, 1.8))
            mach_a = float(np.clip(0.75 + 0.3 * swis_speed + rng.normal(0.0, 0.08), 0.1, 3.8))
            symp_sum = float(np.clip(gnn_coupling[i] * (1.8 + 1.2 * stress[i]), 0.0, 8.0))

            # Simulate occasional missing secondary modalities (~12% probability)
            has_hxr = rng.random() > 0.10
            has_mag = rng.random() > 0.08
            completeness = 0.55 + (0.20 if has_hxr else 0.0) + (0.15 if has_mag else 0.0) + 0.10

            X[i] = np.array([
                sxr_log[i],
                flux_ratio[i],
                temp_mk,
                dlog_dt[i],
                d2log_dt2[i],
                z_5m[i],
                z_30m[i],
                sxr_log[i] + 8.5 + rng.normal(0.0, 0.05),
                cdte_log[i] if has_hxr else 1.11,
                czt_log[i] if has_hxr else 0.78,
                gamma_idx if has_hxr else 5.0,
                neupert if has_hxr else 0.2,
                hope_flag if has_hxr else 0.0,
                qpp_period[i],
                qpp_energy[i],
                qpp_q[i],
                qpp_sig,
                mag_bt[i] if has_mag else 0.55,
                mag_bz[i] if has_mag else -0.05,
                mag_var if has_mag else 0.3,
                swis_speed,
                beta_log,
                mach_a,
                sharp_flux[i],
                sharp_shear[i],
                gnn_coupling[i],
                symp_sum,
                completeness,
            ], dtype=np.float32)

        # Build forward-looking horizon binary labels: 1 if M+ flare occurs in (t, t + horizon]
        y_horizons: Dict[str, np.ndarray] = {}
        for key, h_min in zip(HORIZON_KEYS, FORECAST_HORIZONS_MIN):
            steps = max(1, h_min // self.cadence_minutes)
            y_h = np.zeros(num_samples, dtype=np.int32)
            for i in range(num_samples):
                hi = min(num_samples, i + steps + 1)
                if np.any(y_m_plus_now[i:hi] == 1):
                    y_h[i] = 1
            y_horizons[key] = y_h

        return SolarDatasetBundle(
            X=X,
            y_horizons=y_horizons,
            y_goes_class=y_goes_class,
            timestamps=pd.Series(timestamps),
            event_ids=event_ids,
        )
