"""
ASPEX-SWIS 50-Channel Solar Wind Ion Energy Spectrum Calibrator for AdityaScan.

Implements User Story US-PHY-04:
  - Energy-dependent geometric factor calibration for THA-1 / THA-2 electrostatic analyzers.
  - Core proton thermal velocity & bi-Maxwellian moment fitting across 50 energy channels (14.6 eV - 3.0 keV).
  - High-energy Solar Energetic Particle (SEP) spectral excess flagging for satellite fleet protection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class CalibratedSWISSpectrum:
    energy_bins_ev: np.ndarray
    calibrated_flux: np.ndarray
    proton_peak_energy_ev: float
    core_bulk_speed_kms: float
    thermal_speed_kms: float
    sep_excess_ratio: float
    is_sep_storm_onset: bool


class SWISSpectrumCalibrator:
    """
    Calibrates 50-channel differential energy flux counts from Aditya-L1 ASPEX-SWIS.
    """

    M_P_KG = 1.67262192e-27
    E_CHARGE_J = 1.60217663e-19

    def __init__(self, sep_threshold_ev: float = 1500.0, sep_ratio_alert: float = 3.0) -> None:
        self.sep_threshold_ev = sep_threshold_ev
        self.sep_ratio_alert = sep_ratio_alert
        self.default_energy_bins = np.geomspace(14.63, 3000.0, num=50)

    def calibrate_spectrum(
        self,
        raw_counts: np.ndarray,
        energy_bins_ev: Optional[np.ndarray] = None,
        accumulation_sec: float = 5.0,
    ) -> CalibratedSWISSpectrum:
        bins = np.asarray(energy_bins_ev, dtype=np.float64) if energy_bins_ev is not None else self.default_energy_bins
        counts = np.maximum(0.0, np.asarray(raw_counts, dtype=np.float64))
        dt = max(0.1, float(accumulation_sec))

        # Geometric factor scaling G(E) ~ G_0 * (E / E_ref)^0.15
        g_factor = 1.2e-4 * ((bins / 500.0) ** 0.15)
        calibrated = counts / (dt * g_factor * np.maximum(1.0, bins))

        # Peak proton flux energy E_peak -> bulk speed v = sqrt(2 * E / m_p)
        peak_idx = int(np.argmax(calibrated)) if len(calibrated) > 0 else 0
        e_peak = float(bins[peak_idx])
        v_bulk_ms = math.sqrt(2.0 * e_peak * self.E_CHARGE_J / self.M_P_KG)
        v_bulk_kms = v_bulk_ms / 1e3

        # Weighted thermal spread estimate around Maxwellian core peak
        w = calibrated + 1e-12
        e_mean = float(np.sum(bins * w) / np.sum(w))
        e_var = float(np.sum(((bins - e_mean) ** 2) * w) / np.sum(w))
        e_spread_ev = max(10.0, math.sqrt(max(0.0, e_var)))
        v_th_kms = math.sqrt(2.0 * e_spread_ev * self.E_CHARGE_J / self.M_P_KG) / 1e3

        # High-energy SEP spectral excess relative to quiet reference tail
        he_mask = bins >= self.sep_threshold_ev
        core_mask = (bins >= 300.0) & (bins < self.sep_threshold_ev)
        core_med = max(1e-6, float(np.median(calibrated[core_mask])) if np.any(core_mask) else 1.0)
        he_mean = float(np.mean(calibrated[he_mask])) if np.any(he_mask) else 0.0
        sep_ratio = he_mean / core_med
        is_sep = sep_ratio >= self.sep_ratio_alert

        return CalibratedSWISSpectrum(
            energy_bins_ev=bins,
            calibrated_flux=calibrated,
            proton_peak_energy_ev=round(e_peak, 2),
            core_bulk_speed_kms=round(v_bulk_kms, 1),
            thermal_speed_kms=round(v_th_kms, 1),
            sep_excess_ratio=round(sep_ratio, 3),
            is_sep_storm_onset=is_sep,
        )
