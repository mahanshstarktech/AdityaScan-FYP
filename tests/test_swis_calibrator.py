"""
Unit tests for ASPEX-SWIS 50-channel Energy Spectrum Calibrator.
"""

import numpy as np
import pytest

from pipeline.physics.swis_spectrum_calibrator import SWISSpectrumCalibrator


def test_quiet_solar_wind_maxwellian_spectrum():
    cal = SWISSpectrumCalibrator()
    bins = np.geomspace(14.63, 3000.0, num=50)
    # Peak near 900 eV (~415 km/s proton flow), negligible >1.5 keV SEP tail
    raw_counts = 8000.0 * np.exp(-((np.log10(bins) - np.log10(900.0)) ** 2) / 0.04)
    res = cal.calibrate_spectrum(raw_counts, energy_bins_ev=bins)

    assert 350.0 < res.core_bulk_speed_kms < 480.0
    assert res.thermal_speed_kms > 0.0
    assert res.is_sep_storm_onset is False


def test_sep_energetic_storm_spectrum():
    cal = SWISSpectrumCalibrator(sep_threshold_ev=1500.0, sep_ratio_alert=1.5)
    bins = np.geomspace(14.63, 3000.0, num=50)
    raw_counts = 1000.0 * np.exp(-((np.log10(bins) - np.log10(800.0)) ** 2) / 0.05)
    # Inject strong high-energy SEP flux bump above 1.5 keV
    raw_counts[bins >= 1500.0] += 12000.0

    res = cal.calibrate_spectrum(raw_counts, energy_bins_ev=bins)
    assert res.sep_excess_ratio >= 1.5
    assert res.is_sep_storm_onset is True
