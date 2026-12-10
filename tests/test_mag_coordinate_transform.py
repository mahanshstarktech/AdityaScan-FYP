"""
Unit tests for MAGCoordinateTransformer (GSE -> GSM rotation & Newell coupling).
"""

import numpy as np
import pytest

from pipeline.physics.mag_coordinate_transform import MAGCoordinateTransformer


def test_gse_gsm_rotation_orthogonality():
    tf = MAGCoordinateTransformer()
    R = tf.rotation_matrix_gse_to_gsm(23.5)
    # Orthogonal SO(3): R^T R = I and det(R) = +1
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert pytest.approx(np.linalg.det(R), abs=1e-6) == 1.0


def test_southward_bz_clock_angle_and_newell_coupling():
    tf = MAGCoordinateTransformer(spacecraft_bias_nt=(0.2, -0.1, 0.0))
    # Purely southward IMF Bz = -18 nT -> clock angle ~ 180 deg, high coupling
    storm = tf.transform_to_gsm(bx_gse=2.2, by_gse=-0.1, bz_gse=-18.0, dipole_roll_deg=0.0, solar_wind_speed_kms=750.0)
    # Northward quiet IMF Bz = +6 nT -> clock angle ~ 0 deg, near-zero coupling
    quiet = tf.transform_to_gsm(bx_gse=2.2, by_gse=-0.1, bz_gse=6.0, dipole_roll_deg=0.0, solar_wind_speed_kms=380.0)

    assert pytest.approx(storm.clock_angle_deg, abs=1.0) == 180.0
    assert storm.is_southward_reconnection is True
    assert quiet.is_southward_reconnection is False
    assert storm.newell_coupling_idx > quiet.newell_coupling_idx * 10.0
