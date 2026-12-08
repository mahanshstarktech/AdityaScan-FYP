"""
Aditya-L1 MAG Coordinate Transformation (GSE -> GSM) & Magnetospheric Coupling Calibrator.

Implements User Story US-PHY-04:
  - Orthogonal Geocentric Solar Ecliptic (GSE) to Geocentric Solar Magnetospheric (GSM)
    dipole rotation around X_gse by dipole tilt angle mu(t).
  - Triaxial fluxgate spacecraft baseline offset subtraction.
  - IMF Clock Angle (theta_c), Cone Angle, and Newell Magnetospheric Coupling Function (dPhi_MP/dt).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class GSMMagneticVector:
    bx_gsm: float
    by_gsm: float
    bz_gsm: float
    b_total: float
    clock_angle_deg: float
    cone_angle_deg: float
    newell_coupling_idx: float
    is_southward_reconnection: bool


class MAGCoordinateTransformer:
    """
    Converts L2 GSE interplanetary magnetic field measurements into GSM coordinates
    to quantify geomagnetic reconnection efficiency at Earth's dayside magnetopause.
    """

    def __init__(self, spacecraft_bias_nt: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self.bias = np.asarray(spacecraft_bias_nt, dtype=np.float64)

    def rotation_matrix_gse_to_gsm(self, dipole_roll_deg: float) -> np.ndarray:
        """Constructs SO(3) orthogonal rotation around the Sun-Earth X_gse axis."""
        psi = math.radians(dipole_roll_deg)
        c, s = math.cos(psi), math.sin(psi)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, c, s],
                [0.0, -s, c],
            ],
            dtype=np.float64,
        )

    def transform_to_gsm(
        self,
        bx_gse: float,
        by_gse: float,
        bz_gse: float,
        dipole_roll_deg: float = 0.0,
        solar_wind_speed_kms: float = 400.0,
    ) -> GSMMagneticVector:
        raw_gse = np.array([bx_gse, by_gse, bz_gse], dtype=np.float64) - self.bias
        R = self.rotation_matrix_gse_to_gsm(dipole_roll_deg)
        gsm = R @ raw_gse

        bx, by, bz = float(gsm[0]), float(gsm[1]), float(gsm[2])
        b_tot = math.sqrt(bx ** 2 + by ** 2 + bz ** 2)
        b_yz = math.sqrt(by ** 2 + bz ** 2)

        # Clock angle theta_c = atan2(By, Bz) in [0, 360) -> 180 deg = pure southward Bz < 0
        clock_rad = math.atan2(by, bz)
        clock_deg = (math.degrees(clock_rad) + 360.0) % 360.0

        # Cone angle = acos(|Bx| / |B|)
        cone_deg = math.degrees(math.acos(min(1.0, abs(bx) / max(1e-6, b_tot)))) if b_tot > 0 else 0.0

        # Newell et al. (2007) magnetospheric coupling: v^(4/3) * Bt^(2/3) * sin^(8/3)(theta_c / 2)
        v_sw = max(100.0, float(solar_wind_speed_kms))
        sin_term = abs(math.sin(clock_rad / 2.0)) ** (8.0 / 3.0)
        newell = (v_sw ** (4.0 / 3.0)) * (max(0.1, b_yz) ** (2.0 / 3.0)) * sin_term

        return GSMMagneticVector(
            bx_gsm=round(bx, 3),
            by_gsm=round(by, 3),
            bz_gsm=round(bz, 3),
            b_total=round(b_tot, 3),
            clock_angle_deg=round(clock_deg, 2),
            cone_angle_deg=round(cone_deg, 2),
            newell_coupling_idx=round(newell, 1),
            is_southward_reconnection=(bz < -5.0),
        )
