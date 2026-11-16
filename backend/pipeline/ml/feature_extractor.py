"""
Unified 28-Feature Physics-Informed Multi-Modal Extractor for AdityaScan.

Transforms raw heterogeneous telemetry streams into standardized fixed-width
feature vectors for low-latency ONNX / Ensemble inference and sequential model inputs:
  [0..7]   SXR Thermal & Derivative Features (SoLEXS / GOES XRS)
  [8..12]  HXR Non-Thermal & Neupert Coupling (HEL1OS CdTe/CZT)
  [13..16] Wavelet QPP Precursor Signatures (Morlet CWT 10-300s)
  [17..22] In-Situ IMF & MHD Solar Wind State (MAG + ASPEX-SWIS)
  [23..26] Active Region Magnetic Complexity & Coronal Arcade GNN Coupling
  [27]     Modality Completeness Confidence Score [0..1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from pipeline.ml.active_region_graph_builder import (
    ActiveRegionGraphBuilder,
    ActiveRegionNode,
)
from pipeline.physics.plasma_beta_calculator import PlasmaBetaCalculator

FEATURE_NAMES: List[str] = [
    "sxr_log10_flux",           # 0: log10(GOES/SoLEXS 1-8A flux)
    "sxr_short_long_ratio",     # 1: 0.5-4A / 1-8A thermal hardness ratio
    "sxr_temp_mk_proxy",        # 2: Isothermal coronal temperature proxy (MK)
    "sxr_dlog_dt_1m",           # 3: 1-min logarithmic flux rise rate
    "sxr_d2log_dt2",            # 4: Curvature / acceleration of flare onset
    "sxr_zscore_5m",            # 5: 5-min baseline deviation
    "sxr_zscore_30m",           # 6: 30-min baseline deviation
    "solexs_count_log",         # 7: log10(SoLEXS SDD2 counts/s + 1)
    "hxr_cdte_log",             # 8: log10(HEL1OS CdTe 30-40 keV + 1)
    "hxr_czt_log",              # 9: log10(HEL1OS CZT 40-80 keV + 1)
    "hxr_spectral_gamma",       # 10: Power-law hardness index (non-thermal < 4.5)
    "neupert_integral_proxy",   # 11: Normalized cumulative HXR / SXR rise product
    "hope_trigger_flag",        # 12: 1.0 if impulsive HXR HOPE burst active
    "qpp_dominant_period_norm", # 13: Normalized dominant QPP period (10-300s)
    "qpp_bandpass_energy",      # 14: Log CWT QPP oscillatory energy
    "qpp_quality_factor",       # 15: Resonance Q-factor f0 / df
    "qpp_significant_flag",     # 16: 1.0 if exceeds 95% red-noise confidence
    "mag_b_total_nt",           # 17: Total IMF magnitude |B| (nT)
    "mag_bz_gsm_nt",            # 18: Southward magnetic component Bz (nT)
    "mag_variance_10s",         # 19: Sliding-window magnetic field turbulence
    "swis_speed_kms_norm",      # 20: Normalized solar wind bulk speed
    "mhd_plasma_beta_log",      # 21: log10(plasma beta_p)
    "mhd_alfven_mach",          # 22: Super-Alfvenic Mach number M_A
    "sharp_max_total_flux",     # 23: Max active region USFLUX (10^22 Mx)
    "sharp_shear_angle_norm",   # 24: Max shear fraction above 45 deg [0..1]
    "gnn_arcade_max_coupling",  # 25: Max coronal loop coupling w_ij
    "gnn_sympathetic_sum",      # 26: Summed multi-AR graph destabilization index
    "modality_completeness",    # 27: Weighted sensor coverage ratio [0..1]
]

N_MULTIMODAL_FEATURES = len(FEATURE_NAMES)


@dataclass
class ExtractedFeatureVector:
    values: np.ndarray
    feature_map: Dict[str, float]
    active_modalities: List[str]


class MultiModalFeatureExtractor:
    """
    Deterministic, fault-tolerant multi-modal physics feature extractor.
    Handles missing satellite payloads gracefully via physical neutral baselines
    and modality completeness scoring.
    """

    def __init__(self) -> None:
        self.graph_builder = ActiveRegionGraphBuilder()
        self.beta_calc = PlasmaBetaCalculator()

    def extract(
        self,
        goes_flux_1_8: float = 1.0e-7,
        goes_flux_05_4: Optional[float] = None,
        sxr_history: Optional[np.ndarray] = None,
        solexs_counts: Optional[float] = None,
        solexs_z: float = 0.0,
        helios_cdte: Optional[float] = None,
        helios_czt: Optional[float] = None,
        hope_triggered: bool = False,
        qpp_period_sec: float = 0.0,
        qpp_energy: float = 0.0,
        qpp_q_factor: float = 0.0,
        qpp_significant: bool = False,
        mag_bx: Optional[float] = None,
        mag_by: Optional[float] = None,
        mag_bz: Optional[float] = None,
        mag_variance: float = 1.0,
        swis_density_cm3: Optional[float] = None,
        swis_speed_kms: Optional[float] = None,
        swis_temp_k: Optional[float] = None,
        active_regions: Optional[List[dict]] = None,
    ) -> ExtractedFeatureVector:
        vec = np.zeros(N_MULTIMODAL_FEATURES, dtype=np.float32)
        active_modalities: List[str] = []

        # ── 1. SXR Thermal & Derivative Features ──────────────────────────────
        flux = max(1.0e-9, float(goes_flux_1_8))
        flux_short = max(1.0e-10, float(goes_flux_05_4)) if goes_flux_05_4 is not None else flux * 0.18
        log_f = math.log10(flux)
        ratio_sl = float(np.clip(flux_short / flux, 0.01, 1.5))
        # Thomas et al. (1985) GOES ratio temperature approximation (MK)
        temp_mk = float(np.clip(4.0 + 28.0 * math.sqrt(ratio_sl), 2.0, 35.0))

        dlog_dt = 0.0
        d2log_dt2 = 0.0
        z_5m = float(solexs_z)
        z_30m = float(solexs_z) * 0.85

        if sxr_history is not None and len(sxr_history) >= 3:
            hist = np.log10(np.maximum(1.0e-9, np.asarray(sxr_history, dtype=np.float64)))
            dlog_dt = float(hist[-1] - hist[-2])
            d2log_dt2 = float(hist[-1] - 2.0 * hist[-2] + hist[-3])
            mean_5 = float(np.mean(hist[-5:]))
            std_5 = max(0.05, float(np.std(hist[-5:])))
            z_5m = max(z_5m, (hist[-1] - mean_5) / std_5)
            mean_30 = float(np.mean(hist[-30:]))
            std_30 = max(0.05, float(np.std(hist[-30:])))
            z_30m = max(z_30m, (hist[-1] - mean_30) / std_30)

        slx_log = math.log10(max(1.0, float(solexs_counts) + 1.0)) if solexs_counts is not None else (log_f + 8.5)
        if solexs_counts is not None:
            active_modalities.append("SoLEXS")
        else:
            active_modalities.append("GOES-XRS")

        vec[0] = log_f
        vec[1] = ratio_sl
        vec[2] = temp_mk / 10.0  # Scaled to ~[0.2, 3.5]
        vec[3] = float(np.clip(dlog_dt, -2.0, 2.0))
        vec[4] = float(np.clip(d2log_dt2, -2.0, 2.0))
        vec[5] = float(np.clip(z_5m, -3.0, 12.0))
        vec[6] = float(np.clip(z_30m, -3.0, 12.0))
        vec[7] = slx_log

        # ── 2. HXR Non-Thermal & Neupert Coupling ─────────────────────────────
        hxr_present = helios_cdte is not None or helios_czt is not None
        cdte_val = max(0.0, float(helios_cdte)) if helios_cdte is not None else 12.0
        czt_val = max(0.0, float(helios_czt)) if helios_czt is not None else 5.0
        if hxr_present:
            active_modalities.append("HEL1OS")

        cdte_log = math.log10(cdte_val + 1.0)
        czt_log = math.log10(czt_val + 1.0)
        # Non-thermal spectral hardness gamma: harder spectrum (lower gamma) when CZT approaches CdTe
        hardness_ratio = (czt_val + 1.0) / (cdte_val + 1.0)
        gamma_idx = float(np.clip(6.2 - 3.0 * min(1.2, hardness_ratio), 2.0, 7.5))
        neupert_proxy = float(np.clip(cdte_log * max(0.05, dlog_dt + 0.15) + (0.8 if hope_triggered else 0.0), 0.0, 10.0))

        vec[8] = cdte_log
        vec[9] = czt_log
        vec[10] = gamma_idx
        vec[11] = neupert_proxy
        vec[12] = 1.0 if hope_triggered else 0.0

        # ── 3. Morlet CWT QPP Precursor Features ──────────────────────────────
        vec[13] = float(np.clip(qpp_period_sec / 300.0, 0.0, 1.0)) if qpp_period_sec > 0 else 0.0
        vec[14] = float(np.clip(math.log10(max(1.0, qpp_energy + 1.0)), 0.0, 6.0))
        vec[15] = float(np.clip(qpp_q_factor, 0.0, 15.0))
        vec[16] = 1.0 if qpp_significant else 0.0

        # ── 4. In-Situ IMF & MHD Solar Wind State ─────────────────────────────
        has_mag = mag_bz is not None
        bx = float(mag_bx) if mag_bx is not None else 1.0
        by = float(mag_by) if mag_by is not None else 2.0
        bz = float(mag_bz) if mag_bz is not None else -0.5
        b_tot = max(0.5, math.sqrt(bx ** 2 + by ** 2 + bz ** 2))
        if has_mag:
            active_modalities.append("MAG")

        has_swis = swis_density_cm3 is not None and swis_speed_kms is not None
        n_p = float(swis_density_cm3) if swis_density_cm3 is not None else 5.0
        v_sw = float(swis_speed_kms) if swis_speed_kms is not None else 400.0
        t_p = float(swis_temp_k) if swis_temp_k is not None else 85000.0
        if has_swis:
            active_modalities.append("ASPEX-SWIS")

        mhd = self.beta_calc.compute(0.0, n_p, v_sw, t_p, b_tot)
        beta_log = math.log10(max(1e-3, mhd.plasma_beta)) if mhd else 0.0
        mach_a = mhd.alfvenic_mach if mhd else 7.5

        vec[17] = float(np.clip(b_tot / 10.0, 0.0, 10.0))
        vec[18] = float(np.clip(bz / 10.0, -8.0, 8.0))
        vec[19] = float(np.clip(math.log10(max(1.0, mag_variance + 1.0)), 0.0, 4.0))
        vec[20] = float(np.clip(v_sw / 400.0, 0.4, 5.0))
        vec[21] = float(np.clip(beta_log, -3.0, 2.0))
        vec[22] = float(np.clip(mach_a / 10.0, 0.1, 4.0))

        # ── 5. Active Region Complexity & Coronal Arcade GNN Coupling ─────────
        max_flux = 0.5
        max_shear = 0.25
        max_coupling = 0.0
        symp_sum = 0.0
        has_sharp = False

        if active_regions and len(active_regions) > 0:
            has_sharp = True
            active_modalities.append("SDO-SHARP")
            ar_nodes: List[ActiveRegionNode] = []
            for idx, ar in enumerate(active_regions):
                if not isinstance(ar, dict):
                    continue
                flx = float(ar.get("total_flux", ar.get("flux_density_gauss", 1.0)))
                shr = float(ar.get("shear_angle_pct", 35.0)) / 100.0
                max_flux = max(max_flux, flx)
                max_shear = max(max_shear, shr)
                ar_nodes.append(
                    ActiveRegionNode(
                        ar_id=int(ar.get("ar_id", idx + 1)),
                        latitude_deg=float(ar.get("latitude_deg", 0.0)),
                        longitude_deg=float(ar.get("longitude_deg", 0.0)),
                        area_msh=float(ar.get("area_msh", 500.0)),
                        flux_density_gauss=flx,
                        polarity=int(ar.get("polarity", 1)),
                        features=list(ar.get("features", [0.0] * 21)),
                    )
                )
            if len(ar_nodes) > 1:
                _, _, edges = self.graph_builder.build_graph(ar_nodes)
                if edges:
                    weights = [e.arcade_coupling_weight for e in edges]
                    max_coupling = float(max(weights))
                    symp_sum = float(sum(weights))

        vec[23] = float(np.clip(max_flux, 0.0, 10.0))
        vec[24] = float(np.clip(max_shear, 0.0, 1.0))
        vec[25] = float(np.clip(max_coupling, 0.0, 1.5))
        vec[26] = float(np.clip(symp_sum, 0.0, 8.0))

        # ── 6. Modality Completeness Score ────────────────────────────────────
        completeness = (
            0.35
            + (0.20 if solexs_counts is not None else 0.0)
            + (0.20 if hxr_present else 0.0)
            + (0.15 if (has_mag or has_swis) else 0.0)
            + (0.10 if has_sharp else 0.0)
        )
        vec[27] = round(min(1.0, completeness), 3)

        fmap = {name: round(float(val), 5) for name, val in zip(FEATURE_NAMES, vec)}
        return ExtractedFeatureVector(values=vec, feature_map=fmap, active_modalities=active_modalities)
