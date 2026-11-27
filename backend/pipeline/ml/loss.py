"""
Composite Class-Balanced Focal Loss with Brier Calibration Penalty for Solar Flare Forecasting.

Implements:
  1. Multi-class Focal Loss (Lin et al. 2017) with focusing parameter gamma = 2.0
     and inverse class frequency weighting to penalize dominant quiet-Sun classes.
  2. Brier Score Calibration penalty to minimize Expected Calibration Error (ECE).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


class FocalBrierLossCalculator:
    """
    Calculates vectorized composite focal and Brier loss metrics across multi-horizon forecasts.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha_weights: Optional[List[float]] = None,
        brier_weight: float = 0.25,
        label_smoothing: float = 0.0,
    ) -> None:
        self.gamma = gamma
        # Default alpha weights for [B/Quiet, C, M, X, X+]
        self.alpha_weights = alpha_weights if alpha_weights else [0.05, 0.15, 0.35, 0.75, 1.25]
        self.brier_weight = brier_weight
        self.label_smoothing = max(0.0, min(0.2, label_smoothing))

    def compute_loss(
        self,
        pred_probs: np.ndarray,  # [B, C]
        target_labels: np.ndarray,  # [B]
    ) -> Tuple[float, Dict[str, float]]:
        """
        Computes vectorized focal loss and Brier score with optional label smoothing.
        """
        B, C = pred_probs.shape
        if B == 0:
            return 0.0, {"total_loss": 0.0, "focal_loss": 0.0, "brier_score": 0.0}

        eps = 1e-7
        probs = np.clip(pred_probs, eps, 1.0 - eps)
        targets = np.asarray(target_labels, dtype=np.int64)

        one_hot = np.zeros((B, C), dtype=np.float64)
        one_hot[np.arange(B), targets] = 1.0
        if self.label_smoothing > 0.0:
            one_hot = one_hot * (1.0 - self.label_smoothing) + self.label_smoothing / C

        p_t = probs[np.arange(B), targets]
        alpha_arr = np.array(
            [self.alpha_weights[t] if t < len(self.alpha_weights) else 1.0 for t in targets],
            dtype=np.float64,
        )

        focal_vec = -alpha_arr * ((1.0 - p_t) ** self.gamma) * np.log(p_t)
        brier_vec = np.sum((probs - one_hot) ** 2, axis=1)

        mean_focal = float(np.mean(focal_vec))
        mean_brier = float(np.mean(brier_vec))
        total_loss = mean_focal + self.brier_weight * mean_brier

        return float(total_loss), {
            "total_loss": round(total_loss, 4),
            "focal_loss": round(mean_focal, 4),
            "brier_score": round(mean_brier, 4),
        }
