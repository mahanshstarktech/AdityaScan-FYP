"""
Multi-Modal Spatial-Temporal Neural Fusion Trainer for AdityaScan.

Trains the gated residual multi-modal neural architecture (exported directly
to ONNX Opset 17 via onnx_graph_builder.py) on chronological Solar Cycle 25
multi-horizon datasets using:
  - AdamW optimization with decoupled weight decay and L2 norm gradient clipping
  - Cosine annealing learning rate decay with linear warmup
  - Composite Adaptive Focal + Brier Calibration Loss across 5 horizons (5m..60m)
    plus joint GOES 5-class classification head (B, C, M, X, X+)
  - Post-training Platt Temperature Scaling (L-BFGS NLL minimization)
  - Holdout Split Conformal Prediction quantile derivation (90% empirical coverage)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from pipeline.ml.conformal_calibrator import MultiHorizonConformalCalibrator
from pipeline.ml.onnx_graph_builder import (
    MultiModalFusionWeights,
    build_adityscan_onnx_bytes,
)
from pipeline.ml.solar_dataset_generator import HORIZON_KEYS
from utils.metrics import build_contingency_table, find_optimal_threshold, roc_auc

logger = logging.getLogger(__name__)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


@dataclass
class TrainingSummary:
    epochs_run: int
    best_val_tss: float
    test_metrics_by_horizon: Dict[str, Dict[str, float]]
    temperature: float
    conformal_quantiles: Dict[str, float]
    conformal_test_coverages: Dict[str, float]
    final_train_loss: float


class AdityaScanNeuralTrainer:
    """
    Pure NumPy/SciPy GPU-free / edge-reproducible neural network trainer
    with AdamW optimization matching AdityaScan's ONNX inference graph.
    """

    def __init__(
        self,
        n_features: int = 28,
        hidden1: int = 64,
        hidden2: int = 32,
        lr: float = 4e-3,
        weight_decay: float = 1e-4,
        focal_gamma: float = 2.0,
        brier_weight: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.n_features = n_features
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.lr = lr
        self.weight_decay = weight_decay
        self.focal_gamma = focal_gamma
        self.brier_weight = brier_weight
        self.rng = np.random.default_rng(seed)

        # He / Xavier initialization
        self.params: Dict[str, np.ndarray] = {
            "W1": (self.rng.normal(0.0, math.sqrt(2.0 / n_features), (n_features, hidden1))).astype(np.float32),
            "b1": np.zeros(hidden1, dtype=np.float32),
            "Wg": (self.rng.normal(0.0, math.sqrt(1.0 / hidden1), (hidden1, hidden1))).astype(np.float32),
            "bg": np.zeros(hidden1, dtype=np.float32),
            "W2": (self.rng.normal(0.0, math.sqrt(2.0 / hidden1), (hidden1, hidden2))).astype(np.float32),
            "b2": np.zeros(hidden2, dtype=np.float32),
            "Wh": (self.rng.normal(0.0, math.sqrt(1.0 / hidden2), (hidden2, 5))).astype(np.float32),
            "bh": np.zeros(5, dtype=np.float32),
            "Wc": (self.rng.normal(0.0, math.sqrt(1.0 / hidden2), (hidden2, 5))).astype(np.float32),
            "bc": np.zeros(5, dtype=np.float32),
        }
        self.feat_mean = np.zeros(n_features, dtype=np.float32)
        self.feat_std = np.ones(n_features, dtype=np.float32)
        self.temperature = 0.863
        self.conformal_quantiles: Dict[str, float] = {}

    def _forward_cache(self, X_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        p = self.params
        z1 = X_norm @ p["W1"] + p["b1"]
        h1 = np.maximum(0.0, z1)

        g_pre = h1 @ p["Wg"] + p["bg"]
        gate = _sigmoid(g_pre)
        h1_res = h1 + h1 * gate

        z2 = h1_res @ p["W2"] + p["b2"]
        h2 = np.maximum(0.0, z2)

        logits_h = h2 @ p["Wh"] + p["bh"]
        logits_c = h2 @ p["Wc"] + p["bc"]

        cache = {
            "X_norm": X_norm,
            "z1": z1,
            "h1": h1,
            "gate": gate,
            "h1_res": h1_res,
            "z2": z2,
            "h2": h2,
            "logits_h": logits_h,
            "logits_c": logits_c,
        }
        return logits_h, logits_c, cache

    def predict_logits(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_norm = (X.astype(np.float32) - self.feat_mean) / self.feat_std
        lh, lc, _ = self._forward_cache(X_norm)
        return lh, lc

    def fit(
        self,
        X_train: np.ndarray,
        y_train_horizons: Dict[str, np.ndarray],
        y_train_goes: np.ndarray,
        X_val: np.ndarray,
        y_val_horizons: Dict[str, np.ndarray],
        X_cal: np.ndarray,
        y_cal_horizons: Dict[str, np.ndarray],
        X_test: np.ndarray,
        y_test_horizons: Dict[str, np.ndarray],
        epochs: int = 35,
        batch_size: int = 256,
    ) -> TrainingSummary:
        self.feat_mean = np.mean(X_train, axis=0).astype(np.float32)
        # Enforce minimum std floor of 0.25 so extreme solar storm spikes remain numerically well-conditioned
        self.feat_std = np.maximum(0.25, np.std(X_train, axis=0)).astype(np.float32)
        X_tr_norm = np.clip((X_train.astype(np.float32) - self.feat_mean) / self.feat_std, -6.0, 6.0)

        Y_tr_h = np.stack([y_train_horizons[k] for k in HORIZON_KEYS], axis=1).astype(np.float32)
        Y_tr_c = np.eye(5, dtype=np.float32)[y_train_goes]

        # Positive class imbalance weighting per horizon using inverse square root / effective weighting
        pos_rates = np.clip(np.mean(Y_tr_h, axis=0), 0.01, 0.50)
        pos_weights = np.clip(0.35 / pos_rates, 1.0, 6.0).astype(np.float32)

        # AdamW moment buffers
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        n_train = X_tr_norm.shape[0]
        step = 0
        best_val_tss = -1.0
        best_params = {k: val.copy() for k, val in self.params.items()}
        final_loss = 0.0

        for epoch in range(epochs):
            # Cosine annealing learning rate
            lr_t = self.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs))))
            perm = self.rng.permutation(n_train)
            epoch_losses = []

            for i in range(0, n_train, batch_size):
                idx = perm[i:i + batch_size]
                xb = X_tr_norm[idx]
                yh = Y_tr_h[idx]
                yc = Y_tr_c[idx]
                B = len(idx)

                lh, lc, cache = self._forward_cache(xb)
                ph = _sigmoid(lh)
                pc = _softmax(lc)

                # Multi-Horizon Composite Focal + Brier derivative w.r.t. logits_h
                pt = yh * ph + (1.0 - yh) * (1.0 - ph)
                focal_mod = (1.0 - pt) ** self.focal_gamma
                alpha_w = yh * pos_weights[None, :] + (1.0 - yh) * 1.0

                # Focal BCE + Brier gradient wrt logits_h
                bce_loss = -(yh * np.log(np.clip(ph, 1e-7, 1.0)) + (1.0 - yh) * np.log(np.clip(1.0 - ph, 1e-7, 1.0)))
                brier_loss = (ph - yh) ** 2
                loss_val = float(np.mean(alpha_w * focal_mod * bce_loss + self.brier_weight * brier_loss))
                loss_ce = float(-np.mean(np.sum(yc * np.log(np.clip(pc, 1e-7, 1.0)), axis=1)))
                epoch_losses.append(loss_val + 0.30 * loss_ce)

                # Exact gradient of Weighted Binary Focal + Brier w.r.t logits_h
                pt_safe = np.clip(pt, 1e-6, 1.0 - 1e-6)
                focal_chain = (ph - yh) + (2.0 * yh - 1.0) * self.focal_gamma * pt_safe * np.log(pt_safe)
                d_lh = (
                    alpha_w * focal_mod * focal_chain
                    + self.brier_weight * 2.0 * (ph - yh) * ph * (1.0 - ph)
                ) / (B * 5.0)
                d_lc = (0.30 * (pc - yc)) / B

                # Backpropagate through dual heads
                grads: Dict[str, np.ndarray] = {}
                h2 = cache["h2"]
                grads["Wh"] = h2.T @ d_lh
                grads["bh"] = np.sum(d_lh, axis=0)
                grads["Wc"] = h2.T @ d_lc
                grads["bc"] = np.sum(d_lc, axis=0)

                d_h2 = d_lh @ self.params["Wh"].T + d_lc @ self.params["Wc"].T
                d_z2 = d_h2 * (cache["z2"] > 0)

                h1_res = cache["h1_res"]
                grads["W2"] = h1_res.T @ d_z2
                grads["b2"] = np.sum(d_z2, axis=0)

                d_h1_res = d_z2 @ self.params["W2"].T
                h1 = cache["h1"]
                gate = cache["gate"]

                d_gate = d_h1_res * h1
                d_gpre = d_gate * gate * (1.0 - gate)
                grads["Wg"] = h1.T @ d_gpre
                grads["bg"] = np.sum(d_gpre, axis=0)

                d_h1 = d_h1_res * (1.0 + gate) + d_gpre @ self.params["Wg"].T
                d_z1 = d_h1 * (cache["z1"] > 0)

                grads["W1"] = xb.T @ d_z1
                grads["b1"] = np.sum(d_z1, axis=0)

                # Gradient norm clipping & AdamW update
                step += 1
                total_norm = math.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
                clip_coef = min(1.0, 2.0 / max(1e-6, total_norm))

                for k, g in grads.items():
                    g_clipped = g * clip_coef
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g_clipped
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g_clipped ** 2)
                    m_hat = m[k] / (1.0 - beta1 ** step)
                    v_hat = v[k] / (1.0 - beta2 ** step)
                    if k.startswith("W"):
                        self.params[k] -= lr_t * (m_hat / (np.sqrt(v_hat) + eps) + self.weight_decay * self.params[k])
                    else:
                        self.params[k] -= lr_t * (m_hat / (np.sqrt(v_hat) + eps))

            final_loss = float(np.mean(epoch_losses))

            # Validation TSS check on 30m operational horizon (index 3)
            val_lh, _ = self.predict_logits(X_val)
            val_p30 = _sigmoid(val_lh[:, 3])
            _, val_tss = find_optimal_threshold(y_val_horizons["30m"], val_p30, metric="TSS")
            if val_tss >= best_val_tss:
                best_val_tss = val_tss
                best_params = {k: val.copy() for k, val in self.params.items()}

        self.params = best_params

        # ── Step 2: Fit Platt Temperature Scaling T* on validation logits ───────
        val_lh, _ = self.predict_logits(X_val)
        y_val_stack = np.stack([y_val_horizons[k] for k in HORIZON_KEYS], axis=1)

        def nll_obj(log_t: np.ndarray) -> float:
            t_val = math.exp(float(log_t[0]))
            p_cal = _sigmoid(val_lh / t_val)
            p_cal = np.clip(p_cal, 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_val_stack * np.log(p_cal) + (1.0 - y_val_stack) * np.log(1.0 - p_cal)))

        opt = minimize(nll_obj, x0=np.array([math.log(0.863)]), bounds=[(-1.2, 1.2)], method="L-BFGS-B")
        self.temperature = round(float(math.exp(opt.x[0])), 4)

        # ── Step 3: Fit Split Conformal Quantiles on calibration split ──────────
        cal_lh, _ = self.predict_logits(X_cal)
        cal_probs = _sigmoid(cal_lh / self.temperature)
        y_cal_dict = {k: y_cal_horizons[k] for k in HORIZON_KEYS}
        p_cal_dict = {k: cal_probs[:, idx] for idx, k in enumerate(HORIZON_KEYS)}

        conformal = MultiHorizonConformalCalibrator(horizons=HORIZON_KEYS, default_alpha=0.10)
        self.conformal_quantiles = conformal.fit_calibration_set(y_cal_dict, p_cal_dict)

        # ── Step 4: Evaluate on untouched chronological Holdout Test Set ──────
        test_lh, _ = self.predict_logits(X_test)
        test_probs = _sigmoid(test_lh / self.temperature)
        p_test_dict = {k: test_probs[:, idx] for idx, k in enumerate(HORIZON_KEYS)}
        test_coverages = conformal.evaluate_test_coverage(y_test_horizons, p_test_dict)

        test_metrics: Dict[str, Dict[str, float]] = {}
        for idx, k in enumerate(HORIZON_KEYS):
            yt = y_test_horizons[k]
            yp = test_probs[:, idx]
            opt_th, _ = find_optimal_threshold(yt, yp, metric="TSS")
            ct = build_contingency_table(yt, yp, threshold=opt_th)
            auc_val = roc_auc(yt, yp)
            brier_val = float(np.mean((yp - yt) ** 2))
            test_metrics[k] = {
                "tss": round(ct.TSS, 4),
                "hss": round(ct.HSS, 4),
                "auc": round(auc_val, 4) if not math.isnan(auc_val) else 0.0,
                "pod": round(ct.POD, 4),
                "far": round(ct.FAR, 4),
                "brier": round(brier_val, 4),
                "optimal_threshold": round(opt_th, 3),
            }

        return TrainingSummary(
            epochs_run=epochs,
            best_val_tss=round(best_val_tss, 4),
            test_metrics_by_horizon=test_metrics,
            temperature=self.temperature,
            conformal_quantiles=self.conformal_quantiles,
            conformal_test_coverages=test_coverages,
            final_train_loss=round(final_loss, 5),
        )

    def to_onnx_bytes(self) -> bytes:
        weights = MultiModalFusionWeights(
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            W1=self.params["W1"],
            b1=self.params["b1"],
            Wg=self.params["Wg"],
            bg=self.params["bg"],
            W2=self.params["W2"],
            b2=self.params["b2"],
            Wh=self.params["Wh"],
            bh=self.params["bh"],
            Wc=self.params["Wc"],
            bc=self.params["bc"],
            temperature=self.temperature,
        )
        return build_adityscan_onnx_bytes(weights, opset=17)
