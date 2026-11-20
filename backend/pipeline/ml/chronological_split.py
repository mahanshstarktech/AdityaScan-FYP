"""
Solar Cycle 25 Chronological Dataset Split Generator.
Guarantees forward-in-time train/val/test partitioning with zero temporal data leakage.
AdityaScan US-ML-02 core deliverable.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

@dataclass
class TemporalSplitResult:
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    quarantine_hours: float
    train_date_range: Tuple[str, str]
    val_date_range: Tuple[str, str]
    test_date_range: Tuple[str, str]
    flare_distribution: Dict[str, Dict[str, int]]

class ChronologicalSplitter:
    """
    Chronological forward-facing partitioner for high-cadence solar telemetry.
    Applies strict quarantine gaps between train, validation, and test splits
    to prevent temporal leakage from autoregressive sliding window sequences.
    """
    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        quarantine_buffer_hours: float = 24.0,
    ) -> None:
        assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Split ratios must sum to 1.0"
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.quarantine_buffer_hours = quarantine_buffer_hours

    def split(self, timestamps: pd.Series, flare_labels: Optional[pd.Series] = None) -> TemporalSplitResult:
        """Partition chronological timestamps with buffer isolation."""
        sorted_order = np.argsort(timestamps.values)
        sorted_times = timestamps.iloc[sorted_order].reset_index(drop=True)
        # Convert to UTC epoch nanoseconds once for O(log N) boundary search
        sorted_ns = sorted_times.astype("int64").values
        quarantine_ns = int(self.quarantine_buffer_hours * 3600 * 1e9)
        n = len(sorted_times)

        train_cutoff_idx = int(n * self.train_ratio)
        val_cutoff_idx = int(n * (self.train_ratio + self.val_ratio))

        val_start_ns = sorted_ns[train_cutoff_idx] + quarantine_ns
        val_start_idx = int(np.searchsorted(sorted_ns, val_start_ns))
        val_start_idx = max(train_cutoff_idx + 1, min(val_start_idx, val_cutoff_idx - 1))

        test_start_ns = sorted_ns[val_cutoff_idx] + quarantine_ns
        test_start_idx = int(np.searchsorted(sorted_ns, test_start_ns))
        test_start_idx = max(val_cutoff_idx + 1, min(test_start_idx, n - 1))

        train_idx = sorted_order[:train_cutoff_idx]
        val_idx = sorted_order[val_start_idx:val_cutoff_idx]
        test_idx = sorted_order[test_start_idx:]

        distributions = {}
        if flare_labels is not None:
            for split_name, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
                labels_subset = flare_labels.iloc[idxs]
                counts = labels_subset.value_counts().to_dict()
                distributions[split_name] = {str(k): int(v) for k, v in counts.items()}

        logger.info(
            "Chronological split completed: Train=%d, Val=%d, Test=%d (Purged %d buffer samples)",
            len(train_idx), len(val_idx), len(test_idx), n - (len(train_idx) + len(val_idx) + len(test_idx))
        )

        return TemporalSplitResult(
            train_indices=train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
            quarantine_hours=self.quarantine_buffer_hours,
            train_date_range=(str(sorted_times.iloc[0]), str(sorted_times.iloc[train_cutoff_idx - 1])),
            val_date_range=(str(sorted_times.iloc[val_start_idx]), str(sorted_times.iloc[val_cutoff_idx - 1])),
            test_date_range=(str(sorted_times.iloc[test_start_idx]), str(sorted_times.iloc[-1])),
            flare_distribution=distributions
        )

    def split_with_calibration(
        self, timestamps: pd.Series, cal_fraction_of_val: float = 0.50
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits sorted data into Train, Validation (temperature fitting),
        Calibration (split conformal quantile fitting), and Test indices.
        """
        res = self.split(timestamps)
        n_val = len(res.val_indices)
        split_pt = max(1, int(n_val * (1.0 - cal_fraction_of_val)))
        val_fit_idx = res.val_indices[:split_pt]
        cal_holdout_idx = res.val_indices[split_pt:]
        return res.train_indices, val_fit_idx, cal_holdout_idx, res.test_indices