"""
Asynchronous Model Inference Background Worker for AdityaScan.

Executes low-latency ONNX Hybrid Ensemble evaluations on live ring buffers:
  - Ingests live telemetry snapshots pushed by NOAA/PRADAN pollers.
  - Maintains thread-safe cached InferenceResult with epistemic drift alarms.
  - Supplies REST and WebSocket consumers with sub-millisecond nowcast data.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pipeline.ml.inference_engine import (
    AdityaScanInferenceEngine,
    InferenceResult,
    get_inference_engine,
)

logger = logging.getLogger(__name__)


class AsyncInferenceWorker:
    """
    Background worker maintaining a rolling telemetry snapshot and inference cache.
    """

    def __init__(
        self,
        engine: Optional[AdityaScanInferenceEngine] = None,
        cadence_seconds: float = 10.0,
        epistemic_drift_threshold: float = 0.20,
    ) -> None:
        self.engine = engine or get_inference_engine()
        self.cadence_seconds = cadence_seconds
        self.epistemic_drift_threshold = epistemic_drift_threshold
        self._latest_snapshot: Dict[str, Any] = {}
        self._latest_result: Optional[InferenceResult] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.drift_alert_active: bool = False

    def submit_telemetry_snapshot(self, **telemetry_kwargs: Any) -> InferenceResult:
        """
        Updates the latest multi-modal telemetry snapshot and immediately refreshes
        the cached inference prediction in a thread-safe atomic block.
        """
        with self._lock:
            self._latest_snapshot = dict(telemetry_kwargs)
        res = self.engine.predict(**telemetry_kwargs)
        with self._lock:
            self._latest_result = res
            self.drift_alert_active = res.epistemic_std >= self.epistemic_drift_threshold
        if self.drift_alert_active:
            logger.warning("Epistemic ensemble disagreement elevated: sigma=%.3f", res.epistemic_std)
        return res

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("AsyncInferenceWorker started (cadence=%.1fs, backend=%s)", self.cadence_seconds, self.engine.engine_type)

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("AsyncInferenceWorker stopped.")

    def get_latest_inference(self) -> InferenceResult:
        with self._lock:
            snap = dict(self._latest_snapshot)
            cached = self._latest_result
        if cached is None:
            return self.submit_telemetry_snapshot(**snap)
        return cached

    def _run_loop(self) -> None:
        while self._running:
            try:
                with self._lock:
                    snap = dict(self._latest_snapshot)
                res = self.engine.predict(**snap)
                with self._lock:
                    self._latest_result = res
                    self.drift_alert_active = res.epistemic_std >= self.epistemic_drift_threshold
            except Exception as exc:
                logger.error("Error during background inference cycle: %s", exc)
            time.sleep(self.cadence_seconds)


_global_worker: Optional[AsyncInferenceWorker] = None


def get_inference_worker() -> AsyncInferenceWorker:
    global _global_worker
    if _global_worker is None:
        _global_worker = AsyncInferenceWorker()
    return _global_worker
