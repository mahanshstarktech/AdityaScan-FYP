"""
AdityaScan Production ONNX Model Export Utility.

Trains or exports the calibrated multi-modal AdityaScan Neural Fusion network
to compliant ONNX Opset 17 binary format (with baked Z-score scaling, gated
attention residual block, and temperature scaling) and validates it against
onnxruntime.InferenceSession.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_advanced_ai import train_and_export

logger = logging.getLogger("export_onnx")


def export_onnx(
    output_path: str = "models/adityscan_fusion_v4.onnx",
    num_samples: int = 8000,
    epochs: int = 60,
) -> dict:
    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = REPO_ROOT / out_file
    return train_and_export(output_onnx=out_file, num_samples=num_samples, epochs=epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AdityaScan Production ONNX Exporter")
    parser.add_argument("--output", default="models/adityscan_fusion_v4.onnx", help="Path to output ONNX file")
    parser.add_argument("--samples", type=int, default=8000, help="Dataset window count")
    parser.add_argument("--epochs", type=int, default=60, help="AdamW training epochs")
    args = parser.parse_args()
    export_onnx(args.output, args.samples, args.epochs)
