"""
Pure-Python ONNX IR v8 / Opset 17 Neural Graph Serializer for AdityaScan.

Serializes trained multi-modal neural network weights and standardization
statistics directly into valid ONNX binary protobuf artifacts executable by
onnxruntime (CPUExecutionProvider / CoreMLExecutionProvider) without requiring
a heavyweight PyTorch runtime during edge deployment or CI export.

Graph Topology:
  input [B, D]
    -> (x - mean) / std  [Baked-in Z-score standardization]
    -> Linear1(D -> H1) + ReLU
    -> Residual Gate Branch: Linear_gate(H1 -> H1) + Sigmoid * Linear_res(H1 -> H1)
    -> LayerProj(H1 -> H2) + ReLU
    -> Multi-Horizon Head: Linear_h(H2 -> 5) -> Sigmoid -> horizon_probs [B, 5]
    -> GOES Severity Head: Linear_c(H2 -> 5) -> Softmax -> goes_probs    [B, 5]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def _varint(n: int) -> bytes:
    out = bytearray()
    n = int(n)
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _field_bytes(field_num: int, data: Union[bytes, str]) -> bytes:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _dim(d: Union[int, str]) -> bytes:
    if isinstance(d, str):
        return _field_bytes(2, d)
    return _field_varint(1, int(d))


def _tensor_type(elem_type: int, dims: Sequence[Union[int, str]]) -> bytes:
    shape_bytes = b"".join(_field_bytes(1, _dim(d)) for d in dims)
    t_tensor = _field_varint(1, elem_type) + _field_bytes(2, shape_bytes)
    return _field_bytes(1, t_tensor)


def _value_info(name: str, elem_type: int, dims: Sequence[Union[int, str]]) -> bytes:
    return _field_bytes(1, name) + _field_bytes(2, _tensor_type(elem_type, dims))


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    dims_bytes = b"".join(_field_varint(1, d) for d in arr.shape)
    return (
        dims_bytes
        + _field_varint(2, 1)  # FLOAT = 1
        + _field_bytes(8, name)
        + _field_bytes(9, arr.tobytes())
    )


def _attr_int(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3, type=20 (INT=2)
    return _field_bytes(1, name) + _field_varint(3, val) + _field_varint(20, 2)


def _node(
    inputs: Sequence[str],
    outputs: Sequence[str],
    op_type: str,
    name: str,
    attrs: Optional[List[bytes]] = None,
) -> bytes:
    b = b"".join(_field_bytes(1, i) for i in inputs)
    b += b"".join(_field_bytes(2, o) for o in outputs)
    b += _field_bytes(3, name)
    b += _field_bytes(4, op_type)
    if attrs:
        for a in attrs:
            b += _field_bytes(5, a)
    return b


@dataclass
class MultiModalFusionWeights:
    feat_mean: np.ndarray   # [D]
    feat_std: np.ndarray    # [D]
    W1: np.ndarray          # [D, H1]
    b1: np.ndarray          # [H1]
    Wg: np.ndarray          # [H1, H1] (Gated Attention Weight)
    bg: np.ndarray          # [H1]
    W2: np.ndarray          # [H1, H2]
    b2: np.ndarray          # [H2]
    Wh: np.ndarray          # [H2, 5]  (5 Horizon Logit Weights)
    bh: np.ndarray          # [5]
    Wc: np.ndarray          # [H2, 5]  (5 GOES Class Logit Weights)
    bc: np.ndarray          # [5]
    temperature: float = 0.863


def build_adityscan_onnx_bytes(weights: MultiModalFusionWeights, opset: int = 17) -> bytes:
    """
    Constructs a compliant ONNX Opset 17 protobuf binary for AdityaScan multi-modal fusion.
    Includes baked-in standardization and temperature scaling.
    """
    n_features = int(weights.feat_mean.shape[0])
    temp_inv = np.array([1.0 / max(1e-4, float(weights.temperature))], dtype=np.float32)

    initializers = [
        ("feat_mean", weights.feat_mean.astype(np.float32)),
        ("feat_std", np.maximum(1e-5, weights.feat_std).astype(np.float32)),
        ("W1", weights.W1.astype(np.float32)),
        ("b1", weights.b1.astype(np.float32)),
        ("Wg", weights.Wg.astype(np.float32)),
        ("bg", weights.bg.astype(np.float32)),
        ("W2", weights.W2.astype(np.float32)),
        ("b2", weights.b2.astype(np.float32)),
        ("Wh", weights.Wh.astype(np.float32)),
        ("bh", weights.bh.astype(np.float32)),
        ("Wc", weights.Wc.astype(np.float32)),
        ("bc", weights.bc.astype(np.float32)),
        ("temp_inv", temp_inv),
    ]

    nodes = [
        # Feature standardization: (x - mean) / std
        _node(["features", "feat_mean"], ["x_centered"], "Sub", "std_sub"),
        _node(["x_centered", "feat_std"], ["x_norm"], "Div", "std_div"),

        # Layer 1: hidden1 = Relu(x_norm @ W1 + b1)
        _node(["x_norm", "W1"], ["mm1"], "MatMul", "fc1_mm"),
        _node(["mm1", "b1"], ["add1"], "Add", "fc1_add"),
        _node(["add1"], ["h1"], "Relu", "fc1_relu"),

        # Physics Gated Attention Residual Block:
        # gate = Sigmoid(h1 @ Wg + bg); h1_gated = h1 * gate + h1
        _node(["h1", "Wg"], ["g_mm"], "MatMul", "gate_mm"),
        _node(["g_mm", "bg"], ["g_add"], "Add", "gate_add"),
        _node(["g_add"], ["gate_alpha"], "Sigmoid", "gate_sigmoid"),
        _node(["h1", "gate_alpha"], ["h1_scaled"], "Mul", "gate_mul"),
        _node(["h1", "h1_scaled"], ["h1_res"], "Add", "gate_residual"),

        # Layer 2: hidden2 = Relu(h1_res @ W2 + b2)
        _node(["h1_res", "W2"], ["mm2"], "MatMul", "fc2_mm"),
        _node(["mm2", "b2"], ["add2"], "Add", "fc2_add"),
        _node(["add2"], ["h2"], "Relu", "fc2_relu"),

        # Head A: Multi-Horizon Forecast Logits -> Temperature Scaling -> Sigmoid Probabilities
        _node(["h2", "Wh"], ["mh_mm"], "MatMul", "head_h_mm"),
        _node(["mh_mm", "bh"], ["mh_logits_raw"], "Add", "head_h_add"),
        _node(["mh_logits_raw", "temp_inv"], ["horizon_logits"], "Mul", "temp_scale_h"),
        _node(["horizon_logits"], ["horizon_probs"], "Sigmoid", "horizon_sigmoid"),

        # Head B: 5-Class GOES Severity Distribution -> Temperature Scaling -> Softmax
        _node(["h2", "Wc"], ["mc_mm"], "MatMul", "head_c_mm"),
        _node(["mc_mm", "bc"], ["mc_logits_raw"], "Add", "head_c_add"),
        _node(["mc_logits_raw", "temp_inv"], ["goes_logits"], "Mul", "temp_scale_c"),
        _node(["goes_logits"], ["goes_probs"], "Softmax", "goes_softmax", attrs=[_attr_int("axis", 1)]),
    ]

    graph_bytes = b"".join(_field_bytes(1, n) for n in nodes)
    graph_bytes += _field_bytes(2, "AdityaScan_MultiModal_Fusion_V4")
    for name, arr in initializers:
        graph_bytes += _field_bytes(5, _tensor_proto(name, arr))

    # Inputs & Outputs
    graph_bytes += _field_bytes(11, _value_info("features", 1, ["batch", n_features]))
    graph_bytes += _field_bytes(12, _value_info("horizon_probs", 1, ["batch", 5]))
    graph_bytes += _field_bytes(12, _value_info("goes_probs", 1, ["batch", 5]))

    opset_import = _field_bytes(1, "") + _field_varint(2, opset)
    model_bytes = (
        _field_varint(1, 8)  # ir_version = 8
        + _field_bytes(7, graph_bytes)
        + _field_bytes(8, opset_import)
        + _field_bytes(2, "AdityaScan-FYP-Exporter")
        + _field_varint(5, 420)  # model_version
    )
    return model_bytes
