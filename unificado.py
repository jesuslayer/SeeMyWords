"""Runtime of the unified model (one ONNX file for all words and «_nada»). numpy + onnxruntime only.

The landmark choice and the preparation below must match training exactly
(tools/prueba_modelo.py compares the outputs with the training code).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

import landmarks as lm

MAXLEN = 96  # longer segments are resampled, as in training
NADA = "_nada"

POSE_IDX = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
_LIP_PAIRS = [(61, 291), (185, 409), (40, 270), (39, 269), (37, 267), (146, 375), (91, 321), (181, 405), (84, 314),
              (78, 308), (191, 415), (80, 310), (81, 311), (82, 312), (95, 324), (88, 318), (178, 402), (87, 317)]
_LIP_MID = [0, 17, 13, 14]
_EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
_EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
FACE_IDX = [i for p in _LIP_PAIRS for i in p] + _LIP_MID + _EYE_R + _EYE_L
IDX = (list(range(lm.LHAND.start, lm.LHAND.stop)) + list(range(lm.RHAND.start, lm.RHAND.stop))
       + [lm.POSE.start + i for i in POSE_IDX] + [lm.FACE.start + i for i in FACE_IDX])


def preparar(seq: np.ndarray) -> np.ndarray:
    """(T,543,3) -> (1,T',points,2): x and y of the used points, NaN kept, float16 rounding like training."""
    x = np.asarray(seq, np.float32)[:, IDX, :2]
    if len(x) > MAXLEN:
        x = x[np.round(np.linspace(0, len(x) - 1, MAXLEN)).astype(int)]
    return x.astype(np.float16).astype(np.float32)[None]


def sha256(ruta: Path | str) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def _varint(n: int) -> bytes:
    b = bytearray()
    while n > 127:
        b.append(n & 127 | 128)
        n >>= 7
    b.append(n)
    return bytes(b)


def _campo(numero: int, datos: bytes) -> bytes:
    return _varint(numero << 3 | 2) + _varint(len(datos)) + datos


def con_salidas(modelo: bytes, nombres: list[str]) -> bytes:
    """The same ONNX model with inner tensors also listed as outputs. Weights and nodes are untouched.
    Protobuf merges a repeated «graph» field, so appending graph.output entries is enough."""
    salidas = b"".join(_campo(12, _campo(1, n.encode("utf-8"))) for n in nombres)  # GraphProto.output.name
    return modelo + _campo(7, salidas)                                             # ModelProto.graph


class Modelo:
    """One loaded model. `capas`: inner tensors to return as well (used by the personal layer)."""

    def __init__(self, ruta: Path | str, capas: list[str] | None = None, hilos: int = 2) -> None:
        import onnxruntime as ort
        datos = Path(ruta).read_bytes()
        self.capas = list(capas or [])
        if self.capas:
            datos = con_salidas(datos, self.capas)
        op = ort.SessionOptions()
        op.intra_op_num_threads = hilos
        op.log_severity_level = 3  # the added outputs have no declared shape: that warning is expected
        self._ses = ort.InferenceSession(datos, op, providers=["CPUExecutionProvider"])

    def correr(self, seq: np.ndarray) -> list[np.ndarray]:
        """-> [logits (n_classes,), one array per name in `capas`] (batch axis removed)."""
        x = preparar(seq)
        return [o[0] for o in self._ses.run(None, {"points": x, "mask": np.ones(x.shape[:2], np.float32)})]

    def logits(self, seq: np.ndarray) -> np.ndarray:
        return self.correr(seq)[0]
