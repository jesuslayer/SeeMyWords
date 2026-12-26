"""Landmarks en el formato de Kaggle (asl-signs): 543 puntos por cuadro.

Orden: cara 468, mano izquierda 21, pose 33, mano derecha 21 (x, y, z normalizados).

Formato de almacenamiento de cada muestra:
    data/<sena>/<origen>_<id>.npy   (origen = "kaggle" o "yo")
    float32, forma (30, 543, 3); NaN = parte no detectada.
"""
from __future__ import annotations

import numpy as np

FACE = slice(0, 468)
LHAND = slice(468, 489)
POSE = slice(489, 522)
RHAND = slice(522, 543)
N_PUNTOS = 543
_TIPOS = ["face", "left_hand", "pose", "right_hand"]
_TAM = {"face": 468, "left_hand": 21, "pose": 33, "right_hand": 21}
_INICIO = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}


def _llenar(out: np.ndarray, sl: slice, lms, n: int) -> None:
    if lms is None:
        return
    pts = lms.landmark
    for i in range(min(n, len(pts))):
        out[sl.start + i] = (pts[i].x, pts[i].y, pts[i].z)


def results_to_array(results) -> np.ndarray:
    """Resultados de Holistic -> (543,3) float32, NaN donde falta una parte."""
    out = np.full((N_PUNTOS, 3), np.nan, np.float32)
    _llenar(out, FACE, results.face_landmarks, 468)  # con refine hay 478: se usan 468
    _llenar(out, LHAND, results.left_hand_landmarks, 21)
    _llenar(out, POSE, results.pose_landmarks, 33)
    _llenar(out, RHAND, results.right_hand_landmarks, 21)
    return out


def resultados_falsos(con_manos: bool = True, n_cara: int = 478):
    """Objeto parecido a los resultados de Holistic (solo para pruebas, sin cámara)."""
    from types import SimpleNamespace as NS

    def lista(n, base):
        return NS(landmark=[NS(x=base + i * 1e-3, y=base, z=-base) for i in range(n)])
    return NS(face_landmarks=lista(n_cara, 0.5), pose_landmarks=lista(33, 0.4),
              left_hand_landmarks=lista(21, 0.2) if con_manos else None,
              right_hand_landmarks=lista(21, 0.7) if con_manos else None)


def hay_mano(frame: np.ndarray) -> bool:
    """True si el cuadro (543,3) tiene alguna mano detectada."""
    return bool(np.isfinite(frame[LHAND, 0]).any() or np.isfinite(frame[RHAND, 0]).any())


def remuestrear(seq: np.ndarray, n: int = 30) -> np.ndarray:
    """(T,543,3) -> (n,543,3) con interpolación lineal en el tiempo.
    Si un vecino es NaN se usa el valor del cuadro más cercano; T==1 se repite."""
    seq = np.asarray(seq, np.float32)
    t = seq.shape[0]
    if t == 0:
        raise ValueError("secuencia vacía")
    if t == 1:
        return np.repeat(seq, n, axis=0)
    pos = np.linspace(0, t - 1, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, t - 1)
    w = (pos - i0).astype(np.float32)[:, None, None]
    a, b = seq[i0], seq[i1]
    out = a * (1 - w) + b * w
    cerca = np.where(w < 0.5, a, b)  # el vecino más cercano
    nan_vecino = np.isnan(a) | np.isnan(b)
    out = np.where(nan_vecino, cerca, out)
    return out.astype(np.float32)


def parquet_a_array(path) -> np.ndarray:
    """Lee un parquet de Kaggle -> (T,543,3) float32 (robusto al orden de las filas)."""
    import pandas as pd
    df = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(df["frame"].unique())
    out = np.full((len(frames), N_PUNTOS, 3), np.nan, np.float32)
    fi = np.searchsorted(frames, df["frame"].to_numpy())
    base = df["type"].map(_INICIO)
    if base.isna().any():
        df, fi, base = df[base.notna()], fi[base.notna().to_numpy()], base.dropna()
    li = base.to_numpy().astype(int) + df["landmark_index"].to_numpy().astype(int)
    tam = df["type"].map(_TAM).to_numpy()
    ok = df["landmark_index"].to_numpy() < tam
    out[fi[ok], li[ok]] = df[["x", "y", "z"]].to_numpy(np.float32)[ok]
    return out
