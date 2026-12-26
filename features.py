"""Características para el modelo propio (train.py y reconocedor.py usan ESTE mismo código).

Entrada: secuencia de landmarks (T,543,3) con NaN donde falta una parte.
Se eligen 61 puntos: manos (42) + torso/cabeza de la pose (11) + 8 referencias de la cara.
Se centran en el punto medio de los hombros y se escalan por el ancho de hombros (mediana de la
secuencia: estable aunque la pose tiemble). Solo x,y (la z de cámaras distintas no es comparable).
Salida por cuadro: posiciones (61*2) + velocidades (61*2) + 3 indicadores de presencia
(mano izq., mano der., hombros). NaN -> 0 (los indicadores dicen cuándo no había dato).
"""
from __future__ import annotations

import numpy as np

import landmarks as lm

MANOS = list(range(lm.LHAND.start, lm.LHAND.stop)) + list(range(lm.RHAND.start, lm.RHAND.stop))
POSE_IDX = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]   # nariz, orejas, hombros, codos, muñecas, caderas
POSE = [lm.POSE.start + i for i in POSE_IDX]
CARA_ANCLAS = [1, 152, 33, 263, 61, 291, 13, 14]       # nariz, barbilla, ojos, comisuras, labios
CARA = [lm.FACE.start + i for i in CARA_ANCLAS]
PUNTOS = MANOS + POSE + CARA
N_PUNTOS = len(PUNTOS)                                  # 61
N_FEATURES = N_PUNTOS * 4 + 3                           # 247
LARGO = 30
VEL_ESC = 5.0                                           # las velocidades son pequeñas: se amplifican

_HOMBRO_I, _HOMBRO_D = lm.POSE.start + 11, lm.POSE.start + 12
_IDX_MANO_I = slice(0, 21)
_IDX_MANO_D = slice(21, 42)
_IDX_CUERPO = slice(42, 42 + len(POSE))


def normalizar(seq: np.ndarray) -> np.ndarray:
    """(T,543,3) -> (T,61,2) centrado y escalado; conserva NaN."""
    seq = np.asarray(seq, np.float32)
    hi, hd = seq[:, _HOMBRO_I, :2], seq[:, _HOMBRO_D, :2]
    ancho = np.linalg.norm(hi - hd, axis=1)
    ok = np.isfinite(ancho) & (ancho > 0.02)
    if ok.any():
        centro = np.median(((hi + hd) / 2)[ok], axis=0)
        esc = float(np.median(ancho[ok]))
    else:  # sin hombros visibles: valores típicos
        centro, esc = np.array([0.5, 0.5], np.float32), 0.25
    return ((seq[:, PUNTOS, :2] - centro) / esc).astype(np.float32)


def a_features(pts: np.ndarray) -> np.ndarray:
    """(T,61,2) normalizado (con NaN) -> (T,247) float32."""
    pts = np.asarray(pts, np.float32)
    t = pts.shape[0]
    ok = np.isfinite(pts[..., 0])                       # (T,P)
    p = np.nan_to_num(pts, nan=0.0)
    v = np.zeros_like(p)
    if t > 1:
        ambos = (ok[1:] & ok[:-1])[..., None]
        v[1:] = np.where(ambos, p[1:] - p[:-1], 0.0)
    flags = np.stack([ok[:, _IDX_MANO_I].any(1), ok[:, _IDX_MANO_D].any(1),
                      ok[:, _IDX_CUERPO].any(1)], axis=1).astype(np.float32)
    return np.concatenate([p.reshape(t, -1), VEL_ESC * v.reshape(t, -1), flags], axis=1).astype(np.float32)


def extraer(seq: np.ndarray, n: int = LARGO) -> np.ndarray:
    """(T,543,3) de largo variable -> (n,247): remuestrea a n cuadros, normaliza, calcula features."""
    return a_features(normalizar(lm.remuestrear(seq, n)))
