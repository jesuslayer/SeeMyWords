"""Árbitro aprendido: decide, por segmento, entre el modelo ganador (250 señas), la ampliación (46 palabras) o nada.

Reemplaza las reglas a mano de `reconocedor.combinar_ampliacion` cuando existe el archivo (config:
"ampliacion": {"arbitro": "arbitro.json"}). Es un modelo diminuto (regresión logística o MLP chico) guardado como JSON
y calculado con numpy: sin dependencias nuevas, ~microsegundos por segmento.

Entradas (por segmento): del ganador top-1/top-2/margen/entropía; de la ampliación la mejor palabra nueva, la segunda,
«_otra», «_nada», entropía y masa total de palabras nuevas; largo del segmento y fracción de cuadros con mano.
Salida: 0 = ganador, 1 = ampliación, 2 = nada.  Entrenamiento: train_arbitro.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import landmarks as lm

DECISIONES = ["ganador", "ampliacion", "nada"]
G, E, N = 0, 1, 2
NOMBRES = ["w_p1", "w_p2", "w_margen", "w_entropia", "e_nueva1", "e_nueva2", "e_otra", "e_nada", "e_entropia",
           "e_masa_nuevas", "largo", "ratio_manos", "e_nueva1_menos_w_p1",
           "log_w_p1", "log_e_nueva1", "log_e_otra", "log_e_nada"]
_EPS = 1e-4


def ratio_manos(seq: np.ndarray) -> float:
    """Fracción de cuadros con alguna mano detectada."""
    seq = np.asarray(seq)
    if len(seq) == 0:
        return 0.0
    h = np.isfinite(seq[:, lm.LHAND, 0]).any(1) | np.isfinite(seq[:, lm.RHAND, 0]).any(1)
    return float(h.mean())


def _entropia(p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, np.float64), 1e-12, 1)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))   # 0..1


def features_arbitro(p_win: np.ndarray, p_ext: np.ndarray, clases_ext: list[str], largo: int, ratio: float) -> np.ndarray:
    """p_win: softmax (250) del ganador; p_ext: softmax de la ampliación sobre clases_ext -> vector de len(NOMBRES)."""
    p_win = np.asarray(p_win, np.float64)
    p_ext = np.asarray(p_ext, np.float64)
    o = np.sort(p_win)[::-1]
    nuevas = np.array([c not in ("_otra", "_nada") for c in clases_ext])
    pn = np.sort(p_ext[nuevas])[::-1]
    e_otra = float(p_ext[clases_ext.index("_otra")])
    e_nada = float(p_ext[clases_ext.index("_nada")])
    lg = lambda v: float(np.log(v + _EPS))  # noqa: E731
    return np.array([o[0], o[1], o[0] - o[1], _entropia(p_win), pn[0], pn[1], e_otra, e_nada, _entropia(p_ext),
                     float(pn.sum()), min(largo, 90) / 90.0, ratio, pn[0] - o[0],
                     lg(o[0]), lg(pn[0]), lg(e_otra), lg(e_nada)], np.float32)


class Arbitro:
    """MLP/LR en numpy. JSON: {version, features, mean, std, capas:[{W,b,act}], sesgo:[3], clases_ext, meta}."""

    def __init__(self, d: dict) -> None:
        if d.get("features") != NOMBRES:
            raise ValueError("el árbitro se entrenó con otras características; vuelve a entrenarlo (train_arbitro.py)")
        self.d = d
        self.mean = np.asarray(d["mean"], np.float64)
        self.std = np.asarray(d["std"], np.float64)
        self.capas = [(np.asarray(c["W"], np.float64), np.asarray(c["b"], np.float64), c.get("act", "none"))
                      for c in d["capas"]]
        self.sesgo = np.asarray(d.get("sesgo", [0, 0, 0]), np.float64)
        self.clases_ext = d.get("clases_ext")

    @classmethod
    def cargar(cls, ruta: Path | str) -> "Arbitro":
        return cls(json.loads(Path(ruta).read_text(encoding="utf-8")))

    def probs(self, f: np.ndarray) -> np.ndarray:
        """f: (n,F) o (F,) -> (n,3) probabilidades [ganador, ampliación, nada]."""
        h = (np.atleast_2d(np.asarray(f, np.float64)) - self.mean) / self.std
        for W, b, act in self.capas:
            h = h @ W + b
            if act == "tanh":
                h = np.tanh(h)
        h = h + self.sesgo
        e = np.exp(h - h.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def decidir(self, f: np.ndarray) -> tuple[int, np.ndarray]:
        p = self.probs(f)[0]
        return int(np.argmax(p)), p


def guardar(ruta: Path | str, mean, std, capas: list[dict], sesgo, clases_ext: list[str], meta: dict) -> None:
    d = {"version": 1, "features": NOMBRES, "decisiones": DECISIONES, "mean": np.asarray(mean).tolist(),
         "std": np.asarray(std).tolist(), "capas": capas, "sesgo": list(map(float, sesgo)),
         "clases_ext": clases_ext, "meta": meta}
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def lista_ampliacion(p_ext: np.ndarray, clases: list[str], k: int = 5) -> list[tuple[str, float]]:
    """Top-k palabras NUEVAS de la ampliación (probabilidades tal cual, sin renormalizar)."""
    nuevas = [i for i, c in enumerate(clases) if c not in ("_otra", "_nada")]
    orden = sorted(nuevas, key=lambda i: -p_ext[i])[:k]
    return [(clases[i], float(p_ext[i])) for i in orden if p_ext[i] > 0]


def combinar_con_arbitro(arb: Arbitro, base: list[tuple[str, float]], p_win: np.ndarray, p_ext: np.ndarray,
                         clases: list[str], largo: int, ratio: float, k: int = 5) -> list[tuple[str, float]]:
    """Equivalente de `combinar_ampliacion` con el árbitro: ganador -> base; ampliación -> palabras nuevas; nada -> []."""
    dec, _ = arb.decidir(features_arbitro(p_win, p_ext, clases, largo, ratio))
    if dec == G:
        return base
    if dec == E:
        return lista_ampliacion(p_ext, clases, k) or base
    return []
