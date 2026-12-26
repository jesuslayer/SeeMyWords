"""«Formar frases»: convierte una secuencia de palabras (glosas) en una frase completa.

`FormadorFrases` es la interfaz: `formar(palabras, idioma) -> str | None` (None = no hay frase).
`FormadorPorGlosas` es el sustituto simple y sin IA: compara las palabras con las frases del config
(`"frases": [{"glosas": [...], "es": "...", "en": "..."}]`). Más adelante un LLM local puede ocupar su lugar
con la misma interfaz (el resto de la app no cambia).
"""
from __future__ import annotations

from typing import Protocol, Sequence

PAUSA_FRASE = 2.5   # s con las manos fuera de la imagen que cierran una frase
MIN_PALABRAS = 2    # palabras mínimas para intentar formar una frase


class FormadorFrases(Protocol):
    def formar(self, palabras: Sequence[str], idioma: str) -> str | None: ...


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            d[i + 1][j + 1] = d[i][j] + 1 if x == y else max(d[i][j + 1], d[i + 1][j])
    return d[-1][-1]


class FormadorPorGlosas:
    """Coincidencia por subsecuencia ordenada: vale con 1 palabra de menos O 1 palabra de más
    (no ambas). Las frases de 1-2 glosas deben coincidir exactas en lo que falta (no se admite faltante)."""

    def __init__(self, frases: list[dict]) -> None:
        self.frases = [f for f in frases if f.get("glosas")]

    def _costo(self, glosas: Sequence[str], palabras: Sequence[str]):
        """-> (faltan, sobran, coincidencias) o None si no se acepta."""
        c = _lcs(glosas, palabras)
        faltan, sobran = len(glosas) - c, len(palabras) - c
        if faltan and sobran:
            return None
        if faltan > 1 or sobran > 1:
            return None
        if faltan and len(glosas) <= 2:
            return None
        if c < 2:
            return None
        return faltan, sobran, c

    def coincidencia(self, palabras: Sequence[str]) -> dict | None:
        mejor, clave = None, None
        for f in self.frases:
            r = self._costo(f["glosas"], palabras)
            if r is None:
                continue
            k = (r[0] + r[1], -r[2], -len(f["glosas"]))  # menos error, más palabras acertadas
            if clave is None or k < clave:
                mejor, clave = f, k
        return mejor

    def formar(self, palabras: Sequence[str], idioma: str = "es") -> str | None:
        f = self.coincidencia(list(palabras))
        if f is None:
            return None
        es, en = f.get("es") or f.get("en"), f.get("en") or f.get("es")
        if idioma == "en":
            return en
        if idioma == "ambos":
            return es if es == en else f"{es} / {en}"
        return es
