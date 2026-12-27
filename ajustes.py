"""Recordar ajustes entre sesiones (ajustes.json en la carpeta del usuario, ver datos.py).

Tolerante: si el archivo falta, está corrupto o tiene valores raros, se usan los valores por defecto.
Solo guarda preferencias (nada de video ni de lo que se dijo).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import datos

UMBRAL_MIN, UMBRAL_MAX = 0.30, 0.98

# valores permitidos para las opciones de lista
OPCIONES = {
    "calidad": ("rapida", "normal", "alta"),
    "idioma_subs": ("es", "en", "ambos"),
    "idioma_ui": ("es", "en"),
    "tam": ("pequeno", "mediano", "grande"),
    "pos": ("abajo", "arriba"),
    "tema": ("oceano", "rosa", "oscuro"),
}
POR_DEFECTO: dict = {
    "camara": "0",          # index; 0.2.1 reads only this one
    "camara_nombre": "", "camara_id": "",  # which device it is (name, hash of its path)
    "calidad": "normal", "mascara": False,
    "idioma_subs": "en", "idioma_ui": "en", "umbral": 0.55, "solo10": False,
    "tam": "grande", "pos": "abajo", "contraste": False,
    "ritmo": 1,            # 0 lento, 1 normal, 2 rápido
    "obs": False, "sub_en_video": True,
    "vocab": "asl",        # carpeta de config/ del vocabulario elegido
    "formar_frases": True, "donar_sin_cara": True,
    "tema": "oceano",      # look of the app (older versions ignore it)
    "detalles": False,     # speed and detection figures under the picture
    "cand": True,          # show each recognised word with its percentage
    "umbral_modelo": {},   # {vocabulary: model version the saved threshold belongs to}
}


def _limpiar(crudo: object) -> dict:
    """Valida cada clave contra los valores por defecto; lo raro se descarta."""
    out = dict(POR_DEFECTO)
    if not isinstance(crudo, dict):
        return out
    for k, defecto in POR_DEFECTO.items():
        v = crudo.get(k, defecto)
        if k in OPCIONES:
            out[k] = v if v in OPCIONES[k] else defecto
        elif k == "camara":
            out[k] = v if isinstance(v, str) and v in map(str, range(32)) else defecto
        elif k in ("camara_nombre", "camara_id"):
            out[k] = v if isinstance(v, str) and len(v) <= 100 else defecto
        elif k == "umbral":
            try:
                out[k] = min(UMBRAL_MAX, max(UMBRAL_MIN, round(float(v), 2)))
            except (TypeError, ValueError, OverflowError):
                out[k] = defecto
        elif k == "umbral_modelo":
            out[k] = {a: b for a, b in v.items() if isinstance(b, str)} if isinstance(v, dict) else {}
        elif k == "vocab":
            out[k] = v if isinstance(v, str) and v.replace("_", "").isalnum() else defecto
        elif k == "ritmo":
            out[k] = v if v in (0, 1, 2) and not isinstance(v, bool) else defecto
        else:  # booleanos
            out[k] = v if isinstance(v, bool) else defecto
    return out


def ajustar_umbral(aj: dict, cfg: dict) -> bool:
    """A new model has its own scale: take its threshold once. True if `aj` changed."""
    vocab = str(aj.get("vocab", "asl"))
    version = str((cfg.get("modelo") or {}).get("version") or "")
    guardadas = aj.get("umbral_modelo") or {}
    if guardadas.get(vocab, "") == version:
        return False
    try:
        aj["umbral"] = min(UMBRAL_MAX, max(UMBRAL_MIN, float(cfg.get("umbral", POR_DEFECTO["umbral"]))))
    except (TypeError, ValueError):
        aj["umbral"] = POR_DEFECTO["umbral"]
    aj["umbral_modelo"] = {**guardadas, vocab: version}
    return True


def _leer(ruta: Path) -> dict:
    try:
        with open(ruta, encoding="utf-8") as f:
            crudo = json.load(f)
        return crudo if isinstance(crudo, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def cargar(ruta: Path | None = None) -> dict:
    return _limpiar(_leer(Path(ruta or datos.AJUSTES)))


def guardar(valores: dict, ruta: Path | None = None) -> bool:
    """Escritura atómica; True si se guardó (un fallo nunca debe romper la app).
    Keys written by a newer version of the app are kept."""
    destino = Path(ruta or datos.AJUSTES)
    tmp = destino.with_suffix(".tmp")
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        todo = {**_leer(destino), **_limpiar(valores)}
        tmp.write_text(json.dumps(todo, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, destino)
        return True
    except (OSError, ValueError):
        return False
