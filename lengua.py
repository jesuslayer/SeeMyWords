"""Lectura de la configuración del idioma activo (config/<idioma>/config.json)."""
from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CONFIG = RAIZ / "config"


def cargar_config(lengua: str | None = None) -> dict:
    """Devuelve el config del idioma (o el de config/active_language.txt si es None).
    Agrega "dir" (carpeta del idioma) y "clases" (señas + clase de reposo)."""
    if lengua is None:
        lengua = (CONFIG / "active_language.txt").read_text(encoding="utf-8").strip()
    carpeta = CONFIG / lengua
    with open(carpeta / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["dir"] = carpeta
    cfg["clases"] = list(cfg["signs"]) + [cfg["idle_class"]]
    return cfg


def _etiquetas(cfg: dict) -> dict:
    """Carga (y guarda en cfg) el diccionario de las 250 señas {seña: {en, es}}."""
    if "_etiquetas" not in cfg:
        ruta = cfg["dir"] / cfg.get("etiquetas_archivo", "etiquetas.json")
        try:
            with open(ruta, encoding="utf-8") as f:
                cfg["_etiquetas"] = json.load(f)
        except OSError:
            cfg["_etiquetas"] = {}
    return cfg["_etiquetas"]


def etiqueta(cfg: dict, clase: str, idioma: str | None = None) -> str:
    """Texto de una seña. Sin `idioma`: español de las 10 señas de demo ('Nada (sin seña)' para reposo).
    Con idioma 'es' | 'en' | 'ambos' ('Hola / Hello') usa las 250 señas de etiquetas.json."""
    if idioma is None:
        if clase == cfg["idle_class"]:
            return "Nada (sin seña)"
        return cfg["labels"].get(clase, clase)
    d = _etiquetas(cfg).get(clase, {})
    es = d.get("es") or cfg["labels"].get(clase) or clase
    en = d.get("en") or clase
    if idioma == "en":
        return en
    if idioma == "ambos":
        return es if es.lower() == en.lower() else f"{es} / {en}"
    return es


def vocabularios() -> list[tuple[str, object]]:
    """Vocabularios disponibles: [(carpeta, nombre)] leyendo config/*/config.json (asl primero).
    `nombre` es el campo opcional "nombre" (texto o {es, en}); si falta, el nombre de la carpeta."""
    res = []
    for d in sorted(CONFIG.iterdir()) if CONFIG.is_dir() else []:
        f = d / "config.json"
        if not f.is_file():
            continue
        try:
            with open(f, encoding="utf-8") as fh:
                nombre = json.load(fh).get("nombre") or d.name
        except (OSError, ValueError):
            continue
        res.append((d.name, nombre))
    return res


def nombre_vocab(nombre: object, idioma: str = "es") -> str:
    if isinstance(nombre, dict):
        return str(nombre.get(idioma) or nombre.get("es") or next(iter(nombre.values()), ""))
    return str(nombre)
