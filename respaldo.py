"""Private backup of the taught signs: one .zip, and restoring from it. Nothing is sent anywhere.

`guardar` writes every word with its examples and takes (no user or PC name, no paths).
`restaurar` only ADDS: identical examples are not repeated and nothing is removed. The zip is treated
as hostile: it is fully checked in a temporary folder before anything reaches the signs folder.

Zip: manifest.json, words/0001/meta.json, words/0001/ejemplo_0001.npy, words/0001/take_01.npy
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import datos
import donar

TIPO = "seemywords-backup"
MAX_ZIP = 1_000_000_000       # bytes on disk
MAX_TOTAL = 2_000_000_000     # bytes unpacked
MAX_RATIO = 300               # zip bomb guard (only when unpacked is over 20 MB)
MAX_PALABRAS = 1000
MAX_EJEMPLOS = 1000           # per word
MAX_TOMAS = donar.MAX_TOMAS
MAX_CUADROS = 1000
MAX_ENTRADAS = 20_000
MAX_JSON = 400_000
MAX_NPY = MAX_CUADROS * donar.landmarks.N_PUNTOS * 3 * 4 + 1024
_RE_NOMBRE = re.compile(r"manifest\.json|words/[0-9]{4}/(meta\.json|ejemplo_[0-9]{4}\.npy|take_[0-9]{2}\.npy)")


class VersionNueva(ValueError):
    """The backup was made by a newer version of the app."""


def _normal(a: np.ndarray) -> np.ndarray:
    a = np.array(a, np.float32)
    a[~(np.abs(a) <= donar.MAX_VALOR)] = np.nan  # also inf, and one single kind of NaN
    return a


def _huella(a: np.ndarray) -> str:
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def _npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def _ejemplo(datos_: bytes) -> np.ndarray:
    return _normal(donar.leer_npy(datos_, 1, MAX_CUADROS))


def _palabras(carpeta: Path) -> list[tuple[Path, dict]]:
    """[(folder, meta)] of the readable word folders."""
    res = []
    if not carpeta.is_dir():
        return res
    for d in sorted(carpeta.iterdir()):
        if d.name == "tomas" or not d.is_dir() or d.resolve() != carpeta.resolve() / d.name:
            continue
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if isinstance(meta["palabra"], str):
                res.append((d, meta))
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue
    return res


def de_version_nueva(carpeta: Path | None = None) -> list[str]:
    """Words kept on disk that this version of the app cannot use."""
    return [donar.limpiar_texto(m["palabra"], 80) for d, m in _palabras(Path(carpeta or datos.MIS_SENAS))
            if datos.formato_de(d) > datos.FORMATO]


def _almacen(carpeta: Path):
    import ensenar
    return ensenar.Almacen(carpeta / "tomas")


# ---------------------------------------------------------------- save
def guardar(destino: Path, carpeta: Path | None = None) -> dict:
    """-> {"palabras": saved, "saltadas": words that could not be included}. OSError if not written."""
    carpeta, destino = Path(carpeta or datos.MIS_SENAS), Path(destino)
    almacen = _almacen(carpeta)
    res: dict = {"palabras": 0, "saltadas": []}
    fd, tmp = tempfile.mkstemp(dir=destino.parent, suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w") as z:
            def poner(nombre: str, contenido: bytes) -> None:
                info = zipfile.ZipInfo(nombre, (1980, 1, 1, 0, 0, 0))  # no clock times
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, contenido)

            poner("manifest.json", json.dumps({"tipo": TIPO, "formato": datos.FORMATO}).encode())
            for d, meta in _palabras(carpeta):
                palabra = donar.limpiar_texto(meta["palabra"], 80)
                if datos.formato_de(d) > datos.FORMATO or res["palabras"] >= MAX_PALABRAS:
                    res["saltadas"].append(palabra)
                    continue
                ejemplos = []
                for f in sorted(d.glob("ejemplo_*.npy"))[:MAX_EJEMPLOS]:
                    try:
                        if f.stat().st_size <= MAX_NPY:
                            ejemplos.append(_ejemplo(f.read_bytes()))
                    except (OSError, ValueError, KeyError) as exc:
                        print(f"Example left out of the copy ({type(exc).__name__})")
                if not ejemplos:
                    res["saltadas"].append(palabra)
                    continue
                tomas, variante = almacen.cargar(d.name) or ([], str(meta.get("variante", "")))
                tomas = [(a, t) for a, t in tomas[:MAX_TOMAS]
                         if a.ndim == 3 and a.shape[1:] == (donar.landmarks.N_PUNTOS, 3) and 0 < len(a) <= MAX_CUADROS]
                res["palabras"] += 1
                base = f"words/{res['palabras']:04d}/"
                poner(base + "meta.json", json.dumps(
                    {"palabra": palabra, "activa": bool(meta.get("activa", True)),
                     "variante": donar.limpiar_texto(variante), "formato": datos.FORMATO,
                     "tiempos": [[round(float(x), 3) for x in t[:MAX_CUADROS]] for _a, t in tomas]},
                    ensure_ascii=False).encode("utf-8", "replace"))
                for i, a in enumerate(ejemplos, 1):
                    poner(f"{base}ejemplo_{i:04d}.npy", _npy(a))
                for i, (a, _t) in enumerate(tomas, 1):
                    poner(f"{base}take_{i:02d}.npy", _npy(_normal(a)))
        if Path(tmp).stat().st_size > MAX_ZIP:
            raise OSError("the copy is too big")
        os.replace(tmp, destino)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return res


# ---------------------------------------------------------------- restore
def _revisar_zip(ruta: Path, temporal: Path) -> list[dict]:
    """Checks everything and writes the arrays to `temporal`. -> words. ValueError if anything is off."""
    problema = donar.revisar_directorio(ruta, MAX_ZIP, MAX_ENTRADAS, 3_000_000)
    if problema:
        raise ValueError(problema)
    with zipfile.ZipFile(ruta) as z:
        infos = z.infolist()
        nombres = [i.orig_filename for i in infos]
        if len(infos) > MAX_ENTRADAS or len(set(nombres)) != len(nombres):
            raise ValueError("too many or repeated files")
        total = 0
        for i in infos:
            if not _RE_NOMBRE.fullmatch(i.orig_filename):
                raise ValueError("unexpected file name in zip")
            if i.flag_bits & 1 or i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("encrypted or unknown compression")
            if i.file_size > (MAX_JSON if i.filename.endswith(".json") else MAX_NPY):
                raise ValueError("entry too big")
            total += i.file_size
        if total > MAX_TOTAL or (total > 20_000_000 and total > MAX_RATIO * ruta.stat().st_size):
            raise ValueError("unpacked size too big")

        def json_de(nombre: str) -> dict:
            v = json.loads(donar.leer_entrada(z, z.getinfo(nombre), MAX_JSON).decode("utf-8"))
            if not isinstance(v, dict):
                raise ValueError("bad json")
            return v

        manifiesto = json_de("manifest.json")
        if manifiesto.get("tipo") != TIPO or type(manifiesto.get("formato")) is not int:
            raise ValueError("not a SeeMyWords backup")
        if manifiesto["formato"] > datos.FORMATO:
            raise VersionNueva("newer backup")

        palabras = []
        carpetas = sorted({n.split("/")[1] for n in nombres if n.startswith("words/")})
        if len(carpetas) > MAX_PALABRAS:
            raise ValueError("too many words")
        for c in carpetas:
            meta = json_de(f"words/{c}/meta.json")
            palabra, tiempos = meta.get("palabra"), meta.get("tiempos", [])
            if not isinstance(palabra, str) or not donar.limpiar_texto(palabra, 80):
                raise ValueError("bad word")
            ejemplos, tomas = [], []
            for n in sorted(x for x in nombres if x.startswith(f"words/{c}/") and x.endswith(".npy")):
                a = _ejemplo(donar.leer_entrada(z, z.getinfo(n), MAX_NPY))
                ruta_tmp = temporal / f"{c}_{n.rsplit('/', 1)[1]}"
                ruta_tmp.write_bytes(_npy(a))
                (ejemplos if "/ejemplo_" in n else tomas).append(ruta_tmp)
            if not 0 < len(ejemplos) <= MAX_EJEMPLOS or len(tomas) > MAX_TOMAS:
                raise ValueError("wrong number of files")
            if not (isinstance(tiempos, list) and len(tiempos) == len(tomas) and all(
                    isinstance(t, list) and len(t) <= MAX_CUADROS
                    and all(type(x) in (int, float) and 0 <= x <= 100_000 for x in t) for t in tiempos)):
                raise ValueError("bad times")
            palabras.append({"palabra": palabra, "activa": meta.get("activa") is not False,
                             "variante": donar.limpiar_texto(meta.get("variante", "")),
                             "ejemplos": ejemplos, "tomas": tomas, "tiempos": tiempos})
        return palabras


def _fusionar(p: dict, carpeta: Path, temporal: Path, res: dict) -> None:
    """Add one word of the backup to the signs folder."""
    import personal  # only for the folder names it uses
    texto = personal.limpiar_palabra(p["palabra"])
    existente = next((d for d, m in _palabras(carpeta)
                      if personal.limpiar_palabra(m["palabra"]).casefold() == texto.casefold()), None)
    if existente is not None and datos.formato_de(existente) > datos.FORMATO:
        res["saltadas"].append(texto)
        return
    hay: set[str] = set()
    numero = 0
    if existente is not None:
        for f in existente.glob("ejemplo_*.npy"):
            if m := re.match(r"ejemplo_(\d+)\.npy$", f.name):
                numero = max(numero, int(m.group(1)))
            try:
                hay.add(_huella(_ejemplo(f.read_bytes())))
            except (OSError, ValueError, KeyError):
                pass
    nuevos = []
    for f in p["ejemplos"]:
        h = _huella(np.load(f, allow_pickle=False))
        if h not in hay:
            hay.add(h)
            nuevos.append(f)
    if existente is None:  # build the whole folder aside, then rename: all or nothing
        base = sid = personal.crear_id(texto)
        n = 2
        while (carpeta / sid).exists():
            sid, n = f"{base}-{n}", n + 1
        armado = Path(tempfile.mkdtemp(dir=temporal))
        for i, f in enumerate(nuevos, 1):
            os.replace(f, armado / f"ejemplo_{i:04d}.npy")
        meta = {"palabra": texto, "activa": p["activa"], "variante": p["variante"], "formato": datos.FORMATO}
        (armado / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        os.rename(armado, carpeta / sid)
        res["nuevas"] += 1
        res["ejemplos"] += len(nuevos)
    else:
        sid = existente.name
        for i, f in enumerate(nuevos, numero + 1):
            os.replace(f, existente / f"ejemplo_{i:04d}.npy")
        if nuevos:
            for cache in existente.glob("vectores*.npz"):  # only caches, rebuilt on load
                cache.unlink()
        res["ejemplos"] += len(nuevos)
    almacen = _almacen(carpeta)
    if p["tomas"] and not almacen.ruta(sid).is_file():
        almacen.guardar(sid, [(np.load(f, allow_pickle=False), t) for f, t in zip(p["tomas"], p["tiempos"])],
                        p["variante"])


def restaurar(origen: Path, carpeta: Path | None = None) -> dict:
    """-> {"nuevas": new words, "ejemplos": examples added, "saltadas": [words]}.
    ValueError (nothing added) if the file is not a good backup; OSError if the disk fails."""
    carpeta = Path(carpeta or datos.MIS_SENAS)
    carpeta.mkdir(parents=True, exist_ok=True)
    temporal = Path(tempfile.mkdtemp(prefix=".restore-", dir=carpeta.parent))  # same disk, outside the words
    try:
        try:
            palabras = _revisar_zip(Path(origen), temporal)
        except (ValueError, OSError):
            raise
        except Exception as exc:  # hostile input must never crash the app
            raise ValueError(f"unreadable zip ({type(exc).__name__})") from exc
        res: dict = {"nuevas": 0, "ejemplos": 0, "saltadas": []}
        for p in palabras:
            _fusionar(p, carpeta, temporal, res)
        return res
    finally:
        shutil.rmtree(temporal, ignore_errors=True)
