"""Where the user's own data lives: outside the app folder, so an update never removes it.

Folder: %USERPROFILE%\\SeeMyWords, or the SEEMYWORDS_DATA environment variable (used by tests).
Not AppData (the Microsoft Store Python redirects it per package) and not Documents (often synced
to a cloud). Only the standard library is imported here.

Read `datos.MIS_SENAS` / `datos.AJUSTES` when you need them: `migrar` may point them back to the
app folder if the user folder cannot be written.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

FORMATO = 1  # format of a word folder ("formato" in meta.json)
CONGELADO = bool(getattr(sys, "frozen", False))  # installed .exe: never write next to the code


def _carpeta() -> Path:
    env = os.environ.get("SEEMYWORDS_DATA", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path(os.environ.get("USERPROFILE") or Path.home()) / "SeeMyWords"


def _apuntar(carpeta: Path) -> None:
    global DATOS, MIS_SENAS, AJUSTES
    DATOS = Path(carpeta)
    MIS_SENAS = DATOS / "mis_senas"
    AJUSTES = DATOS / "ajustes.json"


DATOS: Path
MIS_SENAS: Path
AJUSTES: Path
_apuntar(_carpeta())


def salidas(app_dir: Path) -> Path:
    """Recordings, OBS text and test files. Installed app: in the user folder, as updates replace the app."""
    return (DATOS if CONGELADO else Path(app_dir)) / "salidas"


def formato_de(carpeta_palabra: Path) -> int:
    """Format of a word folder. Missing or unreadable means the current one."""
    try:
        v = json.loads((Path(carpeta_palabra) / "meta.json").read_text(encoding="utf-8")).get("formato", 1)
        return v if type(v) is int else FORMATO
    except (OSError, ValueError, AttributeError, RecursionError):
        return FORMATO


# ---------------------------------------------------------------- copy from the old place
def _se_puede_escribir(carpeta: Path) -> bool:
    try:
        carpeta.mkdir(parents=True, exist_ok=True)
        (carpeta / "mis_senas").mkdir(exist_ok=True)
        fd, ruta = tempfile.mkstemp(dir=carpeta, suffix=".probe")
        os.close(fd)
        os.unlink(ruta)
        return True
    except OSError:
        return False


def _leer_registro(ruta: Path) -> set[str]:
    try:
        v = json.loads(ruta.read_text(encoding="utf-8"))["copiados"]
        return {x for x in v if isinstance(x, str)}
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def _guardar_registro(ruta: Path, hechos: set[str]) -> None:
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(json.dumps({"copiados": sorted(hechos)}, indent=1), encoding="utf-8")
    os.replace(tmp, ruta)


def _copiar(origen: Path, destino: Path, temporal: Path) -> None:
    """Copy a file, or the files of one folder, to a temporary place and then rename."""
    caja = Path(tempfile.mkdtemp(dir=temporal))
    try:
        nuevo = caja / destino.name
        if origen.is_dir():
            nuevo.mkdir()
            for f in origen.iterdir():
                if f.is_file() and f.suffix != ".tmp":
                    shutil.copyfile(f, nuevo / f.name)
        else:
            shutil.copyfile(origen, nuevo)
        destino.parent.mkdir(parents=True, exist_ok=True)
        os.rename(nuevo, destino)  # fails instead of overwriting (Windows)
    finally:
        shutil.rmtree(caja, ignore_errors=True)


def _pendientes(origen: Path) -> list[tuple[str, Path]]:
    """[(name in the new folder, old path)] of everything that can be copied."""
    res: list[tuple[str, Path]] = []
    viejo = origen / "mis_senas"
    if viejo.is_dir():
        for d in sorted(viejo.iterdir()):
            if d.name != "tomas" and d.is_dir() and (d / "meta.json").is_file():
                res.append((f"mis_senas/{d.name}", d))
        res += [(f"mis_senas/tomas/{f.name}", f) for f in sorted((viejo / "tomas").glob("*.npz"))
                if f.is_file() and not f.name.endswith(".tmp.npz")]
    if (origen / "ajustes.json").is_file():
        res.append(("ajustes.json", origen / "ajustes.json"))
    return res


def migrar(origen: Path) -> dict:
    """Copy old <app folder>/mis_senas and ajustes.json into the user folder. Never deletes or
    overwrites. Safe to run at every start. -> {"copiados": n, "fallos": [names], "sin_carpeta": bool}"""
    origen = Path(origen)
    res: dict = {"copiados": 0, "fallos": [], "sin_carpeta": False}
    if not _se_puede_escribir(DATOS):
        res["sin_carpeta"] = True
        if not CONGELADO:
            _apuntar(origen)  # keep working from the old place
        return res
    try:
        if origen.resolve() == DATOS.resolve():
            return res
        pendientes = _pendientes(origen)
    except OSError:
        res["fallos"].append("mis_senas")
        return res
    if not pendientes:
        return res
    # what was already copied once: a word deleted later must not come back
    registro = DATOS / "migrado.json"
    hechos = _leer_registro(registro)
    temporal = DATOS / ".tmp"
    shutil.rmtree(temporal, ignore_errors=True)  # leftovers of an interrupted copy
    for nombre, ruta in pendientes:
        if nombre in hechos:
            continue
        destino = DATOS / nombre
        try:
            if not destino.exists():
                temporal.mkdir(exist_ok=True)
                _copiar(ruta, destino, temporal)
                res["copiados"] += 1
            hechos.add(nombre)
            _guardar_registro(registro, hechos)
        except OSError as exc:  # one broken word or a full disk: try again next start
            print(f"Could not copy {nombre}: {type(exc).__name__}")
            res["fallos"].append(nombre)
    shutil.rmtree(temporal, ignore_errors=True)
    return res
