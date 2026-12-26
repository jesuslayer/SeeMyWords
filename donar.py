"""Compartir señas. Nada se envía: solo se crean archivos.

1) `crear_contribucion` / `validar`: el formato de la app («Enseñar una seña» -> Compartir).
2) `exportar` (antiguo, solo para desarrollo): zip de las grabaciones de data/.

Crea un .zip en salidas/ con SOLO los landmarks (.npy) que grabaste tú (yo_*.npy) del vocabulario actual,
más metadata.json y README_DONACION.txt. Nunca incluye video ni imágenes. Opcional: quita los puntos de
la cara salvo las 8 referencias que usa el modelo (features.CARA). Nada se envía: solo se crea el archivo.
"""
from __future__ import annotations

import io
import json
import re
import secrets
import zipfile
from datetime import date, datetime
from pathlib import Path

import numpy as np

import features
import landmarks

LICENCIA = "CC BY 4.0"

# --- contribution format ---
URL_SUBIDA = ""  # upload page; empty = not open yet
VERSION_APP = "0.1.0"
ESQUEMA = 1
NIVELES = ("deaf", "native_or_fluent", "learner")
MANOS_DOMINANTES = ("right", "left", "both")
MIN_TOMAS, MAX_TOMAS = 3, 20
MIN_CUADROS, MAX_CUADROS = 5, 300
MAX_PALABRA, MAX_TEXTO = 40, 200
MAX_ZIP = 30_000_000          # bytes on disk
MAX_TOTAL = 45_000_000        # bytes unpacked
MAX_JSON = 100_000
MAX_NPY = MAX_CUADROS * landmarks.N_PUNTOS * 3 * 4 + 1024
MAX_RATIO = 250               # zip bomb guard (big entries only)
MAX_VALOR = 20.0              # landmark coordinates are roughly 0..1
_ALFABETO = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_RE_CODIGO = re.compile(r"SMW(-[A-HJ-NP-Z2-9]{4}){3}")
_RE_TOMA = re.compile(r"takes/take_[0-9]{2}\.npy")
_CAMPOS = {"schema_version", "code", "word", "variant_note", "level", "hand", "sign_language", "region",
           "ui_language", "consent", "age_18_or_older", "licence", "app_version", "counts", "fps",
           "timestamps_s", "date"}

README = """DONACIÓN DE LANDMARKS DE SEÑAS / SIGN LANDMARK DONATION

ES: Este .zip contiene solo puntos (landmarks de MediaPipe, matrices .npy de 30 cuadros x 543 puntos x 3),
NO contiene video ni imágenes. Si se marcó la opción, de la cara solo quedan 8 puntos de referencia.
Antes de compartirlo, completa metadata.json: "nivel" (Deaf / fluent / learner), "mano_dominante"
(izquierda/derecha), y cambia "consentimiento" a true SOLO si aceptas que se publique con la licencia
indicada (CC BY 4.0). Si no, no lo compartas. Nada de esto se envía solo: tú decides si lo subes.

EN: This .zip contains landmarks only (MediaPipe points, .npy arrays of 30 frames x 543 points x 3),
NO video or images. If the option was ticked, only 8 reference face points are kept.
Before sharing, fill in metadata.json: "nivel" (Deaf / fluent / learner), "mano_dominante"
(left/right), and set "consentimiento" to true ONLY if you agree to publish under the stated license
(CC BY 4.0). Otherwise do not share it. Nothing is sent automatically: you decide whether to upload it.
"""


def quitar_cara(arr: np.ndarray) -> np.ndarray:
    """NaN en todos los puntos de la cara salvo las referencias de features.CARA."""
    out = np.array(arr, np.float32, copy=True)
    cara = np.arange(landmarks.FACE.start, landmarks.FACE.stop)
    resto = np.setdiff1d(cara, features.CARA)
    out[:, resto, :] = np.nan
    return out


def exportar(cfg: dict, carpeta_data: Path, salidas: Path, vocab: str,
             sin_cara: bool = True) -> Path:
    """Crea salidas/donacion_<vocab>_<fecha>.zip. Lanza ValueError si no hay grabaciones propias."""
    carpeta_data, salidas = Path(carpeta_data), Path(salidas)
    archivos: list[tuple[str, Path]] = []
    for clase in cfg["clases"]:
        d = carpeta_data / clase
        if d.is_dir():
            archivos += [(clase, f) for f in sorted(d.glob("yo_*.npy"))]
    if not archivos:
        raise ValueError("Todavía no hay grabaciones tuyas de este vocabulario.")
    salidas.mkdir(parents=True, exist_ok=True)
    ahora = datetime.now()
    zip_ruta = salidas / f"donacion_{vocab}_{ahora:%Y%m%d_%H%M%S}.zip"
    conteo = {c: 0 for c in cfg["clases"]}
    with zipfile.ZipFile(zip_ruta, "w", zipfile.ZIP_DEFLATED) as z:
        for clase, f in archivos:
            a = np.load(f)
            if sin_cara:
                a = quitar_cara(a)
            buf = io.BytesIO()
            np.save(buf, a.astype(np.float32))
            z.writestr(f"{clase}/{f.name}", buf.getvalue())
            conteo[clase] += 1
        meta = {"vocabulario": vocab, "senas": cfg["signs"], "clase_reposo": cfg["idle_class"],
                "muestras_por_clase": conteo, "total": sum(conteo.values()),
                "formato": "npy float32 (30, 543, 3); NaN = no detectado; orden Kaggle: cara 468, mano izq. 21, pose 33, mano der. 21",
                "cara_solo_referencias": bool(sin_cara),
                "puntos_cara_conservados": features.CARA_ANCLAS if sin_cara else "todos",
                "fecha": ahora.isoformat(timespec="seconds"),
                "nivel": None, "nivel_opciones": ["Deaf", "fluent", "learner"],
                "mano_dominante": None,
                "licencia": LICENCIA, "consentimiento": False}
        z.writestr("metadata.json", json.dumps(meta, indent=2, ensure_ascii=False))
        z.writestr("README_DONACION.txt", README)
    return zip_ruta


# ---------------------------------------------------------------- contribution
def limpiar_texto(texto: object, maximo: int = MAX_TEXTO) -> str:
    """One line, no control or invisible characters, bounded length."""
    t = " ".join(str(texto or "").split())
    t = "".join(c for c in t if c.isprintable() or c == "\u200d")  # keep emoji joiner
    return t[:maximo].strip()


def nuevo_codigo() -> str:
    """Random removal code; not tied to the PC or the person."""
    return "SMW-" + "-".join("".join(secrets.choice(_ALFABETO) for _ in range(4)) for _ in range(3))


def crear_contribucion(tomas: list, palabra: str, salidas: Path, *, nivel: str, mano: str,
                       consentimiento: bool, mayor_18: bool, variante: str = "", lengua_senas: str = "",
                       region: str = "", idioma_ui: str = "en") -> tuple[Path, str]:
    """tomas = [(seq (T,543,3), times in seconds or None)]. Returns (zip path, code)."""
    if consentimiento is not True or mayor_18 is not True:
        raise ValueError("consent is required")
    palabra = limpiar_texto(palabra, MAX_PALABRA)
    if not palabra or nivel not in NIVELES or mano not in MANOS_DOMINANTES:
        raise ValueError("missing data")
    if not MIN_TOMAS <= len(tomas) <= MAX_TOMAS:
        raise ValueError("wrong number of takes")
    matrices, fps, tiempos = [], [], []
    for seq, t in tomas:
        a = quitar_cara(seq)[:MAX_CUADROS]
        a[~np.isfinite(a) | (np.abs(a) > MAX_VALOR)] = np.nan
        matrices.append(a)
        if t is not None and len(t) >= len(a) > 1 and t[len(a) - 1] > t[0]:
            rel = [round(float(x) - float(t[0]), 3) for x in t[:len(a)]]
            tiempos.append(rel)
            fps.append(round((len(a) - 1) / rel[-1], 2) if rel[-1] > 0 else None)
        else:
            tiempos.append(None)
            fps.append(None)
    codigo = nuevo_codigo()
    hoy = date.today()
    meta = {"schema_version": ESQUEMA, "code": codigo, "word": palabra,
            "variant_note": limpiar_texto(variante), "level": nivel, "hand": mano,
            "sign_language": limpiar_texto(lengua_senas, 60), "region": limpiar_texto(region, 60),
            "ui_language": idioma_ui if idioma_ui in ("en", "es") else "en",
            "consent": True, "age_18_or_older": True, "licence": LICENCIA, "app_version": VERSION_APP,
            "counts": {"takes": len(matrices), "frames": [len(a) for a in matrices]},
            "fps": fps, "timestamps_s": tiempos, "date": hoy.isoformat()}
    salidas = Path(salidas)
    salidas.mkdir(parents=True, exist_ok=True)
    ruta = salidas / f"seemywords_{codigo}.zip"

    def poner(z: zipfile.ZipFile, nombre: str, datos: bytes) -> None:
        info = zipfile.ZipInfo(nombre, (hoy.year, hoy.month, hoy.day, 0, 0, 0))  # date only
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, datos)

    with zipfile.ZipFile(ruta, "w") as z:
        poner(z, "contribution.json", json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
        for i, a in enumerate(matrices, 1):
            buf = io.BytesIO()
            np.save(buf, a.astype(np.float32), allow_pickle=False)
            poner(z, f"takes/take_{i:02d}.npy", buf.getvalue())
    return ruta, codigo


def _revisar_meta(meta: object, n_tomas: int, cuadros: list[int]) -> list[str]:
    if not isinstance(meta, dict):
        return ["contribution.json is not an object"]
    e: list[str] = []
    if set(meta) != _CAMPOS:
        e.append("contribution.json has missing or unknown fields")
    if type(meta.get("schema_version")) is not int or meta.get("schema_version") != ESQUEMA:
        e.append("unknown schema_version")
    if not (isinstance(meta.get("code"), str) and _RE_CODIGO.fullmatch(meta["code"])):
        e.append("bad code")
    for k, maximo, vacio in (("word", MAX_PALABRA, False), ("variant_note", MAX_TEXTO, True),
                             ("sign_language", 60, True), ("region", 60, True)):
        v = meta.get(k)
        if not isinstance(v, str) or v != limpiar_texto(v, maximo) or (not v and not vacio):
            e.append(f"bad {k}")
    for k, opciones in (("level", NIVELES), ("hand", MANOS_DOMINANTES), ("ui_language", ("en", "es")),
                        ("licence", (LICENCIA,))):
        if not (isinstance(meta.get(k), str) and meta[k] in opciones):
            e.append(f"bad {k}")
    if meta.get("consent") is not True:
        e.append("consent is not true")
    if meta.get("age_18_or_older") is not True:
        e.append("age_18_or_older is not true")
    if not (isinstance(meta.get("app_version"), str) and re.fullmatch(r"[0-9.]{1,12}", meta["app_version"])):
        e.append("bad app_version")
    if not (isinstance(meta.get("date"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta["date"])):
        e.append("bad date")
    if meta.get("counts") != {"takes": n_tomas, "frames": cuadros}:
        e.append("counts do not match the files")

    def numero(x: object) -> bool:
        return type(x) in (int, float) and 0 <= x <= 100_000

    fps, ts = meta.get("fps"), meta.get("timestamps_s")
    if not (isinstance(fps, list) and len(fps) == n_tomas and all(x is None or numero(x) for x in fps)):
        e.append("bad fps")
    if not (isinstance(ts, list) and len(ts) == n_tomas and all(
            x is None or (isinstance(x, list) and len(x) <= MAX_CUADROS and all(map(numero, x))) for x in ts)):
        e.append("bad timestamps_s")
    return e


def leer_npy(datos: bytes, minimo: int, maximo: int) -> np.ndarray:
    """Landmark array from untrusted bytes. The header is checked BEFORE building any array."""
    f = io.BytesIO(datos)
    version = np.lib.format.read_magic(f)
    leer = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
    forma, fortran, dtype = leer(f)
    if dtype != np.dtype("<f4") or fortran:
        raise ValueError("must be float32, C order")
    if len(forma) != 3 or forma[1:] != (landmarks.N_PUNTOS, 3) or not minimo <= forma[0] <= maximo:
        raise ValueError("wrong shape")
    if len(datos) - f.tell() != forma[0] * forma[1] * forma[2] * 4:
        raise ValueError("wrong data size")
    return np.load(io.BytesIO(datos), allow_pickle=False)


def revisar_directorio(ruta: Path, max_bytes: int, max_entradas: int, max_dir: int) -> str | None:
    """Count the entries before zipfile reads the whole directory. -> problem or None."""
    tam = ruta.stat().st_size
    if tam > max_bytes:
        return "zip file too big"
    with open(ruta, "rb") as f:
        f.seek(max(0, tam - 65_600))
        cola = f.read()
    fin = cola.rfind(b"PK\x05\x06")
    if fin < 0 or len(cola) < fin + 22:
        return "not a zip file"
    if int.from_bytes(cola[fin + 10:fin + 12], "little") > max_entradas:
        return "too many files"
    if int.from_bytes(cola[fin + 12:fin + 16], "little") > max_dir:  # central directory size
        return "zip directory too big"
    return None


def leer_entrada(z: zipfile.ZipFile, info: zipfile.ZipInfo, maximo: int) -> bytes:
    with z.open(info) as f:  # never trust the declared size
        datos = f.read(maximo + 1)
    if len(datos) > maximo:
        raise ValueError("entry bigger than declared")
    return datos


def _revisar_toma(datos: bytes, nombre: str, errores: list[str]) -> int | None:
    """Returns the frame count of one take of a contribution."""
    try:
        a = leer_npy(datos, MIN_CUADROS, MAX_CUADROS)
    except ValueError as exc:
        errores.append(f"{nombre}: {exc}")
        return None
    finitos = np.isfinite(a)
    if np.isinf(a).any() or (np.abs(a[finitos]) > MAX_VALOR).any():
        errores.append(f"{nombre}: values out of range")
    if not finitos.any():
        errores.append(f"{nombre}: empty take")
    sobran = np.setdiff1d(np.arange(landmarks.FACE.start, landmarks.FACE.stop), features.CARA)
    if finitos[:, sobran].any():
        errores.append(f"{nombre}: has more face points than allowed")
    return len(a)


def validar(zip_path: Path) -> list[str]:
    """Maintainer side: the zip is hostile. Returns a list of problems ([] = ok). Never extracts to disk."""
    try:
        ruta = Path(zip_path)
        if not ruta.is_file():
            return ["file not found"]
        problema = revisar_directorio(ruta, MAX_ZIP, MAX_TOMAS + 1, 20_000)
        if problema:
            return [problema]
        with zipfile.ZipFile(ruta) as z:
            infos = z.infolist()
            if len(infos) > MAX_TOMAS + 1:
                return ["too many files"]
            nombres = [i.orig_filename for i in infos]
            errores: list[str] = []
            if len(set(nombres)) != len(nombres):
                return ["repeated file names"]
            total = 0
            for i in infos:
                es_json = i.orig_filename == "contribution.json"
                if not es_json and not _RE_TOMA.fullmatch(i.orig_filename):
                    errores.append("unexpected file name in zip")
                    continue
                if i.flag_bits & 1 or i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    errores.append(f"{i.filename}: encrypted or unknown compression")
                if i.file_size > (MAX_JSON if es_json else MAX_NPY):
                    errores.append(f"{i.filename}: too big")
                if i.file_size > 100_000 and i.file_size > MAX_RATIO * max(i.compress_size, 1):
                    errores.append(f"{i.filename}: suspicious compression ratio")
                total += i.file_size
            if total > MAX_TOTAL:
                errores.append("unpacked size too big")
            if "contribution.json" not in nombres:
                errores.append("contribution.json is missing")
            if errores:
                return errores

            tomas = sorted((i for i in infos if i.filename != "contribution.json"), key=lambda i: i.filename)
            if not MIN_TOMAS <= len(tomas) <= MAX_TOMAS:
                errores.append("wrong number of takes")
            cuadros = []
            for i in tomas:
                n = _revisar_toma(leer_entrada(z, i, MAX_NPY), i.filename, errores)
                if n is not None:
                    cuadros.append(n)
            meta = json.loads(leer_entrada(z, z.getinfo("contribution.json"), MAX_JSON).decode("utf-8"))
            errores += _revisar_meta(meta, len(tomas), cuadros)
            return errores
    except Exception as exc:  # hostile input must never crash the maintainer's tool
        return [f"unreadable zip ({type(exc).__name__})"]
