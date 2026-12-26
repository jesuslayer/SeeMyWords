"""Test: the user's signs and settings survive app updates. No camera, no network, temp folders only.

  python tools/prueba_actualizacion.py                               tests
  python tools/prueba_actualizacion.py --capturas DIR --script PS1   pictures of «My signs» (EN and ES)

Needs the sign model in modelos_externos/ (the signs are real ones of personal.CapaPersonal).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

BASE = Path(tempfile.mkdtemp(prefix="smw_update_"))
os.environ["SEEMYWORDS_DATA"] = str(BASE / "data")  # before anything imports datos

import ai_edge_litert  # noqa: E402,F401  (first, as in app.py)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import tkinter as tk  # noqa: E402
from tkinter import ttk  # noqa: E402
import zipfile  # noqa: E402

import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RAIZ), str(RAIZ / "tools")]

import ajustes  # noqa: E402
import datos  # noqa: E402
import prueba_ensenar as pe  # noqa: E402  (synthetic signer; it also blocks the camera)

os.environ["SEEMYWORDS_DATA"] = str(BASE / "data")
datos._apuntar(BASE / "data")

import ensenar  # noqa: E402
import respaldo  # noqa: E402

# one «start of the app» in another process, with the code of that app folder
ARRANQUE = r"""
import json, sys, tkinter as tk
sys.path.insert(0, sys.argv[1])
import app, capture, datos, ensenar
def no(*a, **k): raise AssertionError("camera")
capture.open_camera = no
aviso = datos.migrar(app.RAIZ)
root = tk.Tk(); root.withdraw()
a = app.App(root)
capa, alm = ensenar.nueva_capa(), ensenar.Almacen()
if sys.argv[2]:
    for p in capa.palabras():
        if p["palabra"] == sys.argv[2]:
            capa.borrar(p["id"]); alm.borrar(p["id"])
res = {"aviso": aviso, "donde": str(datos.MIS_SENAS),
       "palabras": {p["palabra"]: [p["activa"], p["ejemplos"], len((alm.cargar(p["id"]) or [[]])[0])]
                    for p in capa.palabras()},
       "ajustes": {k: a.aj[k] for k in ("umbral", "tam", "idioma_ui", "contraste")}}
a.on_close()
print("RES " + json.dumps(res))
"""


def arrancar(app_dir: Path, data: Path, borrar: str = "") -> dict:
    env = {**os.environ, "SEEMYWORDS_DATA": str(data), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-c", ARRANQUE, str(app_dir), borrar], env=env, capture_output=True,
                       encoding="utf-8", errors="replace", timeout=90, cwd=BASE)
    for linea in p.stdout.splitlines():
        if linea.startswith("RES "):
            return json.loads(linea[4:])
    raise AssertionError(p.stdout[-1500:] + p.stderr[-3000:])


def copiar_app(destino: Path) -> None:
    """The code of the app (what an update ships), never the user's data."""
    destino.mkdir(parents=True, exist_ok=True)
    for f in RAIZ.glob("*.py"):
        shutil.copy2(f, destino / f.name)
    ignorar = shutil.ignore_patterns("__pycache__")
    shutil.copytree(RAIZ / "config", destino / "config", ignore=ignorar, dirs_exist_ok=True)


def huellas(carpeta: Path) -> dict:
    return {f.relative_to(carpeta).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(carpeta.rglob("*")) if f.is_file()}


def datos_del_usuario(app_dir: Path) -> dict:
    return {**huellas(app_dir / "mis_senas"), "ajustes": (app_dir / "ajustes.json").read_text(encoding="utf-8")}


def ensenar_palabras(carpeta: Path) -> None:
    """Like the old app did: everything inside <app>/mis_senas."""
    import personal
    capa, alm = personal.CapaPersonal(carpeta), ensenar.Almacen(carpeta / "tomas")
    for i, palabra in enumerate(("agua", "🤟 mi familia")):
        seqs = [np.stack(pe.sena(1.0 + 0.1 * j, i + j / 7)) for j in range(3)]
        sid = capa.agregar(palabra, seqs, meta={"variante": "one hand"})
        alm.guardar(sid, [(s, [k / 20 for k in range(len(s))]) for s in seqs], "one hand")
    capa.activar(sid, False)


ESPERADO = {"agua": [True, 3, 3], "🤟 mi familia": [False, 3, 3]}
AJUSTES_VIEJOS = {"umbral": 0.95, "tam": "pequeno", "idioma_ui": "es", "contraste": True, "futuro": {"x": 1}}


def prueba_actualizacion() -> Path:
    viejo, nuevo, data = BASE / "old app", BASE / "elsewhere" / "new app", BASE / "data"
    copiar_app(viejo)
    ensenar_palabras(viejo / "mis_senas")
    (viejo / "ajustes.json").write_text(json.dumps(AJUSTES_VIEJOS), encoding="utf-8")
    antes = datos_del_usuario(viejo)

    r = arrancar(viejo, data)  # the update unzipped over the old folder
    cfg = json.loads((viejo / "config" / "asl" / "config.json").read_text(encoding="utf-8"))
    espera = {**AJUSTES_VIEJOS, "umbral": cfg["umbral"]}  # a new model brings its own threshold, once
    assert r["palabras"] == ESPERADO and r["ajustes"] == {k: espera[k] for k in r["ajustes"]}, r
    assert Path(r["donde"]) == data / "mis_senas" and r["aviso"]["copiados"] >= 5 and not r["aviso"]["fallos"], r
    assert datos_del_usuario(viejo) == antes, "the originals were changed"
    assert json.loads((data / "ajustes.json").read_text(encoding="utf-8"))["futuro"] == {"x": 1}
    print("  first start: words, on/off, takes and settings copied; originals untouched")

    copiar_app(nuevo)
    r = arrancar(nuevo, data)
    assert r["palabras"] == ESPERADO and r["ajustes"]["tam"] == "pequeno" and r["aviso"]["copiados"] == 0, r
    print("  new app folder in another place: everything is there")

    r = arrancar(viejo, data, borrar="agua")
    assert list(r["palabras"]) == ["🤟 mi familia"], r
    r = arrancar(viejo, data)
    assert list(r["palabras"]) == ["🤟 mi familia"] and r["aviso"]["copiados"] == 0, r
    assert datos_del_usuario(viejo) == antes
    print("  a deleted word stays deleted, although the old copy still has it")

    shutil.rmtree(viejo)
    r = arrancar(nuevo, data)
    assert r["palabras"] == {"🤟 mi familia": [False, 3, 3]} and r["ajustes"]["tam"] == "pequeno", r
    print("  old app folder deleted: signs and settings are still there")

    # a new folder where the user copied the old signs by hand before the first start
    manual = BASE / "manual app"
    copiar_app(manual)
    ensenar_palabras(manual / "mis_senas")
    r = arrancar(manual, BASE / "data manual")
    assert r["palabras"] == ESPERADO, r
    print("  old mis_senas copied into a new folder before the first start: picked up")
    return manual


def prueba_cortes(origen: Path) -> None:
    antes = huellas(origen / "mis_senas")
    n = len(antes)
    assert n >= 10
    hijo = ("import os, shutil, sys; sys.path.insert(0, sys.argv[1]); import datos\n"
            "real, c = shutil.copyfile, [0]\n"
            "def corta(*a, **k):\n"
            "    c[0] += 1\n"
            "    if c[0] > int(sys.argv[3]): os._exit(7)\n"
            "    return real(*a, **k)\n"
            "shutil.copyfile = corta\n"
            "datos.migrar(sys.argv[2])\n")
    for corte in (1, 4, 8):
        data = BASE / f"cut{corte}"
        p = subprocess.run([sys.executable, "-c", hijo, str(RAIZ), str(origen), str(corte)],
                           env={**os.environ, "SEEMYWORDS_DATA": str(data)}, timeout=60)
        assert p.returncode == 7, p.returncode
        for d in (data / "mis_senas").iterdir():  # never a half word
            if d.name != "tomas":
                assert huellas(d) == huellas(origen / "mis_senas" / d.name), d.name
        datos._apuntar(data)
        assert not datos.migrar(origen)["fallos"]
        assert huellas(data / "mis_senas") == antes and not (data / ".tmp").exists()
    print("  process killed during the copy (3 points): no half words, next start completes it")

    data = BASE / "full"
    datos._apuntar(data)
    real = shutil.copyfile
    malo = next(d.name for d in sorted((origen / "mis_senas").iterdir()) if d.name != "tomas")

    def lleno(a, b, **k):
        if Path(a).parent.name == malo:
            raise OSError(28, "No space left on device")
        return real(a, b, **k)

    shutil.copyfile = lleno
    try:
        r = datos.migrar(origen)
    finally:
        shutil.copyfile = real
    assert r["fallos"] == [f"mis_senas/{malo}"] and r["copiados"] >= 3 and not (data / "mis_senas" / malo).exists(), r
    assert datos.migrar(origen) == {"copiados": 1, "fallos": [], "sin_carpeta": False}
    assert huellas(data / "mis_senas") == antes == huellas(origen / "mis_senas")
    print("  one word fails (full disk): the others are copied, it is retried later")

    (BASE / "a file").write_text("x")
    datos._apuntar(BASE / "a file")
    r = datos.migrar(origen)
    assert r["sin_carpeta"] and datos.MIS_SENAS == origen / "mis_senas" and datos.AJUSTES == origen / "ajustes.json"
    assert huellas(origen / "mis_senas") == antes
    print("  user folder cannot be written: keeps using the old place")


def _palabras_en(carpeta: Path) -> dict:
    datos._apuntar(carpeta.parent)
    return {p["palabra"]: (p["activa"], p["ejemplos"]) for p in ensenar.nueva_capa().palabras()}


def prueba_respaldo(origen: Path) -> Path:
    mias = origen / "mis_senas"
    zip_ = BASE / "copy.zip"
    r = respaldo.guardar(zip_, mias)
    assert r == {"palabras": 2, "saltadas": []}, r
    with zipfile.ZipFile(zip_) as z:
        texto = " ".join(z.namelist()) + " ".join(
            z.read(n).decode("utf-8") for n in z.namelist() if n.endswith(".json"))
        assert all(i.date_time[0] == 1980 for i in z.infolist())
    for dato in (os.environ.get("USERNAME", "?"), os.environ.get("COMPUTERNAME", "?"), "Users", str(BASE)):
        assert dato.lower() not in texto.lower(), "personal data in the copy"

    pc = BASE / "new pc" / "mis_senas"
    r = respaldo.restaurar(zip_, pc)
    assert r == {"nuevas": 2, "ejemplos": 6, "saltadas": []}, r
    assert _palabras_en(pc) == _palabras_en(mias) == {"agua": (True, 3), "🤟 mi familia": (False, 3)}
    for f in (mias / "tomas").glob("*.npz"):
        a, b = ensenar.Almacen(mias / "tomas"), ensenar.Almacen(pc / "tomas")
        with np.load(f) as z1, np.load(pc / "tomas" / f.name) as z2:
            assert all(np.array_equal(z1[k], z2[k], equal_nan=True) for k in z1.files if k != "meta")
        del a, b
    assert respaldo.restaurar(zip_, pc) == {"nuevas": 0, "ejemplos": 0, "saltadas": []}
    assert respaldo.restaurar(zip_, mias) == {"nuevas": 0, "ejemplos": 0, "saltadas": []}

    import personal
    datos._apuntar(pc.parent)
    capa = ensenar.nueva_capa()
    capa.agregar("solo aqui", [np.stack(pe.sena(1.2, 3.0))])
    agua = capa.agregar("AGUA", [np.stack(pe.sena(1.3, 2.0))])  # same word, one more example
    r = respaldo.restaurar(zip_, pc)
    assert r == {"nuevas": 0, "ejemplos": 0, "saltadas": []}
    (pc / agua / "ejemplo_0001.npy").unlink()
    r = respaldo.restaurar(zip_, pc)
    assert r["ejemplos"] == 1 and len(list((pc / agua).glob("ejemplo_*.npy"))) == 4, r
    assert "solo aqui" in _palabras_en(pc) and isinstance(capa, personal.CapaPersonal)
    assert not list(pc.parent.glob(".restore-*"))
    print("  copy and restore on a new PC: same words, on/off, takes; no repeats; nothing removed")
    return zip_


def prueba_zip_hostil(bueno: Path) -> None:
    with zipfile.ZipFile(bueno) as z:
        buenos = [(n, z.read(n)) for n in z.namelist()]
    d = dict(buenos)
    ej = "words/0001/ejemplo_0001.npy"
    ultimo = "words/0002/ejemplo_0003.npy"  # a bad last word must not leave the first one behind
    a = np.load(io.BytesIO(d[ej]), allow_pickle=False)
    cabecera = io.BytesIO()
    np.lib.format.write_array_header_1_0(cabecera, {"descr": "<f4", "fortran_order": False, "shape": (10**9, 543, 3)})
    meta = json.loads(d["words/0001/meta.json"])

    def con(nombre: str, contenido: bytes) -> list:
        return list({**d, nombre: contenido}.items())

    malos = {
        "path traversal": buenos + [("../../evil.npy", b"x")],
        "absolute path": buenos + [("C:/evil.npy", b"x")],
        "backslash": buenos + [("words\\..\\evil.npy", b"x")],
        "extra file": buenos + [("run.bat", b"echo")],
        "duplicate": buenos + [(ej, d[ej])],
        "too big": con(ej, b"0" * (respaldo.MAX_NPY + 1)),
        "many files": buenos + [(f"words/0003/ejemplo_{i:04d}.npy", b"x") for i in range(9999)]
                             + [(f"words/0004/ejemplo_{i:04d}.npy", b"x") for i in range(9999)]
                             + [(f"words/0005/ejemplo_{i:04d}.npy", b"x") for i in range(99)],
        "bomb": buenos + [(f"words/0001/ejemplo_{i:04d}.npy", b"\0" * 6_000_000) for i in range(10, 16)],
        "pickle": con(ultimo, pe._npy(np.array([pe._Explota()], dtype=object), pickle=True)),
        "float64": con(ultimo, pe._npy(a.astype(np.float64))),
        "shape": con(ultimo, pe._npy(a[:, :10])),
        "huge header": con(ultimo, cabecera.getvalue()),
        "truncated": con(ultimo, d[ej][:-8]),
        "no manifest": buenos[1:],
        "other zip": [("manifest.json", b'{"tipo": "x", "formato": 1}')],
        "bad word": con("words/0001/meta.json", json.dumps({**meta, "palabra": ["a"]}).encode()),
        "bad times": con("words/0001/meta.json", json.dumps({**meta, "tiempos": ["x", "y", "z"]}).encode()),
        "deep json": con("words/0001/meta.json", b"[" * 90000),
        "newer": con("manifest.json", json.dumps({"tipo": respaldo.TIPO, "formato": 2}).encode()),
    }
    pc = BASE / "victim" / "mis_senas"
    pe._Explota.__reduce__  # noqa: B018
    for nombre, entradas in malos.items():
        r = BASE / "bad.zip"
        with zipfile.ZipFile(r, "w", zipfile.ZIP_DEFLATED) as z:
            for n, contenido in entradas:
                z.writestr(n, contenido)
        try:
            respaldo.restaurar(r, pc)
        except ValueError as exc:
            assert (nombre == "newer") == isinstance(exc, respaldo.VersionNueva), nombre
        else:
            raise AssertionError(f"accepted: {nombre}")
        assert not list(pc.iterdir()) and [p.name for p in pc.parent.iterdir()] == ["mis_senas"], nombre
    for nombre, contenido in (("not a zip", b"hello"), ("cut", bueno.read_bytes()[:500])):
        (BASE / "bad.zip").write_bytes(contenido)
        try:
            respaldo.restaurar(BASE / "bad.zip", pc)
        except ValueError:
            continue
        raise AssertionError(f"accepted: {nombre}")
    assert not list(BASE.rglob("evil.npy"))
    print(f"  {len(malos) + 2} hostile or newer zips rejected, nothing written")


def prueba_formato(origen: Path) -> None:
    mias = origen / "mis_senas"
    datos._apuntar(origen)
    nueva = mias / "future-12345678"
    nueva.mkdir()
    (nueva / "meta.json").write_text(json.dumps({"palabra": "future word", "formato": 2}), encoding="utf-8")
    (nueva / "ejemplo_0001.npy").write_bytes(b"something this version does not know")
    antes = huellas(nueva)
    capa = ensenar.nueva_capa()
    assert "future word" not in [p["palabra"] for p in capa.palabras()]
    assert respaldo.de_version_nueva(mias) == ["future word"]
    capa.borrar(nueva.name)
    assert respaldo.guardar(BASE / "f.zip", mias)["saltadas"] == ["future word"]
    sid = capa.agregar("future word", [np.stack(pe.sena())])
    assert sid != nueva.name and huellas(nueva) == antes
    capa.borrar(sid)
    shutil.rmtree(nueva)
    print("  a sign from a newer version is kept, ignored and reported")


def prueba_umbral() -> None:
    ruta = BASE / "s.json"
    ruta.write_text(json.dumps({"umbral": 0.95, "tam": "pequeno", "futuro": [1]}), encoding="utf-8")
    aj = ajustes.cargar(ruta)
    cfg = {"umbral": 0.6, "modelo": {}}
    assert aj["umbral"] == 0.95 and not ajustes.ajustar_umbral(aj, cfg) and aj["umbral"] == 0.95
    cfg["modelo"]["version"] = "2"
    assert ajustes.ajustar_umbral(aj, cfg) and aj["umbral"] == 0.6 and aj["tam"] == "pequeno"
    aj["umbral"] = 0.8
    assert ajustes.guardar(aj, ruta)
    aj = ajustes.cargar(ruta)
    assert not ajustes.ajustar_umbral(aj, cfg) and aj["umbral"] == 0.8
    assert json.loads(ruta.read_text(encoding="utf-8"))["futuro"] == [1]
    print("  threshold reset once per new model; other and unknown settings kept")


def prueba_ventana(origen: Path, fotos: Path | None, script: Path | None) -> None:
    import app
    import exportar
    import i18n
    datos._apuntar(origen)
    abiertas: list = []
    exportar.abrir_carpeta = abiertas.append
    zip_ = BASE / "window.zip"
    ensenar.filedialog.asksaveasfilename = lambda **_k: str(zip_)
    ensenar.filedialog.askopenfilename = lambda **_k: str(zip_)
    root = tk.Tk()
    ttk.Style(root).theme_use("clam")  # the theme the app uses
    root.withdraw()
    fallos: list = []
    root.report_callback_exception = lambda *e: fallos.append(e[1])
    host = pe.Anfitrion()
    host.cfg = app.lengua.cargar_config("asl")
    for idi in ("en", "es"):
        i18n.set_idioma(idi)
        v = ensenar.Ventana(host, root, "mis")
        root.update()
        t = pe.textos(v.cuerpo)
        for clave in ("m.save_copy", "m.restore", "m.open_folder", "m.backup_help"):
            assert i18n.tr(clave) in t, clave
        assert str(datos.MIS_SENAS) in t

        def foto(nombre: str) -> None:
            if not (fotos and script):
                return
            fotos.mkdir(parents=True, exist_ok=True)
            v.deiconify()
            v.lift()
            for _ in range(15):
                root.update()
                time.sleep(0.03)
            ruta = fotos / f"{idi}_{nombre}.png"
            p = subprocess.Popen(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script),
                                  "-ProcId", str(os.getpid()), "-Salida", str(ruta)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            limite = time.time() + 40
            while p.poll() is None and time.time() < limite:
                root.update()
                time.sleep(0.02)
            print("   ", ruta.name, "ok" if ruta.exists() else "FAILED")

        foto("mysigns_top")
        v._lienzo.yview_moveto(1.0)
        foto("mysigns_bottom")
        v.abrir_carpeta_senas()
        assert abiertas[-1].parent == datos.MIS_SENAS
        v.guardar_copia()
        assert zip_.is_file() and i18n.tr("m.saved", n=2) in pe.textos(v.cuerpo)
        v.restaurar_copia()
        assert i18n.tr("m.restored", a=0, b=0) in pe.textos(v.cuerpo)
        root.update()
        foto("mysigns_restored")
        zip_.write_bytes(b"not a zip")
        v.restaurar_copia()
        assert i18n.tr("m.restore_bad") in pe.textos(v.cuerpo)
        root.update()
        foto("mysigns_bad_file")
        v.cerrar()
    root.destroy()
    assert not fallos, fallos
    print("  «My signs»: save a copy, restore, bad file and open folder work in EN and ES")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capturas", type=Path)
    ap.add_argument("--script", type=Path, help="PrintWindow helper (.ps1)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        origen = prueba_actualizacion()
        prueba_cortes(origen)
        zip_ = prueba_respaldo(origen)
        prueba_zip_hostil(zip_)
        prueba_formato(origen)
        prueba_umbral()
        prueba_ventana(origen, args.capturas, args.script)
    finally:
        shutil.rmtree(BASE, ignore_errors=True)
    print("UPDATE TEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
