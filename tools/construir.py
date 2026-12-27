"""Builds the Windows installer. One command, from the repository folder:

    uv run --no-project --managed-python --python 3.11 tools/construir.py

Steps: environment -> tests -> PyInstaller -> checks -> Setup.exe + SHA256SUMS (if Inno Setup 6 is
installed). Everything goes to ../SeeMyWords-build. Stops at the first error. The camera is never
opened and the user's signs and settings are never read or written.

Needs uv, git, config/asl/unificado.onnx, and two MediaPipe models in <build>/mediapipe-models.

Signing is off by default. To sign SeeMyWords.exe, the uninstaller and Setup.exe, set SMW_SIGN to the
signing command with {file} where the file goes, for example
    signtool sign /fd SHA256 /tr <timestamp server> /td SHA256 /a {file}
The certificate stays outside the repository. Signing does not change the AppId or how updates work.
"""
from __future__ import annotations

import argparse
import ast
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
INSTALADOR = RAIZ / "installer"
PYTHON = "3.11.17"
URL_MODELOS = "https://storage.googleapis.com/mediapipe-assets/"
# Holistic "Fast" and "High" quality. The MediaPipe package does not include them, and the
# installed app must not download anything.
MODELOS = {
    "pose_landmark_lite.tflite": "1150dc68a713b80660b90ef46ce4e85c1c781bb88b6e3512cc64e6a685ba5588",
    "pose_landmark_heavy.tflite": "59e42d71bcd44cbdbabc419f0ff76686595fd265419566bd4009ef703ea8e1fe",
}
PRUEBAS = ["app.py --selftest", "tools/prueba_mascara.py", "tools/prueba_porcentaje.py", "tools/prueba_luz.py",
           "tools/prueba_lento.py", "tools/prueba_camaras.py", "tools/prueba_panel.py", "tools/prueba_temas.py",
           "tools/prueba_fase5.py", "tools/prueba_ensenar.py", "tools/prueba_modelo.py", "tools/prueba_personal.py"]
# Not here: tools that need datasets, training packages or files that are not in the repository.


def paso(texto: str) -> None:
    print(f"\n== {texto}", flush=True)


def correr(*orden, **kw) -> subprocess.CompletedProcess:
    r = subprocess.run([str(x) for x in orden], **kw)
    if r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {' '.join(str(x) for x in orden)}\n{r.stdout or ''}{r.stderr or ''}")
    return r


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def foto(carpeta: Path) -> dict:
    return {str(f.relative_to(carpeta)): (f.stat().st_size, f.stat().st_mtime_ns)
            for f in carpeta.rglob("*") if f.is_file()}


def entorno(build: Path) -> Path:
    paso("environment")
    venv = build / "venv"
    shutil.rmtree(venv, ignore_errors=True)
    correr("uv", "venv", "--managed-python", "--python", PYTHON, venv)
    py = venv / "Scripts" / "python.exe"
    correr("uv", "pip", "install", "--python", py, "--no-deps", "-r", RAIZ / "requirements-app.txt",
           "-r", INSTALADOR / "requirements-build.txt")
    destino = venv / "Lib" / "site-packages" / "mediapipe" / "modules" / "pose_landmark"
    for nombre, huella in MODELOS.items():
        origen = build / "mediapipe-models" / nombre
        if not origen.is_file() or sha256(origen) != huella:
            sys.exit(f"Missing or wrong file: {origen}\nDownload it from {URL_MODELOS}{nombre}")
        shutil.copyfile(origen, destino / nombre)
    cfg = json.loads((RAIZ / "config" / "asl" / "config.json").read_text(encoding="utf-8"))["modelo"]
    modelo = RAIZ / "config" / "asl" / cfg["archivo"]
    if not modelo.is_file() or sha256(modelo) != cfg["sha256"]:
        sys.exit(f"Missing or wrong sign model: {modelo} (see README)")
    return py


def pruebas(py: Path, tmp: Path) -> None:
    paso("tests from source")
    # on a clean copy (the files git knows, plus the model): no personal files, no lab folder next to it
    lista = subprocess.run(["git", "ls-files", "-z", "-co", "--exclude-standard"], cwd=RAIZ,
                           capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    copia = tmp / "source" / "SeeMyWords"
    for n in [n for n in lista if n] + ["config/asl/unificado.onnx"]:
        (copia / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAIZ / n, copia / n)
    env = {**os.environ, "PYTHONPATH": str(copia / "installer" / "stubs"), "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONIOENCODING": "utf-8"}

    def una(orden: str):
        datos = tempfile.mkdtemp(dir=tmp)
        t = time.time()
        r = subprocess.run([str(py), *orden.split()], cwd=copia, env={**env, "SEEMYWORDS_DATA": datos},
                           capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        return orden, r, time.time() - t

    with ThreadPoolExecutor(4) as pool:
        resultados = list(pool.map(una, PRUEBAS))
    for orden, r, t in resultados:
        print(f"{'ok  ' if not r.returncode else 'FAIL'} {orden} ({t:.0f} s)")
    malos = [(o, r) for o, r, _ in resultados if r.returncode]
    if malos:
        sys.exit("\n".join(f"--- {o}\n{r.stdout[-2000:]}{r.stderr[-3000:]}" for o, r in malos))


def empaquetar(py: Path, build: Path, banco: bool = False) -> Path:
    paso("PyInstaller" + (" (test build)" if banco else ""))
    nombre = "banco" if banco else "SeeMyWords"
    dist, trabajo = build / ("dist-banco" if banco else "dist"), build / ("work-banco" if banco else "work")
    # PyInstaller takes DLLs from PATH. With the normal PATH an old MSVCP140.dll of some other program
    # gets in and MediaPipe does not load, so only Windows and the build environment are on it.
    sistema = os.environ["SystemRoot"]
    env = {**os.environ, "PYTHONHASHSEED": "0", "SOURCE_DATE_EPOCH": "1700000000",
           "SMW_BANCO": "1" if banco else "", "SMW_GIT": shutil.which("git"),
           "PATH": os.pathsep.join([str(py.parent), f"{sistema}\\System32", sistema])}
    correr(py, "-m", "PyInstaller", INSTALADOR / "SeeMyWords.spec", "--distpath", dist, "--workpath", trabajo,
           "--noconfirm", "--clean", "--log-level", "WARN", cwd=build, env=env)
    revisar_origenes(py, build, trabajo / "SeeMyWords" / "COLLECT-00.toc")
    paquete = dist / nombre
    if not banco:
        for f in ("LICENSE", "NOTICE", "CREDITS.md", "icon.ico"):
            shutil.copyfile(RAIZ / f, paquete / f)
        correr(py, INSTALADOR / "licencias.py", trabajo / "SeeMyWords", paquete)
    return paquete


def revisar_origenes(py: Path, build: Path, toc: Path) -> None:
    """Every file in the bundle comes from the build environment, the repository, Python or Windows."""
    base = subprocess.run([str(py), "-c", "import sys; print(sys.base_prefix)"], capture_output=True,
                          text=True, check=True).stdout.strip()
    permitidas = [Path(p).resolve() for p in (build, RAIZ, base, os.environ["SystemRoot"])]
    entradas = ast.literal_eval(toc.read_text(encoding="utf-8"))
    ajenos = sorted({origen for grupo in entradas if isinstance(grupo, list) for _d, origen, _t in grupo
                     if origen and Path(origen).is_absolute()
                     and not any(Path(origen).resolve().is_relative_to(p) for p in permitidas)})
    if ajenos:
        sys.exit("files from other programs got into the bundle:\n" + "\n".join(ajenos))


def buscar_datos_personales(paquete: Path) -> None:
    """User name, home folder and git e-mail must not be inside any file (also inside .zip and .exe).
    In other people's binaries the bare name is only looked for as part of a path: word lists (such as
    the Brotli dictionary inside Pillow) contain common first names."""
    correo = subprocess.run(["git", "config", "user.email"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    nombre_usuario = getpass.getuser()
    buscados = {"home folder": str(Path.home()), "home folder /": Path.home().as_posix(), "git e-mail": correo,
                "user folder": f"\\{nombre_usuario}\\", "user folder /": f"/{nombre_usuario}/"}

    def formas(d: dict) -> list:
        return [(k, f) for k, v in d.items() if len(v) >= 4
                for f in (v.lower().encode(), v.lower().encode("utf-16-le"))]

    patrones = formas(buscados)
    propios = patrones + formas({"user name": nombre_usuario})  # our code, config and documents
    ajenos = ("_internal" + os.sep, "THIRD_PARTY_LICENSES" + os.sep)
    nuestros = ("_internal" + os.sep + "config" + os.sep,)

    def revisar(nombre: str, datos: bytes) -> list[str]:
        bajo = datos.lower()
        de_otros = nombre.startswith(ajenos) and not nombre.startswith(nuestros)
        return [f"{nombre}: {k}" for k, p in (patrones if de_otros else propios) if p in bajo]

    fallos = []
    for f in paquete.rglob("*"):
        if not f.is_file():
            continue
        rel = str(f.relative_to(paquete))
        fallos += revisar(rel, f.read_bytes())
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                for n in z.namelist():
                    fallos += revisar(f"{rel}!{n}", z.read(n))
    # the Python code inside the .exe is compressed: unpack it and look at the file names too
    from_exe = subprocess.run([str(paquete.parent.parent / "venv" / "Scripts" / "python.exe"), "-I", "-c",
                               CODIGO_PYZ, str(paquete / "SeeMyWords.exe")], capture_output=True)
    if from_exe.returncode:
        sys.exit("could not read the .exe:\n" + from_exe.stderr.decode(errors="replace"))
    fallos += revisar("SeeMyWords.exe (unpacked)", from_exe.stdout)
    if fallos:
        sys.exit("personal data in the bundle:\n" + "\n".join(sorted(set(fallos))[:40]))
    print("ok   no user name, home folder or e-mail of this computer in the bundle")


CODIGO_PYZ = r"""
import marshal, sys, zlib
from PyInstaller.archive.readers import CArchiveReader
exe = CArchiveReader(sys.argv[1])
salida = sys.stdout.buffer
for nombre in exe.toc:
    if nombre.lower().endswith((".pyz",)):
        pyz = exe.open_embedded_archive(nombre)
        for mod in pyz.toc:
            codigo = pyz.extract(mod)
            if codigo is not None:
                salida.write(codigo if isinstance(codigo, bytes) else marshal.dumps(codigo))
    else:
        datos = exe.extract(nombre)
        salida.write(datos or b"")
"""


def comprobar(paquete: Path, build: Path, tmp: Path) -> None:
    paso("checks on the frozen app")
    buscar_datos_personales(paquete)
    # a path with spaces and accents, and a PATH without any Python
    copia = build / "prueba ñ á" / "SeeMyWords"
    shutil.rmtree(copia.parent, ignore_errors=True)
    shutil.copytree(paquete, copia)
    sistema = os.environ["SystemRoot"]
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV", "UV_", "TCL", "TK_"))}
    env["PATH"] = f"{sistema}\\System32;{sistema}"
    # like a user called «José Peña»: temp and data folders with accents too
    acentos = tmp / "José Peña ü"
    acentos.mkdir()
    env["TEMP"] = env["TMP"] = str(acentos)
    env["SEEMYWORDS_DATA"] = tempfile.mkdtemp(dir=acentos)
    salida = tmp / "selftest.txt"
    antes = foto(copia)
    t = time.time()
    r = subprocess.run([str(copia / "SeeMyWords.exe"), "--selftest", "--resultado", str(salida)],
                       env=env, cwd=tmp, timeout=600)
    texto = salida.read_text(encoding="utf-8") if salida.is_file() else "(no result file)"
    (build / "selftest.txt").write_text(texto, encoding="utf-8")
    if r.returncode or "SELFTEST OK" not in texto:
        sys.exit(f"frozen self test failed ({r.returncode}):\n{texto}")
    if foto(copia) != antes:
        sys.exit("the app wrote inside its own folder")
    print(f"ok   frozen self test ({time.time() - t:.0f} s), nothing written in the app folder")
    print("\n".join(x for x in texto.splitlines() if x.startswith(("version", "efficiency", "data folder",
                                                                 "model", "holistic", "developer", "EXIT"))))
    shutil.rmtree(copia.parent)


def comparar(py: Path, build: Path, tmp: Path, clips: Path, esperado: Path) -> None:
    exe = empaquetar(py, build, banco=True) / "banco.exe"
    salida = tmp / "banco.json"
    correr(exe, clips, salida, env={**os.environ, "SEEMYWORDS_DATA": tempfile.mkdtemp(dir=tmp)},
           capture_output=True, encoding="utf-8", errors="replace")
    a, b = json.loads(salida.read_text()), json.loads(esperado.read_text())
    if len(a) != len(b):
        sys.exit(f"different number of clips: {len(a)} / {len(b)}")
    palabras = sum([w for w, _ in x[1]] != [w for w, _ in y[1]] for x, y in zip(a, b))
    mayor = max((abs(float(p) - float(q)) for x, y in zip(a, b) for (_, p), (_, q) in zip(x[1], y[1])), default=0)
    exactos = sum(x == y for x, y in zip(a, b))
    print(f"clips {len(a)}: identical {exactos}, different word lists {palabras}, largest difference {mayor:.2e}")
    if palabras or mayor > 1e-5:
        sys.exit("the frozen app does not give the same answers as the source")


def firmar(archivo: Path) -> None:
    """Optional code signing, only when SMW_SIGN is set (see the top of this file)."""
    orden = os.environ.get("SMW_SIGN", "").strip()
    if not orden:
        return
    if "{file}" not in orden:
        sys.exit("SMW_SIGN must contain {file}")
    correr(orden.replace("{file}", f'"{archivo}"'))


def instalador(paquete: Path, build: Path, version: str) -> None:
    paso("installer")
    candidatos = [shutil.which("ISCC"),
                  *(Path(os.environ.get(v, "-")) / sub / "ISCC.exe" for v, sub in
                    (("ProgramFiles(x86)", "Inno Setup 6"), ("ProgramFiles", "Inno Setup 6"),
                     ("LOCALAPPDATA", "Programs/Inno Setup 6")))]
    iscc = next((c for c in candidatos if c and Path(c).is_file()), None)
    if not iscc:
        print("Inno Setup 6 (ISCC.exe) not found: no Setup.exe was made.")
        return
    salida = build / "output"
    shutil.rmtree(salida, ignore_errors=True)
    orden = os.environ.get("SMW_SIGN", "").strip()
    firma = []
    if orden:  # Inno signs the uninstaller and Setup.exe itself ($f = quoted file, $q = quote)
        firma = ["/DSign", "/Ssmw=" + orden.replace('"', "$q").replace("{file}", "$f")]
    correr(iscc, "/Qp", f"/DAppVersion={version}", f"/DBundle={paquete}", f"/O{salida}", *firma,
           INSTALADOR / "SeeMyWords.iss")
    setup = salida / "SeeMyWords-Setup.exe"
    (salida / "SHA256SUMS.txt").write_text(f"{sha256(setup)}  {setup.name}\n", encoding="ascii", newline="\n")
    print(setup, f"{setup.stat().st_size / 1e6:.0f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", type=Path, default=RAIZ.parent / "SeeMyWords-build")
    ap.add_argument("--clips", type=Path, help="extra check: pickle of (word, array) made by you")
    ap.add_argument("--esperado", type=Path, help="answers of the source code for --clips (JSON)")
    args = ap.parse_args()
    build = args.build.resolve()
    if build.is_relative_to(RAIZ):
        sys.exit("the build folder must be outside the repository")
    if not shutil.which("uv") or not shutil.which("git"):
        sys.exit("uv and git are needed")
    version = {}
    exec((RAIZ / "version.py").read_text(encoding="utf-8"), version)
    build.mkdir(parents=True, exist_ok=True)
    inicio = time.time()
    with tempfile.TemporaryDirectory(prefix="smw_build_", ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        py = entorno(build)
        pruebas(py, tmp)
        paquete = empaquetar(py, build)
        firmar(paquete / "SeeMyWords.exe")  # before the checks, so the signed file is what gets tested
        comprobar(paquete, build, tmp)
        if args.clips and args.esperado:
            comparar(py, build, tmp, args.clips.resolve(), args.esperado.resolve())
        instalador(paquete, build, version["VERSION"])
    total = sum(f.stat().st_size for f in paquete.rglob("*") if f.is_file())
    print(f"\nDONE. Bundle {total / 1e6:.0f} MB in {paquete} ({time.time() - inicio:.0f} s)")


if __name__ == "__main__":
    main()
