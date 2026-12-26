"""Collects the licence texts of everything inside the bundle. Run by tools/construir.py with the
build environment's Python: licencias.py <PyInstaller work folder> <bundle folder>"""
from __future__ import annotations

import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

NOMBRES = re.compile(r"(licen[cs]e|copying|notice|authors|third.?party)", re.I)
TEXTOS = {".txt", ".md", ".rst", ".terms", ".apache", ".bsd", ".mit", ""}

trabajo, paquete = Path(sys.argv[1]), Path(sys.argv[2])
destino = paquete / "THIRD_PARTY_LICENSES"
shutil.rmtree(destino, ignore_errors=True)
destino.mkdir()

# names of every module and file PyInstaller put in the bundle
indice = "".join(f.read_text(encoding="utf-8", errors="ignore") for f in trabajo.glob("*.toc"))
usados = set(re.findall(r"\('([A-Za-z_]\w*)[.'\\/]", indice))
dists = {d for m, lista in metadata.packages_distributions().items() if m in usados for d in lista}
# the launcher itself and PyInstaller's start-up hooks are always inside the .exe
dists |= {"pyinstaller", "pyinstaller-hooks-contrib"}
lineas = []


def guardar(origen: Path, carpeta: str, nombre: str) -> None:
    (destino / carpeta).mkdir(exist_ok=True)
    shutil.copyfile(origen, destino / carpeta / nombre)


for nombre in sorted(dists, key=str.lower):
    d = metadata.distribution(nombre)
    carpeta = f"{d.metadata['Name']}-{d.version}"
    hallados = [Path(d.locate_file(f)) for f in (d.files or [])
                if NOMBRES.search(f.name) and Path(f.name).suffix.lower() in TEXTOS]
    for i, f in enumerate(hallados):
        if f.is_file():
            guardar(f, carpeta, f.name if i == 0 or not (destino / carpeta / f.name).exists() else f"{i}-{f.name}")
    declarada = d.metadata.get("License-Expression") or (d.metadata.get("License") or "see files").splitlines()[0]
    if not (destino / carpeta).is_dir():
        sys.exit(f"No licence file found for {carpeta}")
    lineas.append(f"{carpeta}: {declarada}")

base = Path(sys.base_prefix)
guardar(base / "LICENSE.txt", "Python", "LICENSE.txt")
guardar(paquete / "_internal" / "_tk_data" / "license.terms", "Tcl-Tk", "license.terms")
# Apache 2.0 also covers OpenSSL 3 and the MediaPipe model files
guardar(Path(__file__).resolve().parent.parent / "LICENSE", "Apache-2.0", "LICENSE.txt")

(destino / "README.txt").write_text(
    f"Third-party software inside SeeMyWords (folders next to this file).\n\n"
    f"Python {sys.version.split()[0]} (PSF licence, includes notes on bzip2 and Microsoft code)\n"
    "Tcl/Tk (Tcl/Tk licence)\nOpenSSL 3 (Apache-2.0)\nlibffi (MIT), zlib (zlib licence), SQLite and liblzma (public domain)\n"
    "Microsoft Visual C++ and Universal C runtime files (Microsoft redistributable terms)\n"
    "MediaPipe model files (Apache-2.0)\n"
    "FFmpeg inside OpenCV (opencv_videoio_ffmpeg*.dll), LGPL-2.1: see the opencv folder;\n"
    "  it is a separate file that can be replaced. Source: https://github.com/opencv/opencv-python\n"
    "The PyInstaller start program is under GPL with an exception that allows any licence for the app.\n\n"
    "Python packages:\n" + "\n".join(lineas) + "\n\n"
    "The sign model unificado.onnx is CC BY 4.0: see NOTICE and CREDITS.md next to the program.\n",
    encoding="utf-8")
print(f"licences: {len(lineas)} packages")
