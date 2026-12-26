"""Revisa todo lo que git incluiría, antes de publicar. Sale con 1 si encuentra algo.

Uso:  python tools/revisar_publicacion.py
No guarda datos personales aquí: el nombre de usuario y del equipo se leen al ejecutar.
"""
from __future__ import annotations

import getpass
import platform
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MAX_BYTES = 1_000_000
PROHIBIDAS = {
    "modelo": {".onnx", ".tflite", ".pt", ".pth", ".pkl", ".gguf", ".h5", ".safetensors", ".task"},
    "datos .npy": {".npy", ".npz", ".parquet"},
    "multimedia": {".mp4", ".avi", ".mov", ".mkv", ".webm", ".jpg", ".jpeg", ".png", ".gif", ".bmp",
                   ".wav", ".mp3", ".m4a", ".srt"},
    "comprimido": {".zip", ".7z", ".rar", ".gz"},
}
PATRONES = {
    # carpetas personales (Windows, macOS, Linux) y rutas de otros discos
    "ruta personal": r"(?i)\b[a-z]:(?:\\|/)+users(?:\\|/)+[\w.-]+|(?<![\w.])/(?:home|Users)/[a-z][\w.-]*/",
    "ruta de disco": r"(?<![A-Za-z])[D-Z]:(?:\\\\|\\|/)(?=[\w .-]{2,})",
    "correo": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}",
    "clave o token": r"(?:ghp|gho|ghs)_[A-Za-z0-9]{30,}|github_pat_\w{30,}|hf_[A-Za-z0-9]{30,}|KGAT_[A-Za-z0-9]{20,}"
                     r"|sk-[A-Za-z0-9_-]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}"
                     r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
                     r"|(?i:(?:api[_-]?key|token|secret|password|\"key\"))\s*[:=]\s*[\"'][A-Za-z0-9_\-]{20,}[\"']",
    "marca ajena": "(?i)spi" + "der",
}
# the only binary files allowed: our own drawings and two example screenshots
IMAGENES_OK = {"icon.ico", "docs/logo.png", "docs/main.png", "docs/teach.png"}
METADATOS = (b"tEXt", b"iTXt", b"zTXt", b"eXIf")   # PNG chunks that can carry personal data
CORREOS_OK = ("noreply", "@example.", "@users.noreply.github.com")


def datos_del_equipo() -> list[tuple[str, str]]:
    res = []
    for etiqueta, valor in (("usuario del equipo", getpass.getuser()), ("nombre del equipo", platform.node())):
        if valor and len(valor) >= 4:
            res.append((etiqueta, rf"(?i)(?<![\w]){re.escape(valor)}(?![\w])"))
    return res


def archivos() -> list[Path]:
    r = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=RAIZ,
                       capture_output=True, check=True)
    return [RAIZ / n for n in r.stdout.decode("utf-8").split("\0") if n]


def main() -> int:
    for salida in (sys.stdout, sys.stderr):
        try:
            salida.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    patrones = [(k, re.compile(v)) for k, v in [*PATRONES.items(), *datos_del_equipo()]]
    fallos: list[str] = []
    lista = [f for f in archivos() if f.is_file()]
    for f in lista:
        rel = f.relative_to(RAIZ).as_posix()
        if rel in IMAGENES_OK:
            datos = f.read_bytes()
            if len(datos) > MAX_BYTES or any(m in datos for m in METADATOS):
                fallos.append(f"{rel}: imagen grande o con metadatos")
            continue
        for tipo, extensiones in PROHIBIDAS.items():
            if f.suffix.lower() in extensiones:
                fallos.append(f"{rel}: {tipo}")
        if f.stat().st_size > MAX_BYTES:
            fallos.append(f"{rel}: archivo grande ({f.stat().st_size} bytes)")
            continue
        texto = f.read_bytes().decode("utf-8", errors="ignore")
        if "\0" in texto:
            fallos.append(f"{rel}: archivo binario")
            continue
        for n, linea in enumerate([rel, *texto.splitlines()]):     # n = 0: el nombre del archivo
            for tipo, patron in patrones:
                for m in patron.finditer(linea):
                    if tipo == "correo" and any(x in m.group() for x in CORREOS_OK):
                        continue
                    # no se imprime el texto encontrado: podría ser un secreto
                    fallos.append(f"{rel}:{n}: {tipo}")
    fallos = list(dict.fromkeys(fallos))
    for x in fallos:
        print(x)
    print(f"{len(lista)} archivos revisados, {len(fallos)} problemas.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
