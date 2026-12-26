"""Entry point of the installed app (SeeMyWords.exe). From source you run app.py directly.

A windowed .exe has no console: messages go to a small log in the user folder, and a failed start
shows a window. «--selftest [--resultado FILE]» tests without the camera and writes a result file.
"""
from __future__ import annotations

import atexit
import ctypes
import io
import logging
import logging.handlers
import os
import re
import shutil
import sys
import tempfile
import threading
import traceback
from pathlib import Path

ID_APP = "SeeMyWords.SeeMyWords"   # same as in SeeMyWords.iss
MUTEX = "SeeMyWordsRunning"        # same as in SeeMyWords.iss


def limpiar(texto: str) -> str:
    """Removes what could be personal from a log line: words, word folders and the user's name."""
    texto = re.sub(r"«[^»]*»", "«…»", texto)
    texto = re.sub(r"[^\s'\"(]*mis_senas[^'\")\n]*", "mis_senas/…", texto)
    texto = re.sub(r"\b[a-z0-9]+(?:-[a-z0-9]+)*-[0-9a-f]{8}(?:-\d+)?\b", "<word>", texto)
    casa = os.environ.get("USERPROFILE", "")
    if casa:
        for forma in (casa, casa.replace("\\", "\\\\"), casa.replace("\\", "/")):
            texto = re.sub(re.escape(forma), "%USERPROFILE%", texto, flags=re.I)
    return texto


def sin_mensaje(tipo: type, tb) -> str:
    """Error type and code lines only: messages can contain the user's words."""
    return "".join(traceback.format_tb(tb)) + tipo.__name__


class Registro(io.TextIOBase):
    """Stands in for stdout and stderr."""

    def __init__(self, log: logging.Logger, copia: list[str] | None) -> None:
        self.log, self.copia, self.resto = log, copia, ""
        self.cierre = threading.RLock()

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        with self.cierre:
            *lineas, self.resto = (self.resto + s).split("\n")
            for linea in lineas:
                if linea.strip():
                    self.anotar(linea)
        return len(s)

    def anotar(self, linea: str) -> None:
        if self.copia is not None:
            self.copia.append(linea)
        self.log.info(limpiar(linea))


def abrir_log(carpeta: Path) -> tuple[logging.Logger, Path | None]:
    log = logging.getLogger("smw")
    log.setLevel(logging.INFO)
    log.propagate = False
    for base in (carpeta, Path(tempfile.gettempdir()) / "SeeMyWords"):
        try:
            base.mkdir(parents=True, exist_ok=True)
            ruta = base / "seemywords.log"
            h = logging.handlers.RotatingFileHandler(ruta, maxBytes=200_000, backupCount=2, encoding="utf-8")
        except OSError:
            continue
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(h)
        return log, ruta
    log.addHandler(logging.NullHandler())
    return log, None


def extras_selftest() -> None:
    """Facts about the frozen program, added to the result file."""
    import numpy as np

    import capture
    import datos
    import lengua
    import reconocedor
    import rendimiento
    from version import VERSION

    print("version:", VERSION, "| frozen:", datos.CONGELADO, "| python:", sys.version.split()[0])
    print("efficiency mode opt-out:", rendimiento.velocidad_completa())
    print("data folder is outside the app:", not datos.DATOS.is_relative_to(Path(sys.executable).parent))
    rec = reconocedor.Reconocedor(lengua.cargar_config("asl"))
    print("model:", rec.tipo, "|", len(rec.nombres), "classes")
    foto = np.full((480, 640, 3), 90, np.uint8)   # synthetic picture: a simple drawn figure
    capture.cv2.circle(foto, (320, 140), 60, (160, 180, 220), -1)
    capture.cv2.rectangle(foto, (230, 210), (410, 470), (120, 80, 40), -1)
    for complejidad in (0, 1, 2):  # the three quality options, all offline
        with capture.create_holistic(complejidad, refine_face=True) as h:
            capture.process_frame(h, foto)
        print("holistic", complejidad, "OK")
    pesados = {"torch", "pandas", "pyarrow", "kaggle", "onnx", "jax", "jaxlib", "scipy", "ai_edge_litert"}
    print("developer packages loaded:", sorted(pesados & set(sys.modules)) or "none")


def main() -> int:
    args = sys.argv[1:]
    prueba = "--selftest" in args
    resultado = Path(os.environ.get("TEMP", ".")) / "SeeMyWords-selftest.txt"
    if "--resultado" in args:
        i = args.index("--resultado")
        resultado = Path(args[i + 1])
        del sys.argv[i + 1:i + 3]
    if prueba:  # never the user's signs and settings
        os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_selftest_data_")
        atexit.register(shutil.rmtree, os.environ["SEEMYWORDS_DATA"], True)

    import datos

    log, ruta = abrir_log(datos.DATOS / "logs")
    atexit.register(logging.shutdown)  # runs first: closes the file before the temp folder is removed
    copia: list[str] | None = [] if prueba else None
    sys.stdout = sys.stderr = Registro(log, copia)

    def fallo(tipo, valor, tb) -> None:
        sys.stderr.write(sin_mensaje(tipo, tb) + "\n")

    sys.excepthook = fallo
    threading.excepthook = lambda a: fallo(a.exc_type, a.exc_value, a.exc_traceback)

    codigo = 0
    try:
        if sys.platform == "win32":
            ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX)  # lets the installer see the app is open
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ID_APP)
        import tkinter as tk
        tk.Tk.report_callback_exception = lambda _self, tipo, valor, tb: fallo(tipo, valor, tb)
        import app
        if prueba:
            import capture

            def sin_camara(*_a, **_k):
                raise AssertionError("the self test must never open the camera")

            capture.open_camera = sin_camara
            extras_selftest()
        app.main()
    except SystemExit as exc:
        codigo = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    except BaseException as exc:
        codigo = 1
        sys.stderr.write("".join(traceback.format_exception(exc)) + "\n")
        if not prueba:
            donde = str(ruta) if ruta else "-"
            ctypes.windll.user32.MessageBoxW(
                None,
                f"SeeMyWords could not start.\nDetails are in this file:\n{donde}\n\n"
                f"SeeMyWords no pudo abrirse.\nLos detalles están en este archivo:\n{donde}",
                "SeeMyWords", 0x10)
    if prueba:
        texto = "\n".join(copia or []) + f"\nEXIT {codigo}\n"
        resultado.write_text(texto, encoding="utf-8")
    return codigo


if __name__ == "__main__":
    sys.exit(main())
