"""Test without a camera: technical figures are hidden by default, the mask is off, and the OBS card works."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_panel_")
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import tkinter as tk  # noqa: E402

import numpy as np  # noqa: E402

import ajustes  # noqa: E402
import app  # noqa: E402
import capture  # noqa: E402
import exportar  # noqa: E402
import i18n  # noqa: E402


def sin_camara(*_a, **_k):
    raise AssertionError("this test must never open a camera")


class Hilo:  # stands for the camera thread
    refine = False
    stop_event = type("E", (), {"set": lambda self: None})()

    def is_alive(self) -> bool:
        return True

    def join(self, timeout: float | None = None) -> None:
        pass


def main() -> int:
    capture.open_camera = sin_camara
    assert ajustes.POR_DEFECTO["mascara"] is False and ajustes.POR_DEFECTO["detalles"] is False
    root = tk.Tk()
    a = app.App(root, guardar_ajustes=False)
    root.update()
    assert not a.hide_face and not a.hide_var.get() and not a.det_var.get()

    def cuadro() -> str:
        a.push({"frame": np.zeros((480, 640, 3), np.uint8), "fps": 29.6, "hands": 2, "face": True, "pose": True,
                "mask": "off", "sub": {"cap": True, "ultima": ("hello", 0.9)}})
        fin = time.perf_counter() + 3
        while not a.q.empty() and time.perf_counter() < fin:
            root.update()
        root.update()
        return a.status.get()

    a.worker = Hilo()
    a._ultimo_cuadro = time.perf_counter()
    for idioma in ("en", "es"):
        i18n.set_idioma(idioma)
        a.det_var.set(False)
        a._set("detalles", False)
        assert cuadro() == i18n.tr("st.on"), a.status.get()
        a._set("detalles", True)
        texto = cuadro()
        assert "FPS 29.6" in texto and "hello 90%" in texto, texto
    print("ok   figures only when asked for; mask off for a new user")

    a.obs = exportar.EscritorTexto(Path(os.environ["SEEMYWORDS_DATA"]) / "salidas" / "obs_subtitulo.txt")
    a.copiar_ruta_obs()
    assert a.obs.ruta.is_file() and root.clipboard_get() == str(a.obs.ruta)
    assert a.obs.escribir("Hello") and a.obs.ruta.read_text(encoding="utf-8") == "Hello"
    a.copiar_ruta_obs()
    assert a.obs.escribir("Hello") and a.obs.ruta.read_text(encoding="utf-8") == "Hello"
    root.clipboard_clear()
    a.worker = None
    a.on_close()
    print("ok   OBS: the file exists before OBS looks for it, and the path is copied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
