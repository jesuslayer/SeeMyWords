"""Tests the "too slow" warning: the decision with fake time, then the window. No camera."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_prueba_data_")  # never the real settings
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402  (imports ai_edge_litert first)
import capture  # noqa: E402
import lento  # noqa: E402
import tkinter as tk  # noqa: E402


def _sin_camara(*_a, **_k):
    raise AssertionError("the test must never open the camera")


capture.open_camera = _sin_camara


def correr(a, fps, desde, hasta, oscuro=False):
    """Feeds 10 samples a second; returns the times at which the answer changed."""
    cambios = []
    for i in range(int(desde * 10), int(hasta * 10)):
        antes = a.lento
        if a.actualizar(fps, i / 10, oscuro) != antes:
            cambios.append(i / 10)
    return cambios


a = lento.AvisoLento()
assert correr(a, 13, 0, 30) == [10.0]                    # 5 s ignored, then 5 s slow
assert correr(a, 22, 30, 60) == []                       # between the limits: stays
assert correr(a, 31, 60, 62) == [] and correr(a, 13, 62, 63) == [] and a.lento   # a short good spell
assert correr(a, 31, 63, 70) == [66.0] and not a.lento   # 3 s good
assert correr(a, 22, 70, 90) == []                       # between the limits: stays off
assert correr(a, 13, 90, 94) == [] and correr(a, 31, 94, 95) == [] and correr(a, 13, 95, 101) == [100.0]
assert correr(a, 13, 101, 110, oscuro=True) == [101.0] and not a.lento   # dark: the dark warning speaks
assert correr(a, 13, 110, 120) == [115.0]                # light again: starts counting again
b = lento.AvisoLento()
assert correr(b, 1, 100, 104.9) == [] and correr(b, 31, 104.9, 130) == []   # slow start only
assert lento.siguiente("alta") == "normal" and lento.siguiente("normal") == "rapida"
assert lento.siguiente("rapida") is None

# the window
root = tk.Tk()
fallos: list = []
root.report_callback_exception = lambda *e: fallos.append(e[1])
x = app.App(root, guardar_ajustes=True)
root.geometry("900x560+0+0")
arranques: list = []
camara = type("C", (), {"stop_event": type("E", (), {"set": lambda s: None})(), "refine": False,
                        "join": lambda s, timeout=None: None})


def arrancar():
    x.worker = camara()
    arranques.append(x.aj["calidad"])


x.start = arrancar
imagen = app.np.full((480, 640, 3), 90, app.np.uint8)


def cuadro(lento_, **mas):
    x.push({"frame": imagen, "fps": 12.0, "hands": 0, "face": False, "pose": False, "mask": "visible",
            "grab": None, "sub": None, "lento": lento_, **mas})
    x.poll()
    root.update()


for idioma in ("es", "en"):
    x.cambiar_ui(idioma)
    root.update()
    root.after(30)
    root.update()
    x._set("calidad", "alta")
    x.combo_calidad.set(app.tr("quality.alta"))
    x.start()
    cuadro(False)
    assert not x.aviso_lento.winfo_ismapped()
    antes = x.video.winfo_geometry()
    cuadro(True)
    assert x.aviso_lento.winfo_ismapped() and x.btn_calidad.winfo_ismapped()
    assert x.video.winfo_geometry() == antes, "the warning moved the layout"
    assert x.aviso_lento.winfo_y() < x.video.winfo_y() + x.video.winfo_height() / 3   # subtitles are below
    assert app.tr("quality.normal") in x.btn_calidad.cget("text")
    x.btn_calidad.invoke()
    root.update()
    assert x.aj["calidad"] == "normal" and arranques[-1] == "normal" and not x.aviso_lento.winfo_ismapped()
    assert app.ajustes.cargar()["calidad"] == "normal" and x.combo_calidad.get() == app.tr("quality.normal")
    cuadro(True)
    x.btn_calidad.invoke()
    assert x.aj["calidad"] == "rapida" == arranques[-1]
    cuadro(True)
    assert x.aviso_lento.winfo_ismapped() and not x.btn_calidad.winfo_ismapped()
    assert x.lbl_lento.cget("text") == app.tr("w.slow_fast")
    x.stop()
    x.reset_ui()
    root.update()
    assert not x.aviso_lento.winfo_ismapped()
    x.start()
    x.ensenando = True
    cuadro(True)
    assert not x.aviso_lento.winfo_ismapped()
    x.ensenando = False
    x._set("pos", "arriba")                               # subtitles at the top: the warning goes down
    cuadro(True)
    assert x.aviso_lento.winfo_y() > x.video.winfo_y() + x.video.winfo_height() / 2
    x._set("pos", "abajo")
    x.stop()
x.on_close()
assert not fallos, fallos
shutil.rmtree(os.environ["SEEMYWORDS_DATA"], ignore_errors=True)
print("SLOW WARNING TEST OK")
