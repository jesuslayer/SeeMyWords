"""Tests camera names, the saved camera and every "no picture" case. No camera is ever opened.

  python tools/prueba_camaras.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from contextlib import nullcontext
from pathlib import Path

os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_prueba_data_")  # never the real settings
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402  (imports ai_edge_litert first)
import ajustes  # noqa: E402
import camaras  # noqa: E402
import capture  # noqa: E402
import ensenar  # noqa: E402
import luz  # noqa: E402
import selector  # noqa: E402
import numpy as np  # noqa: E402
import tkinter as tk  # noqa: E402

USB = "\\\\?\\usb#vid_1&pid_2#abc"
FISICA, OBS, OTRA = ("Integrated Webcam", USB), ("OBS Virtual Camera", ""), ("USB Camera", USB + "2")


# ---------------------------------------------------------------- names and saved camera
def prueba_lista() -> None:
    falso, camaras._enumerar = camaras._enumerar, ENUMERAR
    t = time.perf_counter()
    lista = camaras.listar()  # the real devices of this PC (names only)
    assert time.perf_counter() - t < 3
    assert [c.indice for c in lista] == list(range(len(lista))) and len({c.nombre for c in lista}) == len(lista)
    assert all(c.nombre for c in lista)
    print("  this PC:", ", ".join(f"{c.indice} {selector.etiqueta(c)}" for c in lista) or "no video devices")

    camaras._enumerar = lambda: []
    assert camaras.listar() == []
    def roto():
        raise OSError("COM")
    camaras._enumerar = roto
    assert [c.nombre for c in camaras.listar()] == ["Camera 1", "Camera 2", "Camera 3", "Camera 4"]
    camaras._enumerar = falso

    lista = camaras.armar([OBS, FISICA, OBS, ("", ""), ("MF virtual", "\\\\?\\swd#vcam#1")])
    assert [c.nombre for c in lista] == ["OBS Virtual Camera", "Integrated Webcam", "OBS Virtual Camera 2",
                                         "Camera 4", "MF virtual"]
    assert [c.fisica for c in lista] == [False, True, False, False, False]
    assert lista[1].huella and USB not in lista[1].huella
    assert selector.etiqueta(camaras.armar([("LSVCam", "")])[0]) == "LSVCam (virtual)"
    print("  list OK (none, unreadable, repeated and empty names)")


def prueba_elegir() -> None:
    a = camaras.armar([FISICA, OBS])
    nombre = lambda r: (r[0].nombre, r[1])  # noqa: E731
    # settings of 0.2.1: only an index
    assert nombre(camaras.elegir(a, "0", "", "")) == (FISICA[0], True)
    assert nombre(camaras.elegir(a, "1", "", "")) == (FISICA[0], True)     # virtual: swapped once
    assert nombre(camaras.elegir(a, "3", "", "")) == (FISICA[0], True)     # not there
    assert nombre(camaras.elegir(camaras.armar([OTRA, FISICA]), "1", "", "")) == (FISICA[0], True)
    assert nombre(camaras.elegir(camaras.armar([OBS]), "0", "", "")) == (OBS[0], False)  # decide later
    # a saved identity wins over the index, wherever the camera moved
    obs = a[1]
    movida = camaras.armar([("Camo", ""), FISICA, OBS])
    assert nombre(camaras.elegir(movida, "1", obs.nombre, obs.huella)) == (OBS[0], False)
    web = a[0]
    assert camaras.elegir(movida, "0", web.nombre, web.huella)[0].indice == 1
    assert camaras.elegir(camaras.armar([OBS, ("Renamed", USB)]), "0", web.nombre, web.huella)[0].indice == 1
    assert camaras.elegir(camaras.armar([OBS, (FISICA[0], USB + "9")]), "0", web.nombre, web.huella)[0].indice == 1
    # unplugged: the first real one, and it is not forgotten
    assert nombre(camaras.elegir(camaras.armar([OBS, OTRA]), "0", web.nombre, web.huella)) == (OTRA[0], False)
    assert camaras.elegir([], "0", "", "") == (None, False)
    assert camaras.elegir(camaras.genericas(), "2", "x", "y")[0].indice == 2

    ruta = Path(os.environ["SEEMYWORDS_DATA"]) / "a.json"
    ruta.write_text('{"camara": "1"}', encoding="utf-8")
    assert ajustes.cargar(ruta)["camara"] == "1" and ajustes.cargar(ruta)["camara_nombre"] == ""
    ajustes.guardar({**ajustes.cargar(ruta), "camara": "6"}, ruta)
    assert ajustes.cargar(ruta)["camara"] == "6"
    ruta.write_text('{"camara": "-1", "camara_nombre": 5}', encoding="utf-8")
    assert ajustes.cargar(ruta)["camara"] == "0" and ajustes.cargar(ruta)["camara_nombre"] == ""
    print("  saved camera OK (0.2.1 settings, moved, unplugged, none)")


# ---------------------------------------------------------------- fake cameras
class Falsa:
    """Stands for cv2.VideoCapture. `modo`: ok, fija, cerrada, sin_cuadro, bloquea, congela, abre_lento."""

    def __init__(self, indice: int) -> None:
        self.indice, self.modo, self.n = indice, MODOS.get(indice, "ok"), 0
        self.libre = threading.Event()  # set by the test: a stuck camera wakes up
        self.soltada = False
        ABIERTAS.append(self)
        if self.modo == "abre_lento":
            self.libre.wait(20)

    def isOpened(self) -> bool:
        return self.modo != "cerrada"

    def read(self):
        self.n += 1
        if self.modo == "sin_cuadro":
            return False, None
        if self.modo == "bloquea" or (self.modo == "congela" and self.n > 3):
            self.libre.wait(20)
        time.sleep(0.02)
        valor = 90 if self.modo == "fija" else 90 + self.n % 3
        return True, np.full((480, 640, 3), valor, np.uint8)

    def release(self) -> None:
        self.soltada = True


MODOS: dict[int, str] = {}
ABIERTAS: list[Falsa] = []
DISPOSITIVOS: list = [FISICA, OBS, OTRA]
capture.open_camera = lambda i, w, h: Falsa(i)
capture.create_holistic = lambda *a, **k: nullcontext()
ENUMERAR = camaras._enumerar
camaras._enumerar = lambda: list(DISPOSITIVOS)


def _procesar(_h, frame, _flags, fps, *_a, **_k):
    return {"frame": frame, "fps": 30.0, "hands": 0, "face": False, "pose": False, "mask": "visible",
            "grab": None, "sub": None}


app.process_and_draw = _procesar
app.SIN_IMAGEN_S = 0.6
luz.FIJA_S = 0.5


def esperar(root: tk.Tk, hasta, seg: float = 6.0) -> bool:
    fin = time.perf_counter() + seg
    while time.perf_counter() < fin:
        root.update()
        if hasta():
            return True
        time.sleep(0.01)
    return False


def rapido(orden) -> None:
    t = time.perf_counter()
    orden()
    assert time.perf_counter() - t < 1.0, "the window was blocked"


def prueba_ventanas() -> None:
    root = tk.Tk()
    fallos: list = []
    root.report_callback_exception = lambda *e: fallos.append(e[1])
    Path(os.environ["SEEMYWORDS_DATA"]).mkdir(exist_ok=True)
    app.datos.AJUSTES.write_text('{"camara": "1", "idioma_ui": "en"}', encoding="utf-8")
    x = app.App(root)
    root.geometry("900x560+0+0")
    assert x.cam.nombre == FISICA[0] and x.aj["camara"] == "0", "the old virtual choice must be swapped"
    assert ajustes.cargar()["camara_nombre"] == FISICA[0]
    modales: list = []
    app.messagebox.showerror = lambda *a, **k: modales.append(a)

    caja = x.caja_camara
    visible = caja.winfo_ismapped
    elegir = lambda s, i: (s.combo.current(i), s.combo.event_generate("<<ComboboxSelected>>"))  # noqa: E731
    lista = lambda s: list(s.combo.cget("values"))  # noqa: E731

    assert lista(x.selector) == [FISICA[0], "USB Camera", OBS[0]], lista(x.selector)  # real ones first
    elegir(x.selector, 2)
    assert x.aj["camara"] == "1" and ajustes.cargar()["camara_nombre"] == OBS[0] and not x.running
    assert app.App.listar_camaras(x) is None and x.cam.nombre == OBS[0]  # a chosen virtual one is kept

    for modo in ("cerrada", "sin_cuadro", "bloquea", "abre_lento", "congela"):
        MODOS.clear()
        MODOS[1] = modo
        rapido(x.start)
        assert esperar(root, visible), modo
        assert x.problema == "sin_imagen" and OBS[0] in caja.texto.cget("text"), modo
        assert x.running == (modo in ("bloquea", "abre_lento", "congela")), modo
        atascada = ABIERTAS[-1]
        rapido(x.reintentar)  # Try again, same camera: still the same answer
        assert esperar(root, visible), modo
        rapido(lambda: elegir(caja.selector, 0))  # another camera, from the box
        assert esperar(root, lambda: x.problema is None and x._photo is not None), modo
        assert not visible() and x.cam.nombre == FISICA[0]
        sesion = x.sesion_id
        atascada.libre.set()  # the old thread wakes up: nothing of it may arrive
        for otra in ABIERTAS:
            otra.libre.set() if otra.indice == 1 else None
        assert esperar(root, lambda: all(c.soltada for c in ABIERTAS if c.indice == 1)), modo
        esperar(root, lambda: False, 0.3)
        assert x.running and x.sesion_id == sesion and x.problema is None and not visible(), modo
        rapido(x.stop)
        x.reset_ui()
        elegir(x.selector, 2)
    assert not modales
    x.push({"error": 1}, x.sesion_id - 1)
    assert x.q.empty()
    print("  main window OK (not opened, read fails, read or opening stuck, freezes; late threads ignored)")

    MODOS.clear()
    MODOS[1] = "fija"
    x.start()
    assert esperar(root, visible) and x.problema == "igual" and x.running
    assert caja.texto.cget("text").endswith(app.tr("w.same"))
    x._set("pos", "arriba")  # subtitles at the top: the box goes down
    assert esperar(root, lambda: caja.winfo_y() > x.video.winfo_y() + x.video.winfo_height() / 2)
    x._set("pos", "abajo")
    x.stop()
    x.reset_ui()
    assert esperar(root, lambda: not visible())
    print("  same picture hint OK")

    # ---------- teach window
    tmp = Path(tempfile.mkdtemp(prefix="smw_camaras_"))
    ensenar.CARPETA_CAPA, ensenar.CARPETA_TOMAS = tmp / "capa", tmp / "tomas"
    toma = (np.zeros((20, 543, 3), np.float32), [i / 20 for i in range(20)])
    for modo in ("cerrada", "sin_cuadro", "bloquea", "congela", "fija"):
        MODOS.clear()
        MODOS[1] = modo
        x.elegir_camara(x.camaras[1])
        x.abrir_ensenar()
        v = x.ventana
        v.var_palabra.set("water")
        v.tomas = [toma, toma]
        v.palabra = "water"
        v.pagina_grabar()  # turns the camera on
        ver = lambda: v.caja_camara is not None and v.caja_camara.winfo_ismapped()  # noqa: E731
        assert esperar(root, ver), modo
        assert not visible(), "the box belongs to the window in use"
        assert OBS[0] in v.caja_camara.texto.cget("text") or modo == "fija"
        if modo != "fija":
            v.pulsar_grabar()
            esperar(root, lambda: False, 0.2)
            assert ver() and len(v.tomas) == 2, modo
        for c in ABIERTAS:
            c.libre.set() if c.indice == 1 else None
        rapido(lambda: elegir(v.caja_camara.selector, 0))
        assert esperar(root, lambda: not ver() and v._foto is not None), modo
        assert len(v.tomas) == 2 and x.running and esperar(root, v.lbl_estado.winfo_ismapped), modo
        rapido(x.cerrar_ensenar)
        assert not x.running
    assert not modales

    # a camera that dies while a take is being recorded: only that take is lost
    MODOS.clear()
    x.abrir_ensenar()
    v = x.ventana
    v.var_palabra.set("water")
    v.tomas, v.palabra = [toma, toma], "water"
    v.pagina_grabar()
    assert esperar(root, lambda: v._foto is not None)
    v.pulsar_grabar()
    ABIERTAS[-1].modo = "bloquea"
    assert esperar(root, lambda: x.problema == "sin_imagen" and not v.toma.ocupada)
    assert len(v.tomas) == 2
    ABIERTAS[-1].libre.set()
    x.cerrar_ensenar()
    shutil.rmtree(tmp, ignore_errors=True)
    print("  teach window OK (same cases, takes kept)")

    # ---------- devices change, or there are none
    elegido = x.cam.nombre
    DISPOSITIVOS[:] = [OBS, ("Camo", ""), FISICA]
    MODOS.clear()
    x.start()
    assert x.cam.nombre == elegido == FISICA[0] and ABIERTAS and x.worker.camera == 2
    x.stop()
    DISPOSITIVOS[:] = []
    antes = len(ABIERTAS)
    x.start()
    assert not x.running and esperar(root, visible) and caja.texto.cget("text").endswith(app.tr("w.nocam"))
    assert lista(x.selector) == [] and x.selector.var.get() == app.tr("cam.none") and len(ABIERTAS) == antes
    DISPOSITIVOS[:] = [FISICA]
    caja.boton.invoke()
    assert esperar(root, lambda: x.running and x._photo is not None and not visible())
    x.on_close()
    assert not fallos, fallos
    print("  devices moved, none, plugged in again OK")


if __name__ == "__main__":
    prueba_lista()
    prueba_elegir()
    prueba_ventanas()
    shutil.rmtree(os.environ["SEEMYWORDS_DATA"], ignore_errors=True)
    print("CAMERA TEST OK")
