"""Test of «Teach a sign» WITHOUT camera: recording rules, window flow, sharing zip and validator.

  python tools/prueba_ensenar.py                              tests
  python tools/prueba_ensenar.py --capturas DIR --script PS1  also saves a picture of every step (EN and ES)
"""
from __future__ import annotations

import os
import tempfile

# never the user's real signs or settings
os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_prueba_data_")

import ai_edge_litert  # noqa: F401  (first, as in app.py)

import argparse
import getpass
import io
import json
import shutil
import subprocess
import sys
import time
import tkinter as tk
import zipfile
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import app  # noqa: E402
import capture  # noqa: E402
import donar  # noqa: E402
import ensenar  # noqa: E402
import exportar  # noqa: E402
import i18n  # noqa: E402
import landmarks as lm  # noqa: E402


def _sin_camara(*_a, **_k):
    raise AssertionError("the test must never open the camera")


capture.open_camera = _sin_camara
FPS = 20.0


# ---------------------------------------------------------------- synthetic signer
def cuadro(x: float | None = 0.36, y: float = 0.55, dos: bool = False) -> np.ndarray:
    """One frame: upper body, 8+ face points and (if x is not None) a hand with its wrist at (x, y)."""
    f = np.full((lm.N_PUNTOS, 3), np.nan, np.float32)
    ang = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    f[lm.FACE, 0], f[lm.FACE, 1], f[lm.FACE, 2] = 0.5 + 0.07 * np.cos(ang), 0.27 + 0.11 * np.sin(ang), 0
    for i, (px, py) in zip(donar.features.CARA_ANCLAS,
                           [(.5, .28), (.5, .37), (.47, .25), (.53, .25), (.47, .32), (.53, .32), (.5, .315), (.5, .33)]):
        f[i] = (px, py, 0)
    pose = {0: (.5, .28), 7: (.57, .26), 8: (.43, .26), 11: (.63, .47), 12: (.37, .47), 13: (.69, .68),
            14: (.31, .68), 15: (.66, .9), 16: (.34, .9), 23: (.59, .97), 24: (.41, .97)}
    if x is not None:
        pose[16] = (x, y)
    for i, (px, py) in pose.items():
        f[lm.POSE.start + i] = (px, py, 0)
    if x is not None:
        mano = np.array([(0, 0)] + [(0.022 * (d - 2), -0.024 * k - 0.012) for d in range(5) for k in range(1, 5)])
        f[lm.RHAND, :2] = mano + (x, y)
        f[lm.RHAND, 2] = 0
        if dos:
            f[lm.LHAND, :2] = mano * (-1, 1) + (1 - x, y)
            f[lm.LHAND, 2] = 0
    return f


def sena(seg: float = 1.5, desfase: float = 0.0) -> list[np.ndarray]:
    n = int(seg * FPS)
    return [cuadro(0.38 + 0.08 * np.sin(desfase + i / 3), 0.55 + 0.05 * np.cos(i / 3)) for i in range(n)]


def grabar(cuadros: list, seg_max: float = 9.0, toma: ensenar.Toma | None = None, t0: float = 100.0):
    """Runs a whole take: countdown with no hands, then `cuadros`, then the last one repeated."""
    toma = toma or ensenar.Toma()
    assert toma.iniciar(t0)
    cuentas, t = [], t0
    while toma.estado == "cuenta":
        cuentas.append(toma.cuenta)
        t += 1 / FPS
        toma.actualizar(cuadro(None), t)
    i, ini = 0, t
    while toma.ocupada and t - ini < seg_max:
        toma.actualizar(cuadros[min(i, len(cuadros) - 1)], t)
        t, i = t + 1 / FPS, i + 1
    return toma, t - ini, sorted(set(cuentas), reverse=True)


def prueba_toma() -> None:
    abajo, nada = cuadro(0.34, 1.05), cuadro(None)
    toma, dur, cuentas = grabar(sena() + [abajo] * 60)
    assert cuentas == [3, 2, 1] and toma.estado == "hecha", (cuentas, toma.estado, toma.motivo)
    assert 1.8 < dur < 2.6 and 25 <= len(toma.seq) <= 40 and toma.seq.shape[1:] == (543, 3), (dur, len(toma.seq))
    assert len(toma.tiempos) == len(toma.seq) and toma.tiempos[0] == 0
    toma, dur, _ = grabar(sena() + [nada] * 60)
    assert toma.estado == "hecha" and dur < 2.6, (toma.estado, dur)
    toma, dur, _ = grabar(sena() + [sena()[-1]] * 60)                 # hands stay up, still
    assert toma.estado == "hecha" and 2.3 < dur < 3.3, (toma.estado, dur)
    toma, dur, _ = grabar([cuadro()] * 200)                           # held sign: until the 5 s limit
    assert toma.estado == "hecha" and 4.8 < dur < 5.3 and len(toma.seq) >= 15, (toma.estado, dur)
    toma, dur, _ = grabar([abajo] * 30 + sena() + [abajo] * 60)       # resting hands before signing
    assert toma.estado == "hecha" and 3.3 < dur < 4.2, (toma.estado, dur)
    toma, dur, _ = grabar([cuadro()] * 40 + sena() + [abajo] * 60)    # waits above the hips, then signs
    assert toma.estado == "hecha" and dur > 3.5, (toma.estado, dur)
    toma, dur, _ = grabar([nada] * 200)
    assert toma.estado == "fallo" and toma.motivo == "sin_manos" and toma.sin_manos and 4.8 < dur < 5.3
    # Stop button
    t = ensenar.Toma()
    t.iniciar(0)
    assert t.detener(1.0) == "lista"                                  # during the countdown
    t, _, _ = grabar(sena(0.2), seg_max=0.2)
    assert t.detener(200) == "fallo" and t.motivo in ("corta", "sin_manos")
    t, _, _ = grabar(sena(2.0), seg_max=1.0)
    assert t.ocupada and t.detener(200) == "hecha"
    t = ensenar.Toma()                                                # camera gives nothing
    t.iniciar(0)
    for i in range(400):
        t.actualizar(None, i / 20)
    assert t.estado == "fallo" and t.motivo == "sin_camara"
    print("  recording rules OK (countdown, hands down / gone / still, 5 s limit, Stop, no hands, no camera)")


# ---------------------------------------------------------------- fakes
class CapaFalsa:
    senas: list[dict] = []
    fallar = False
    raro = False

    def __init__(self, carpeta=None) -> None:
        pass

    def palabras(self):
        return [{k: s[k] for k in ("id", "palabra", "ejemplos", "activa")} for s in self.senas]

    def agregar(self, palabra, seqs, meta=None):
        if CapaFalsa.fallar:
            raise OSError("disk full")
        sid = f"../id {len(self.senas)}"  # hostile on purpose: must never become a path
        self.senas.append({"id": sid, "palabra": palabra, "ejemplos": len(seqs), "activa": True, "meta": meta})
        return sid

    def borrar(self, sid):
        CapaFalsa.senas[:] = [s for s in self.senas if s["id"] != sid]

    def activar(self, sid, si):
        for s in self.senas:
            if s["id"] == sid:
                s["activa"] = si

    def consistencia(self, seqs):
        return [True] * (len(seqs) - 1) + [not CapaFalsa.raro]


class Anfitrion:
    """What the window needs from the app, without a camera."""

    def __init__(self) -> None:
        self.cfg = app.lengua.cargar_config("asl")
        self.running = False
        self.log: list[str] = []

    def start(self):
        self.running = True
        self.log.append("start")

    def stop_por_ensenar(self):
        self.running = False
        self.log.append("stop")

    def probar(self):
        self.log.append("try")

    def capa_cambiada(self):
        self.log.append("reload")

    def tomar_cuadros(self):
        return []

    def ensenar_cerrado(self):
        self.log.append("closed")


class Reloj:
    """Fake clock for the window: nothing depends on how fast this PC is."""

    def __init__(self) -> None:
        self.t = 1000.0

    def perf_counter(self) -> float:
        return self.t


RELOJ = Reloj()


def pasar(v: ensenar.Ventana, cuadros: list, hasta=None) -> bool:
    """Feeds frames at FPS; stops when `hasta()` is true."""
    for f in cuadros:
        if hasta and hasta():
            return True
        RELOJ.t += 1 / FPS
        v.alimentar(f, RELOJ.t)
    return bool(hasta and hasta())


def abajo(seg: float) -> list:
    return [cuadro(None)] * int(seg * FPS)


def empezar_sola(v: ensenar.Ventana) -> None:
    """Hands down until the next take starts recording by itself."""
    assert pasar(v, abajo(3), lambda: v.toma.estado == "grabando"), (v.fase, v.toma.estado)


def una_toma(v: ensenar.Ventana, desfase: float = 0.0) -> None:
    """One good take. Presses Record only if the window is not going on by itself."""
    n, fase = len(v.tomas), v.fase
    if fase:
        empezar_sola(v)
    else:
        v.pulsar_grabar()
        assert v.toma.cuenta == 3
        assert pasar(v, abajo(4), lambda: v.toma.estado == "grabando")
    assert pasar(v, sena(1.5, desfase) + abajo(2), lambda: len(v.tomas) > n or v.pagina != "grabar"), (
        v.pagina, v.fase, v.toma.estado, v.toma.motivo)


def textos(w: tk.Misc) -> str:
    propio = ""
    try:
        propio = str(w.cget("text"))
    except tk.TclError:
        pass
    return " ".join([propio] + [textos(h) for h in w.winfo_children()])


def prueba_ventana(root: tk.Tk, tmp: Path) -> None:
    CapaFalsa.senas.clear()
    ensenar.nueva_capa = lambda: CapaFalsa()
    ensenar.CARPETA_TOMAS, ensenar.SALIDAS = tmp / "tomas", tmp / "salidas"
    abiertas: list[Path] = []
    exportar.abrir_carpeta = abiertas.append
    i18n.set_idioma("en")
    host = Anfitrion()
    ensenar.time = RELOJ
    v = ensenar.Ventana(host, root)
    root.update()
    for vacio in ("", "   ", "_", "\x00\x07"):
        v.var_palabra.set(vacio)
        v.seguir_palabra()
        assert v.pagina == "palabra", repr(vacio)
    for raro, limpio in (("🤟 love", "🤟 love"), ("../x", "../x"), ("_nada", "nada"),
                         ("a\nb\tc", "a b c"), ("x" * 5000, "x" * donar.MAX_PALABRA)):
        v.var_palabra.set(raro)
        v.seguir_palabra()
        assert v.pagina == "grabar" and v.palabra == limpio, (raro[:20], v.palabra)
        v.pagina_palabra()
    assert host.log.count("start") == host.log.count("stop") == 5 and not host.running
    v.var_palabra.set("wat")
    root.update()
    assert "water" in v.lista.get(0, "end"), v.lista.get(0, "end")
    assert "Agua" in ensenar.sugerencias("agu", ensenar.vocabulario_en_es(host.cfg), [])
    v.var_palabra.set("🤟 ../agua")
    v.var_variante.set("with one hand")
    v.seguir_palabra()
    assert host.running
    v.pulsar_grabar(0.0)
    v.pulsar_grabar(1.0)                       # Stop during the countdown
    assert v.pagina == "grabar" and not v.toma.ocupada
    for i in range(5):
        CapaFalsa.raro = i == 1
        una_toma(v, i / 7)
        if i == 1:                             # odd take: stops and asks
            assert v.pagina == "revisar" and "looks different" in textos(v.cuerpo)
            v.pagina_grabar()                  # "Again": the take is dropped
            assert len(v.tomas) == 1 and not v.fase
            una_toma(v, i / 7)
            assert v.pagina == "revisar"
            v.guardar_toma(RELOJ.t)            # "Keep": goes on by itself
        root.update()
        assert v.pagina == "grabar" and len(v.tomas) == i + 1
        assert v.fase == ("completo" if i == 4 else "espera")
        assert bool(v.btn_terminar.winfo_manager()) == (i >= 2), i
    assert not CapaFalsa.senas and not (tmp / "tomas").exists(), "saved before Finish"
    v._pulsar_terminar()                       # a key pressed just as the last take ended: ignored
    assert v.pagina == "grabar"
    pasar(v, abajo(10))
    assert v.fase == "completo" and not v.toma.ocupada
    v._pulsar_terminar()
    assert v.pagina == "listo" and not host.running and "reload" in host.log
    assert CapaFalsa.senas[0]["meta"] == {"variante": "with one hand", "formato": 1}
    guardados = list((tmp / "tomas").iterdir())
    assert len(guardados) == 1 and guardados[0].parent == tmp / "tomas", guardados
    print("  window flow OK (odd words, suggestions, 5 takes, 'looks different', Again, Keep, Finish from 3)")

    # sharing: off until everything is answered
    v.pagina_compartir(v.palabra, v.variante, v.tomas)
    root.update()
    assert v._lienzo.yview()[0] == 0, "consent page must open at the top"
    assert str(v.btn_crear["state"]) == "disabled" and not v.var_edad.get() and not v.var_acepto.get()
    v.crear_archivo()
    assert not (tmp / "salidas").exists()
    v.var_nivel.set("deaf")
    v.var_mano.set("left")
    v.var_edad.set(True)
    v._revisar_permiso()
    assert str(v.btn_crear["state"]) == "disabled"
    v.var_acepto.set(True)
    v._revisar_permiso()
    assert str(v.btn_crear["state"]) == "normal"
    v.crear_archivo()
    zips = list((tmp / "salidas").glob("*.zip"))
    assert v.pagina == "compartido" and len(zips) == 1 == len(abiertas)
    assert v.var_codigo.get() in zips[0].name and "not open yet" in textos(v.cuerpo)
    assert donar.validar(zips[0]) == [], donar.validar(zips[0])
    print("  consent page OK (unticked at first, nothing made without consent, zip valid)")

    # My signs: off, share from disk, delete asks first
    sid = CapaFalsa.senas[0]["id"]
    v.pagina_mis()
    v.activar(sid, False)
    assert CapaFalsa.senas[0]["activa"] is False and "Off" in textos(v.cuerpo)
    v.compartir_guardada(sid, "agua")
    assert v.pagina == "compartir" and len(v._compartir[2]) == 5 and v._compartir[1] == "with one hand"
    v.pagina_mis(confirmar=sid)
    assert "cannot be undone" in textos(v.cuerpo) and CapaFalsa.senas
    v.borrar(sid)
    assert not CapaFalsa.senas and not list((tmp / "tomas").iterdir())
    # save error is shown, takes are kept
    v.otra()
    v.var_palabra.set("tea")
    v.seguir_palabra()
    for _ in range(3):
        una_toma(v)
    CapaFalsa.fallar = True
    v.terminar()
    assert v.pagina == "error" and len(v.tomas) == 3
    CapaFalsa.fallar = False
    v.terminar()
    assert v.pagina == "listo"
    v.probar()
    assert host.log[-2:] == ["closed", "try"] and not v.winfo_exists()
    print("  My signs, save error and 'Try it now' OK")


# ---------------------------------------------------------------- recording by itself
def prueba_parpadeo() -> None:
    """Hand detection that fails for a moment must not cut the sign; a rest must end it."""
    s_ = sena(1.0)
    for hueco in ([cuadro(None)] * 9, [cuadro(0.34, 1.05)] * 5):    # 0.45 s lost, 0.25 s below the hips
        toma, _, _ = grabar(s_ + hueco + s_ + [cuadro(None)] * 40)
        assert toma.estado == "hecha" and len(toma.seq) >= 2 * len(s_), (toma.estado, len(toma.seq))
    for reposo, limite in ((cuadro(0.34, 1.05), ensenar.REPOSO_S), (cuadro(None), ensenar.SIN_MANO_S)):
        toma, dur, _ = grabar(sena(1.5) + [reposo] * 60)
        assert toma.estado == "hecha" and abs(dur - 1.5 - limite) <= 2 / FPS + 1e-6, (dur, limite)
    assert ensenar.REPOSO_S == 0.35 and ensenar.QUIETA_S == 1.2 and ensenar.MAX_S == 5.0
    print("  flicker mid-sign keeps the take; ends 0.35 s after hands are low, 0.6 s after they vanish")


def prueba_sola(root: tk.Tk, tmp: Path) -> None:
    CapaFalsa.senas.clear()
    CapaFalsa.raro = False
    ensenar.CARPETA_TOMAS = tmp / "sola"
    i18n.set_idioma("en")
    host = Anfitrion()
    ensenar.time = RELOJ

    def nueva() -> ensenar.Ventana:
        v = ensenar.Ventana(host, root)
        v.var_palabra.set("water")
        v.seguir_palabra()
        root.update()
        return v

    def tecla(w: tk.Misc, t: str) -> None:
        w.focus_force()
        root.update()
        w.event_generate(t)
        root.update()

    # five takes with one click
    v = nueva()
    pulsaciones = [v.btn_grabar.invoke()]
    assert v.toma.cuenta == 3
    pasar(v, abajo(4), lambda: v.toma.estado == "grabando")
    pasar(v, sena() + abajo(2), lambda: len(v.tomas) == 1)
    assert v.fase == "espera" and "Take 1 of 5 done" in textos(v.cuerpo) and "Lower your hands" in textos(v.cuerpo)
    assert v.lienzo_rep.winfo_manager() and "repeticion" in v._tareas and v.btn_repetir.winfo_manager()
    assert "Pause" in v.btn_grabar.cget("text")
    pasar(v, [cuadro(None)] * int(0.4 * FPS))
    assert v.fase == "espera"                                    # not yet 0.5 s
    pasar(v, abajo(1), lambda: v.toma.estado == "cuenta")
    assert v.toma.cuenta == 1 and v.lienzo_rep.winfo_manager() and "Take 1 of 5 done" in textos(v.cuerpo)
    pasar(v, abajo(2), lambda: v.toma.estado == "grabando")
    assert not v.lienzo_rep.winfo_manager() and "repeticion" not in v._tareas  # the camera is back
    pasar(v, sena() + abajo(2), lambda: len(v.tomas) == 2)
    for i in range(3):
        una_toma(v, i / 7)
    assert v.fase == "completo" and len(v.tomas) == 5 and len(pulsaciones) == 1 and not v.toma.ocupada
    v.pagina_palabra()                                            # Back, then Next: nothing is lost
    v.seguir_palabra()
    assert v.fase == "completo" and len(v.tomas) == 5
    v.cerrar()

    # pause, with the space bar and the button; a take in progress is dropped
    v = nueva()
    una_toma(v)
    tecla(v.btn_grabar, "<space>")
    assert v.fase == "pausa" and "Paused" in textos(v.cuerpo) and "Continue" in v.btn_grabar.cget("text")
    pasar(v, abajo(12))
    assert v.fase == "pausa" and not v.toma.ocupada and len(v.tomas) == 1
    tecla(v.video, "<space>")                                     # space anywhere else: same button
    assert v.fase == "espera"
    empezar_sola(v)
    pasar(v, sena(0.5))
    v.btn_grabar.invoke()
    assert v.fase == "pausa" and not v.toma.ocupada and len(v.tomas) == 1
    v.btn_grabar.invoke()
    una_toma(v)
    assert len(v.tomas) == 2

    # repeat the last one: only the last take goes, only once
    primera = v.tomas[0]
    v.btn_repetir.invoke()
    v.repetir()
    assert len(v.tomas) == 1 and v.tomas[0] is primera and v.fase == "espera"
    assert str(v.btn_repetir["state"]) == "disabled" and not v.lienzo_rep.winfo_manager()
    una_toma(v)
    assert len(v.tomas) == 2 and str(v.btn_repetir["state"]) == "normal"
    empezar_sola(v)
    v.repetir()                                                   # not while recording
    assert len(v.tomas) == 2 and str(v.btn_repetir["state"]) == "disabled"
    v.cerrar()

    # a bad take stops and waits
    for malo, motivo in ((abajo(7), "e2.fail.sin_manos"), ([cuadro()] * 6 + abajo(2), "e2.fail.corta")):
        v = nueva()
        una_toma(v)
        empezar_sola(v)
        pasar(v, malo, lambda: not v.fase)
        assert not v.fase and not v.toma.ocupada and len(v.tomas) == 1
        assert i18n.tr(motivo) in textos(v.cuerpo), (motivo, v.toma.motivo)
        assert "Record" in v.btn_grabar.cget("text")
        pasar(v, abajo(5))
        assert not v.toma.ocupada
        una_toma(v)                                               # Record again, then it goes on
        assert v.fase == "espera" and len(v.tomas) == 2
        v.cerrar()

    # hands never come down
    v = nueva()
    una_toma(v)
    pasar(v, [cuadro()] * int(5.9 * FPS))
    assert v.fase == "espera"
    pasar(v, [cuadro()] * int(0.3 * FPS))
    assert not v.fase and i18n.tr("e2.hands_up") in textos(v.cuerpo)
    pasar(v, abajo(5))
    assert not v.toma.ocupada and len(v.tomas) == 1
    v.cerrar()

    # the camera stops: waiting, paused and in the middle of a take
    for estado in ("espera", "cuenta", "grabando", "pausa"):
        v = nueva()
        una_toma(v)
        if estado == "cuenta":
            pasar(v, abajo(2), lambda: v.toma.estado == "cuenta")
        elif estado == "grabando":
            empezar_sola(v)
        elif estado == "pausa":
            v.pausar()
        host.running = False
        v.alimentar(None, RELOJ.t)
        assert not v.fase and not v.toma.ocupada and len(v.tomas) == 1, estado
        assert i18n.tr("e2.camera_off") in textos(v.cuerpo)
        v.pulsar_grabar()
        assert host.running and v.toma.cuenta == 3
        v.cerrar()

    # closing the window while it goes by itself: no timer is left behind
    for estado in ("espera", "cuenta", "grabando", "completo"):
        antes = set(root.tk.splitlist(root.tk.call("after", "info")))
        v = nueva()
        una_toma(v)
        if estado == "cuenta":
            pasar(v, abajo(2), lambda: v.toma.estado == "cuenta")
        elif estado == "grabando":
            empezar_sola(v)
        elif estado == "completo":
            for _ in range(4):
                una_toma(v)
        v.cerrar()
        assert not host.running and not v._tareas and not v.toma.ocupada, estado
        for _ in range(5):
            root.update()
            time.sleep(0.05)
        assert not set(root.tk.splitlist(root.tk.call("after", "info"))) - antes, estado
    assert not CapaFalsa.senas and not (tmp / "sola").exists()

    # keyboard only: Enter presses the button once (the app also binds Enter on every button)
    root.bind_class("TButton", "<Return>", lambda e: e.widget.invoke())
    v = nueva()
    tecla(v.btn_grabar, "<Return>")
    assert v.toma.estado == "cuenta"
    v.cerrar()
    root.unbind_class("TButton", "<Return>")
    ensenar.time = time
    print("  by itself OK (5 takes from one click, pause, repeat last, bad take stops, hands up, camera off,"
          " close, keyboard)")


# ---------------------------------------------------------------- zip and validator
def _npy(a: np.ndarray, pickle: bool = False) -> bytes:
    b = io.BytesIO()
    np.save(b, a, allow_pickle=pickle)
    return b.getvalue()


class _Explota:
    def __reduce__(self):
        return (os.mkdir, (str(Path(tempfile.gettempdir()) / "smw_pickle_ran"),))


def prueba_zip(tmp: Path) -> None:
    out = tmp / "zips"
    seq = np.stack(sena())
    tomas = [(seq, [i / FPS for i in range(len(seq))]), (seq, None), (seq, [0.0])]
    ok = dict(nivel="learner", mano="right", consentimiento=True, mayor_18=True, lengua_senas="ASL",
              region="Peru", variante="two\nhands")
    for mal in (dict(consentimiento=False), dict(mayor_18=False), dict(nivel="-"), dict(mano="")):
        try:
            donar.crear_contribucion(tomas, "agua", out, **{**ok, **mal})
            raise AssertionError(f"accepted {mal}")
        except ValueError:
            pass
    for palabra, n in (("", 3), ("agua", 2), ("agua", 21)):
        try:
            donar.crear_contribucion((tomas * 7)[:n], palabra, out, **ok)
            raise AssertionError((palabra, n))
        except ValueError:
            pass
    ruta, codigo = donar.crear_contribucion(tomas, "../x 🤟", out, **ok)
    assert ruta.parent == out and ruta.name == f"seemywords_{codigo}.zip" and donar.validar(ruta) == []
    assert donar.crear_contribucion(tomas, "a", out, **ok)[1] != codigo
    with zipfile.ZipFile(ruta) as z:
        assert z.namelist() == ["contribution.json", "takes/take_01.npy", "takes/take_02.npy", "takes/take_03.npy"]
        assert all(i.date_time[3:] == (0, 0, 0) for i in z.infolist()), "exact time leaked"
        meta = json.loads(z.read("contribution.json"))
        a = np.load(io.BytesIO(z.read("takes/take_01.npy")), allow_pickle=False)
    assert a.dtype == np.float32 and a.shape == seq.shape
    cara = np.flatnonzero(np.isfinite(a[0, lm.FACE, 0]))
    assert sorted(cara) == sorted(donar.features.CARA_ANCLAS), "face not stripped"
    assert meta["word"] == "../x 🤟" and meta["variant_note"] == "two hands" and meta["consent"] is True
    assert meta["licence"] == "CC BY 4.0" and len(meta["date"]) == 10 and meta["fps"][0] == 20.0
    assert meta["fps"][1:] == [None, None]
    crudo = json.dumps(meta)
    for dato in (getpass.getuser(), str(RAIZ), os.environ.get("COMPUTERNAME", "?"), "Users"):
        assert dato.lower() not in crudo.lower(), dato
    print("  zip OK (consent needed, date only, 8 face points, no paths or user/PC names)")

    buenos = {"contribution.json": json.dumps(meta).encode(),
              **{f"takes/take_{i:02d}.npy": _npy(a) for i in (1, 2, 3)}}

    def hacer(entradas: list, compresion=zipfile.ZIP_DEFLATED) -> list[str]:
        r = tmp / "mal.zip"
        with zipfile.ZipFile(r, "w", compresion) as z:
            for n, d in entradas:
                z.writestr(n, d)
        return donar.validar(r)

    def con(**cambios) -> list[str]:
        return hacer(list({**buenos, **{k.replace("__", "/") + ".npy": v for k, v in cambios.items()}}.items()))

    def con_meta(**cambios) -> list[str]:
        return hacer(list({**buenos, "contribution.json": json.dumps({**meta, **cambios}).encode()}.items()))

    assert hacer(list(buenos.items())) == []
    lista = list(buenos.items())
    inf, lejos = a.copy(), a.copy()
    inf[0, lm.RHAND.start, 0], lejos[0, lm.RHAND.start, 0] = np.inf, 1e9
    cabecera = io.BytesIO()
    np.lib.format.write_array_header_1_0(cabecera, {"descr": "<f4", "fortran_order": False, "shape": (10**9, 543, 3)})
    malos = {
        "path traversal": hacer(lista + [("../../evil.npy", b"x")]),
        "absolute path": hacer(lista + [("C:/evil.npy", b"x")]),
        "backslash": hacer(lista + [("takes\\..\\evil.npy", b"x")]),
        "extra file": hacer(lista + [("run.bat", b"echo")]),
        "duplicate": hacer(lista + [("takes/take_01.npy", _npy(a))]),
        "bomb": con(takes__take_01=_npy(np.zeros((300, 543, 3), np.float32))),
        "too big": hacer(lista + [("takes/take_04.npy", b"0" * 3_000_000)]),
        "many files": hacer(lista + [(f"takes/take_{i:02d}.npy", _npy(a)) for i in range(4, 40)]),
        "two takes": hacer(lista[:3]),
        "no json": hacer(lista[1:]),
        "pickle": con(takes__take_01=_npy(np.array([_Explota()], dtype=object), pickle=True)),
        "float64": con(takes__take_01=_npy(a.astype(np.float64))),
        "shape": con(takes__take_01=_npy(a[:, :10])),
        "huge header": con(takes__take_01=cabecera.getvalue()),
        "truncated": con(takes__take_01=_npy(a)[:-8]),
        "garbage npy": con(takes__take_01=b"not numpy"),
        "inf": con(takes__take_01=_npy(inf)),
        "range": con(takes__take_01=_npy(lejos)),
        "all nan": con(takes__take_01=_npy(np.full_like(a, np.nan))),
        "full face": con(takes__take_01=_npy(seq.astype(np.float32))),
        "consent false": con_meta(consent=False),
        "consent text": con_meta(consent="true"),
        "under 18": con_meta(age_18_or_older=False),
        "extra field": con_meta(email="x"),
        "bad level": con_meta(level=["deaf"]),
        "long word": con_meta(word="x" * 500),
        "bad code": con_meta(code="../x"),
        "bad counts": con_meta(counts={"takes": 9, "frames": []}),
        "json list": hacer(list({**buenos, "contribution.json": b"[1]"}.items())),
        "json deep": hacer(list({**buenos, "contribution.json": b"[" * 90000}.items())),
        "bzip2": hacer(lista, zipfile.ZIP_BZIP2),
    }
    for nombre, errores in malos.items():
        assert errores and all(isinstance(e, str) for e in errores), f"accepted: {nombre}"
    assert not (Path(tempfile.gettempdir()) / "smw_pickle_ran").exists(), "pickle was executed"
    (tmp / "no.zip").write_bytes(b"hello")
    cortado = ruta.read_bytes()
    (tmp / "cortado.zip").write_bytes(cortado[: len(cortado) // 2])
    assert donar.validar(tmp / "no.zip") and donar.validar(tmp / "cortado.zip") and donar.validar(tmp / "nada.zip")
    print(f"  validator OK ({len(malos) + 3} hostile zips rejected, pickle never ran)")


# ---------------------------------------------------------------- real layer (only if it exists)
def prueba_capa_real(capa_real, tmp: Path) -> None:
    ensenar.CARPETA_CAPA = tmp / "capa_real"
    capa = capa_real()
    if capa is None:
        print("  personal.CapaPersonal: NOT AVAILABLE, not tested with the real one")
        return
    seqs = [np.stack(sena(1.5, i / 9)) for i in range(3)]
    assert len(capa.consistencia(seqs)) == 3
    sid = capa.agregar("../prueba 🤟", seqs, meta={"variante": "x"})
    assert any(p["id"] == sid and p["activa"] for p in capa_real().palabras())
    capa.activar(sid, False)
    capa.borrar(sid)
    assert not any(p["id"] == sid for p in capa_real().palabras())
    print("  personal.CapaPersonal (real) OK: consistencia, agregar, palabras, activar, borrar")


# ---------------------------------------------------------------- pictures
def fotos(destino: Path, script: Path, tmp: Path) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    CapaFalsa.senas[:] = [
        {"id": "a", "palabra": "agua", "ejemplos": 5, "activa": True},
        {"id": "b", "palabra": "🤟 my family", "ejemplos": 3, "activa": False}]
    ensenar.nueva_capa = lambda: CapaFalsa()
    ensenar.CARPETA_TOMAS, ensenar.SALIDAS = tmp / "fotos_tomas", tmp / "fotos_salidas"
    exportar.abrir_carpeta = lambda _r: None
    tomas = [(np.stack(sena()), [i / FPS for i in range(len(sena()))])] * 3
    ensenar.Almacen().guardar("a", tomas, "")
    persona = np.full((480, 640, 3), 45, np.uint8)
    import cv2
    cv2.circle(persona, (320, 140), 60, (120, 140, 170), -1)
    cv2.rectangle(persona, (200, 230), (440, 480), (110, 90, 60), -1)

    class Falso:  # stands for the camera thread
        stop_event = type("E", (), {"set": lambda self: None})()
        refine = True

        def join(self, timeout=None):
            pass

    root = tk.Tk()
    app.ajustes.cargar = lambda *_: dict(app.ajustes.POR_DEFECTO)
    a = app.App(root, guardar_ajustes=False)
    a.start = lambda: setattr(a, "worker", Falso())

    def foto(nombre: str, ventana: tk.Misc) -> None:
        for _ in range(12):
            root.update()
            time.sleep(0.03)
        ruta = destino / f"{nombre}.png"
        p = subprocess.Popen(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script),
                              "-ProcId", str(os.getpid()), "-Salida", str(ruta)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        limite = time.time() + 40
        while p.poll() is None and time.time() < limite:
            root.update()  # PrintWindow needs this window to keep answering
            time.sleep(0.02)
        print("   ", ruta.name, "ok" if ruta.exists() else "FAILED")

    for idi in ("en", "es"):
        a.cambiar_ui(idi)
        root.after(20, lambda: None)
        for _ in range(10):
            root.update()
            time.sleep(0.02)
        root.deiconify()
        root.geometry("1100x700+0+0")
        foto(f"{idi}_0_main", root)
        root.withdraw()
        a.abrir_ensenar()
        v = a.ventana
        v.var_palabra.set("wat" if idi == "en" else "agu")
        foto(f"{idi}_1_word", v)
        v.var_palabra.set("water" if idi == "en" else "agua")
        v.seguir_palabra()
        v.mostrar(persona)
        foto(f"{idi}_2_record", v)
        v.pulsar_grabar()
        t = time.perf_counter()
        v.alimentar(cuadro(None), t + 1.2)
        v.mostrar(persona)
        v.toma.sin_manos = True
        v.lbl_aviso.configure(text="⚠ " + i18n.tr("e2.fail.sin_manos"))
        foto(f"{idi}_2b_countdown", v)
        v.toma.cancelar()
        v.pagina_grabar("⚠ " + i18n.tr("e2.fail.sin_manos"))
        v.tomas = list(tomas)
        v.pendiente = tomas[0]
        CapaFalsa.raro = True
        v.pagina_revisar()
        foto(f"{idi}_2c_review", v)
        v.pagina_listo()
        foto(f"{idi}_3_done", v)
        v.pagina_compartir(v.palabra, "", tomas)
        foto(f"{idi}_4_consent_top", v)
        v._lienzo.yview_moveto(1.0)
        foto(f"{idi}_4b_consent_bottom", v)
        v.var_nivel.set("deaf")
        v.var_mano.set("right")
        v.var_edad.set(True)
        v.var_acepto.set(True)
        v.crear_archivo()
        foto(f"{idi}_5_shared", v)
        v.pagina_mis()
        foto(f"{idi}_6_mysigns", v)
        v.pagina_mis(confirmar="a")
        foto(f"{idi}_6b_delete", v)
        a.cerrar_ensenar()
    a.on_close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capturas", type=Path)
    ap.add_argument("--script", type=Path, help="PrintWindow helper (.ps1)")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tmp = Path(tempfile.mkdtemp(prefix="smw_ensenar_"))
    capa_real = ensenar.nueva_capa
    try:
        prueba_toma()
        prueba_parpadeo()
        root = tk.Tk()
        root.withdraw()
        fallos: list = []
        root.report_callback_exception = lambda *e: fallos.append(e[1])
        prueba_ventana(root, tmp)
        prueba_sola(root, tmp)
        ensenar.time = time
        root.destroy()
        assert not fallos, fallos
        prueba_zip(tmp)
        prueba_capa_real(capa_real, tmp)
        if args.capturas and args.script:
            fotos(args.capturas, args.script, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(os.environ["SEEMYWORDS_DATA"], ignore_errors=True)
    print("TEACH A SIGN TEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
