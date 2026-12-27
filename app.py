"""Interfaz sencilla (Tkinter): cámara + MediaPipe Holistic + subtítulos en vivo. Todo local."""
from __future__ import annotations

# the self test must never read or write the user's signs and settings
import os
import sys

if __name__ == "__main__" and "--selftest" in sys.argv:
    import atexit
    import shutil
    import tempfile

    os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_selftest_data_")
    atexit.register(shutil.rmtree, os.environ["SEEMYWORDS_DATA"], True)

# IMPORTANTE: LiteRT va primero que cualquier otra librería (pandas/pyarrow lo rompen si llegan antes).
# Optional: only the old TFLite model needs it, the installer does not ship it.
try:
    import ai_edge_litert  # noqa: F401  isort:skip
except ImportError:
    pass

import argparse
import queue
import shutil
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

import ajustes
import camaras
import capture
import datos
import ensenar
import exportar
import i18n
import landmarks
import lengua
import lento
import luz
import privacidad
import prueba_usuario
import record_dataset
import rendimiento
import frases
import reconocedor
import segmentador
import selector
import subtitulos
import tema
from i18n import tr
from version import VERSION

RAIZ = Path(__file__).resolve().parent
SALIDAS = datos.salidas(RAIZ)
ANCHO, ALTO = 640, 480  # a 480p la webcam da ~30 fps (a 720p ~10)
SIN_IMAGEN_S = 6.0  # no frame for this long: say so

QUALITY = {"rapida": 0, "normal": 1, "alta": 2}
# ritmo de señas -> (cuadros quieta, cuadros sin manos) del Segmentador
RITMOS = {0: (15, 12), 1: (10, 8), 2: (6, 5)}
NOMBRES_UI = {"Español": "es", "English": "en"}


class Vivo:
    """Subtítulos en vivo: Segmentador + Reconocedor + GestorSubtitulos (se crea y usa en el hilo de la cámara)."""

    def __init__(self, cfg: dict, ritmo: int = 1, version_capa: int = 0) -> None:
        self.cfg = cfg
        self.rec = reconocedor.Reconocedor(cfg)  # puede lanzar ModeloNoEncontrado / ValueError
        self._version_capa: int | None = None
        self.recargar_personal(version_capa)
        self.gestor = subtitulos.GestorSubtitulos(cfg)
        self.ultima: tuple[str, float] | None = None  # último top-1 (seña, prob)
        self.sin_palabra = False   # the last sign was seen, but the model gave no word
        self._ritmo: int | None = None
        self.seg = segmentador.Segmentador()
        self.aplicar_ritmo(ritmo)

    def recargar_personal(self, version: int) -> None:
        """(Re)loads the taught signs. Only the camera thread touches `rec.personal`."""
        if version != self._version_capa:
            self._version_capa = version
            self.rec.personal = ensenar.nueva_capa()

    def aplicar_ritmo(self, ritmo: int) -> None:
        """Cambia la pausa entre señas reconstruyendo el Segmentador (sin cortar una seña en curso)."""
        if ritmo == self._ritmo or ritmo not in RITMOS or self.seg.capturando:
            return
        q, a = RITMOS[ritmo]
        self.seg = segmentador.Segmentador(quieta_frames=q, ausente_frames=a)
        self._ritmo = ritmo

    def alimentar(self, results: Any, t: float, ajustes_: tuple[float, str, bool],
                  prueba: Any = None) -> None:
        """Un cuadro: `results` crudos de Holistic (antes de máscara y dibujo)."""
        umbral, idioma, solo10 = ajustes_
        self.gestor.umbral, self.gestor.idioma = umbral, idioma
        arr = landmarks.results_to_array(results)
        self.gestor.actualizar_manos(landmarks.hay_mano(arr), t)
        for tramo, t0, t1 in self.seg.empujar(arr, t):
            top = self.rec.predecir(tramo, solo=set(self.cfg["signs"]) if solo10 else None)
            self.sin_palabra = not top
            if top:
                self.ultima = top[0]
                if self.gestor.agregar(top[0][0], top[0][1], t0, t1) and prueba is not None:
                    prueba.nueva_palabra(t, top[0][0], top[0][1], top[:3])

    def texto(self, t: float) -> str:
        return self.gestor.texto(t)

    def formar_frases(self, activo: bool) -> None:
        """Interruptor «Formar frases» (solo tiene efecto si el vocabulario trae frases)."""
        self.gestor.formar = bool(activo) and self.gestor.formador is not None

    def dibujar_sub(self, view: np.ndarray, texto: str, aspecto: dict | None = None,
                    pequeno: str | None = None) -> None:
        subtitulos.dibujar_subtitulo(view, texto, None, pequeno=pequeno or None, **(aspecto or {}))

    def dibujar_extras(self, view: np.ndarray, candidato: bool, aspecto: dict | None = None) -> None:
        """Candidato (depuración) y punto rojo mientras se captura una seña. Nunca se graba en el video."""
        if candidato and (self.ultima or self.sin_palabra):
            if self.sin_palabra:
                cand = tr("s.cand_none")
            else:
                pasa = self.ultima[1] >= self.gestor.umbral
                cand = tr("s.cand_ok" if pasa else "s.cand_low", p=100 * self.ultima[1], u=100 * self.gestor.umbral,
                          w=lengua.etiqueta(self.cfg, self.ultima[0], i18n.idioma()))
            subtitulos.dibujar_subtitulo(view, "", cand, pos=(aspecto or {}).get("pos", "abajo"))
        if self.seg.capturando:
            cv2.circle(view, (view.shape[1] - 22, 22), 9, (0, 0, 255), -1, cv2.LINE_AA)

    def dibujar(self, view: np.ndarray, t: float, candidato: bool, aspecto: dict | None = None) -> None:
        """Subtítulo + extras (imagen ya espejada)."""
        self.dibujar_sub(view, self.texto(t), aspecto, self.gestor.texto_pequeno(t))
        self.dibujar_extras(view, candidato, aspecto)

    def info(self) -> dict[str, Any]:
        u = self.ultima
        return {"cap": self.seg.capturando,
                "ultima": (lengua.etiqueta(self.cfg, u[0], i18n.idioma()), u[1]) if u else None}


class Worker(threading.Thread):
    """Hilo que lee la cámara, corre Holistic y deja el último frame en una cola."""

    def __init__(self, app: "App", camera: int, complexity: int, refine: bool = False,
                 sesion_id: int = 0, anterior: "Worker | None" = None) -> None:
        super().__init__(daemon=True)
        self.app, self.camera, self.complexity, self.refine = app, camera, complexity, refine
        self.sesion_id, self.anterior = sesion_id, anterior
        self.stop_event = threading.Event()

    def _push(self, item: dict[str, Any]) -> None:
        self.app.push(item, self.sesion_id)

    def run(self) -> None:
        try:
            self._camara()
        except Exception as exc:  # a dead thread must not leave "Opening camera" for ever
            print("Camera thread failed:", exc)
            self._push({"error": self.camera})

    def _camara(self) -> None:
        if self.anterior is not None:
            self.anterior.join(3)  # it has to free this camera first (waits here, not in the window)
            self.anterior = None
        if self.stop_event.is_set():
            return
        cap = capture.open_camera(self.camera, ANCHO, ALTO)
        try:
            if not cap.isOpened():
                self._push({"error": self.camera})
                return
            fps = capture.FPSCounter()
            aviso_luz = luz.AvisoLuz()
            aviso_lento = lento.AvisoLento()
            aviso_fijo = luz.AvisoFijo()
            cubrir = None  # se crea aquí (hilo propio): el contexto OpenGL es del hilo
            vivo: Vivo | None = None  # subtítulos en vivo (también en este hilo)
            with capture.create_holistic(self.complexity, refine_face=self.refine) as holistic:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if self.stop_event.is_set():  # read() may return long after we were abandoned
                        return
                    if not ok:
                        self._push({"error": self.camera})
                        return
                    igual = aviso_fijo.actualizar(frame, time.perf_counter())
                    oscuro = aviso_luz.actualizar(frame, time.perf_counter())  # raw frame, before drawing
                    ocultar = self.app.hide_face
                    if ocultar and cubrir is None:
                        try:
                            cubrir = privacidad.CubrirRostro(frame.shape[1], frame.shape[0])
                        except Exception as exc:  # sin máscara no se muestra nada
                            self._push({"mask_error": str(exc)})
                            return
                    if self.app.subs_on and vivo is None:
                        try:
                            vivo = Vivo(self.app.cfg, self.app.aj["ritmo"], self.app.version_capa)
                        except Exception as exc:  # falta el modelo, etc.
                            self.app.subs_on = False
                            self._push({"modelo_error": str(exc)})
                            continue
                    elif not self.app.subs_on:
                        vivo = None
                    if vivo is not None:
                        vivo.recargar_personal(self.app.version_capa)  # after teaching or deleting
                    ensenando = self.app.ensenando  # while teaching: no subtitles, keep the landmarks
                    item = process_and_draw(holistic, frame, self.app.flags(), fps.tick(),
                                            cubrir if ocultar else None, None,
                                            None if ensenando else vivo, self.app.ajustes_subs(),
                                            {**self.app.opciones(), "oscuro": oscuro})
                    # a flag only: the window shows it, it never goes into the picture or the files
                    item["lento"] = aviso_lento.actualizar(item["fps"], time.perf_counter(), oscuro)
                    item["oscuro"] = oscuro
                    item["igual"] = igual
                    self._push(item)
        finally:
            cap.release()


def process_and_draw(holistic: Any, frame: np.ndarray, flags: tuple[bool, bool, bool],
                     fps: float, cubrir: Any = None, grabador: Any = None,
                     vivo: Vivo | None = None, ajustes_: tuple = (0.55, "es", False, False),
                     opciones: dict | None = None) -> dict[str, Any]:
    """Procesa un frame BGR, dibuja puntos y devuelve imagen espejada + estadísticas.
    Con `cubrir` (CubrirRostro) la máscara se aplica antes de dibujar y la cara nunca se pinta.
    Con `grabador` (Grabador) los landmarks se toman de `results` ANTES de tapar/dibujar nada.
    Con `vivo` (Vivo) igual: se alimenta antes de la máscara y el subtítulo se dibuja tras el espejo.
    `opciones` (todas opcionales): aspecto {tam,pos,contraste}, ritmo, sesion (exportar.Sesion), quemar,
    obs_escritor + obs_on (exportar.EscritorTexto), prueba (PruebaUsuario)."""
    op = opciones or {}
    results = capture.process_frame(holistic, frame)
    t_ahora = time.perf_counter()
    if op.get("captura") is not None:  # teach screen: landmarks only, before mask and drawing
        op["captura"](landmarks.results_to_array(results), t_ahora)
    if vivo is not None:
        vivo.aplicar_ritmo(op.get("ritmo", 1))
        vivo.formar_frases(op.get("formar", True))
        vivo.alimentar(results, t_ahora, ajustes_[:3], op.get("prueba"))
    info = grabador.actualizar(results, time.perf_counter()) if grabador is not None else None
    hands, face, pose = flags
    mask_state = "visible"
    if cubrir is not None:
        try:
            frame = cubrir.aplicar(frame, results)
            mask_state = cubrir.estado
        except Exception:  # último recurso: nunca mostrar la cara
            frame = np.zeros_like(frame)
            mask_state = "pixelado"
        face = False
    capture.draw_landmarks(frame, results, show_face=face, show_pose=pose, show_hands=hands)
    n_hands = int(results.left_hand_landmarks is not None) + int(results.right_hand_landmarks is not None)
    view = cv2.flip(frame, 1)
    if info is not None:
        record_dataset.dibujar_overlay(view, info)  # después del espejo: el texto no sale invertido
    sub = None
    if vivo is not None:
        asp = op.get("aspecto") or {}
        texto = vivo.texto(t_ahora)
        ses = op.get("sesion")
        grabando = ses is not None and ses.activa
        limpio = view.copy() if (grabando and not op.get("quemar", True)) else None
        vivo.dibujar_sub(view, texto, asp, vivo.gestor.texto_pequeno(t_ahora))  # tras el espejo y la máscara
        if grabando:  # lo que ve el público: con o sin subtítulos quemados
            ses.cuadro(t_ahora, limpio if limpio is not None else view, texto)
        obs = op.get("obs_escritor")
        if obs is not None:
            if op.get("obs_on"):
                obs.escribir(texto)
            elif obs.ultimo:
                obs.limpiar()
        # lo que sigue es solo para quien opera la app: no entra en el video grabado
        vivo.dibujar_extras(view, bool(ajustes_[3]) if len(ajustes_) > 3 else False, asp)
        pr = op.get("prueba")
        if pr is not None and pr.pendiente:
            subtitulos.dibujar_aviso(view, tr("t.prompt"), 0.78 if asp.get("pos") == "arriba" else 0.10)
        if grabando:
            cv2.circle(view, (view.shape[1] - 100, 22), 7, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(view, "REC", (view.shape[1] - 86, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2, cv2.LINE_AA)
        sub = vivo.info()
    if op.get("oscuro"):  # only for the person using the app: drawn after the recorded frame is saved
        arriba = (op.get("aspecto") or {}).get("pos") == "arriba"
        subtitulos.dibujar_aviso(view, tr("w.dark"), 0.82 if arriba else 0.10)
    return {"frame": view, "fps": fps, "hands": n_hands, "grab": info, "sub": sub,
            "face": results.face_landmarks is not None, "pose": results.pose_landmarks is not None,
            "mask": mask_state}


class App:
    def __init__(self, root: tk.Tk, guardar_ajustes: bool = True) -> None:
        self.root = root
        self.q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self.worker: Worker | None = None
        self.sesion_id = 0       # changes at every start and stop: older threads are ignored
        self._hilos: dict[int, Worker] = {}  # last thread of each camera
        self._ultimo_cuadro: float | None = None
        self.problema: str | None = None  # "sin_imagen" | "igual" | "ninguna"
        self.aj: dict[str, Any] = ajustes.cargar()   # fuente de verdad de lo que ve el panel
        if self.aj["vocab"] not in dict(lengua.vocabularios()):
            self.aj["vocab"] = "asl"
        self.cfg = lengua.cargar_config(self.aj["vocab"])
        umbral_nuevo = ajustes.ajustar_umbral(self.aj, self.cfg)  # once per new model
        self.aj.update(hands=True, face=True, pose=True)
        self.guardar_ajustes = guardar_ajustes
        self._guardado: dict | None = None
        i18n.set_idioma(self.aj["idioma_ui"])
        self.camaras: list[camaras.Camara] = []
        self.cam: camaras.Camara | None = None
        self.listar_camaras()
        self.show_hands = self.show_face = self.show_pose = True  # leídos desde el hilo
        self.hide_face = bool(self.aj["mascara"])  # máscara (leído desde el hilo)
        self.subs_on = False  # subtítulos en vivo (leído desde el hilo)
        self._oscuro = False
        self._photo: ImageTk.PhotoImage | None = None  # referencia para que no lo borre el GC
        # teach screen
        self.ventana: ensenar.Ventana | None = None
        self.ensenando = False   # read by the camera thread
        self.cuadros: queue.SimpleQueue = queue.SimpleQueue()  # (landmarks, t) from the camera thread
        self.version_capa = 0    # bumped when the taught signs change
        self.sesion = exportar.Sesion(SALIDAS)
        self.obs = exportar.EscritorTexto(SALIDAS / "obs_subtitulo.txt")
        self.prueba: prueba_usuario.PruebaUsuario | None = None
        self._build_ui()
        if umbral_nuevo or self.aj["camara_nombre"]:
            self._guardar()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        # atajos del modo prueba (solo actúan con la prueba activa)
        self.root.bind("<Return>", lambda _e: self._tecla("correct"))
        self.root.bind("<BackSpace>", lambda _e: self._tecla("wrong"))
        self.root.bind("<space>", lambda _e: self._espacio())
        self.root.bind_class("TButton", "<Return>", lambda e: e.widget.invoke())  # keyboard
        self.root.bind_all("<MouseWheel>", self._rueda)
        self.root.bind("<FocusIn>", lambda e: tema.ver_foco(self._canvas, self._side, e.widget))
        self.root.after(15, self.poll)

    # ---------- ajustes ----------
    def _set(self, clave: str, valor: Any) -> None:
        self.aj[clave] = valor
        self._guardar()

    def _guardar(self) -> None:
        if not self.guardar_ajustes:
            return
        filtrado = {k: self.aj[k] for k in ajustes.POR_DEFECTO}
        if filtrado != self._guardado:
            ajustes.guardar(filtrado)
            self._guardado = filtrado

    # ---------- interfaz ----------
    def _px(self, n: float) -> int:
        return tema.px(self.root, n)

    def _combo(self, parent: ttk.Frame, clave: str, claves: tuple, prefijo: str, cmd=None,
               width: int = 22) -> ttk.Combobox:
        """Combobox con textos traducidos; en `self.aj[clave]` queda la clave estable (no el texto)."""
        nombres = [tr(f"{prefijo}.{c}") for c in claves]
        var = tk.StringVar(value=tr(f"{prefijo}.{self.aj[clave]}"))
        cb = ttk.Combobox(parent, textvariable=var, values=nombres, state="readonly", width=width,
                          style="Card.TCombobox", font=tema.fuente(10))

        def elegido(_e=None) -> None:
            i = nombres.index(var.get()) if var.get() in nombres else 0
            self._set(clave, claves[i])
            if cmd:
                cmd()
        cb.bind("<<ComboboxSelected>>", elegido)
        return cb

    def _texto(self, padre: tk.Misc, clave: str = "", estilo: str = "Card.TLabel", **kw) -> ttk.Label:
        if clave:
            kw["text"] = tr(clave)
        lb = ttk.Label(padre, style=estilo, wraplength=self._px(236), justify="left", **kw)
        lb.pack(anchor="w", pady=(self._px(4), 0))
        return lb

    def _marca(self, padre: tk.Misc, clave: str, var: tk.BooleanVar, orden) -> ttk.Checkbutton:
        c = ttk.Checkbutton(padre, text=tr(clave), variable=var, command=orden, style="Card.TCheckbutton")
        c.pack(anchor="w")
        return c

    def _tarjeta(self, padre: tk.Misc, clave: str | None = None) -> ttk.Frame:
        caja = tema.tarjeta(padre, tr(clave) if clave else None)
        caja.pack(fill="x", padx=self._px(4), pady=(self._px(8), 0))
        return caja

    def _build_ui(self) -> None:
        r = self.root
        tema.aplicar(r, self.aj["tema"])
        tema.barra_titulo(r)
        r.title(tr("title"))
        r.minsize(900, 560)
        r.configure(bg=tema.BG)
        px = self._px

        # side panel; it scrolls only when the window is too short
        outer = ttk.Frame(r)
        outer.pack(side="left", fill="y")
        self._canvas = tk.Canvas(outer, bg=tema.PANEL, highlightthickness=0, width=px(292))
        sb = ttk.Scrollbar(outer, orient="vertical", command=self._canvas.yview)
        side = self._side = ttk.Frame(self._canvas, padding=(px(8), px(12)))
        self._canvas.create_window((0, 0), window=side, anchor="nw", width=px(292))
        self._canvas.pack(side="left", fill="y")
        tema.zona_scroll(self._canvas, sb, side)

        cabeza = ttk.Frame(side)
        cabeza.pack(fill="x", padx=px(4), pady=(0, px(8)))
        self._logo_chico = ImageTk.PhotoImage(tema.logo(px(44)), master=r)
        ttk.Label(cabeza, image=self._logo_chico).pack(side="left", padx=(0, px(8)))
        nombre = ttk.Frame(cabeza)
        nombre.pack(side="left")
        ttk.Label(nombre, text=tr("title"), style="Titulo.TLabel").pack(anchor="w")
        ttk.Label(nombre, text=tr("tagline"), style="Sub.TLabel").pack(anchor="w")

        self.btn_subs = ttk.Button(side, text=tr("subs_off") if self.subs_on else tr("subs_on"),
                                   style="Principal.TButton", command=self.toggle_subs)
        self.btn_subs.pack(fill="x")
        self.btn_ensenar = ttk.Button(side, text=tr("teach"), style="Grande.TButton", command=self.abrir_ensenar)
        self.btn_ensenar.pack(fill="x")
        self.btn_mis = ttk.Button(side, text=tr("e2.my_signs"), command=lambda: self.abrir_ensenar("mis"))
        self.btn_mis.pack(fill="x")
        self.btn = ttk.Button(side, command=self.toggle)
        self._pintar_boton_camara(self.running)
        self.btn.pack(fill="x")
        self._build_subs(side)

        caja = self._tarjeta(side)
        self._texto(caja, "camera", "Head.Card.TLabel")
        self.selector = selector.Selector(caja, self)
        self.selector.pack(fill="x")
        self._texto(caja, "quality", "Head.Card.TLabel")
        self.combo_calidad = self._combo(caja, "calidad", tuple(QUALITY), "quality", self.restart)
        self.combo_calidad.pack(fill="x")

        caja = self._tarjeta(side, "show")
        self.vars = {n: tk.BooleanVar(value=self.aj[n]) for n in ("hands", "face", "pose")}
        self.checks = {key: self._marca(caja, f"show.{key}", self.vars[key], self.sync_flags)
                       for key in ("hands", "face", "pose")}
        self.det_var = tk.BooleanVar(value=self.aj["detalles"])
        self._marca(caja, "show.details", self.det_var, lambda: self._set("detalles", self.det_var.get()))

        caja = self._tarjeta(side, "privacy")
        self.hide_var = tk.BooleanVar(value=self.hide_face)
        self._marca(caja, "hide_face", self.hide_var, self.on_hide)
        self.checks["face"].configure(state="disabled" if self.hide_face else "normal")
        self._texto(caja, estilo="Sub.Card.TLabel", text=f"{tr('footer')}\nSeeMyWords {VERSION}")

        # interface language (always bilingual)
        caja = self._tarjeta(side, "card.language")
        self._texto(caja, "ui_lang", "Sub.Card.TLabel")
        self.ui_var = tk.StringVar(value={v: k for k, v in NOMBRES_UI.items()}[self.aj["idioma_ui"]])
        ui = ttk.Combobox(caja, textvariable=self.ui_var, values=list(NOMBRES_UI), state="readonly",
                          style="Card.TCombobox", font=tema.fuente(10))
        ui.pack(fill="x")
        ui.bind("<<ComboboxSelected>>", lambda _e: self.cambiar_ui(NOMBRES_UI[self.ui_var.get()]))

        self._texto(caja, "look", "Sub.Card.TLabel")
        self.combo_tema = self._combo(caja, "tema", tuple(tema.PALETAS), "look", self.cambiar_tema)
        self.combo_tema.pack(fill="x")
        if self.ventana is not None:
            self.combo_tema.configure(state="disabled")

        # vocabulary picker: only when there is a choice
        self._vocabs = [(c, lengua.nombre_vocab(n, i18n.idioma())) for c, n in lengua.vocabularios()]
        actual = next((n for c, n in self._vocabs if c == self.aj["vocab"]), self.aj["vocab"])
        self.vocab_var = tk.StringVar(value=actual)
        self.combo_vocab = None
        if len(self._vocabs) > 1:
            self._texto(caja, "vocab", "Head.Card.TLabel")
            voc = self.combo_vocab = ttk.Combobox(caja, textvariable=self.vocab_var, style="Card.TCombobox",
                                                  values=[n for _c, n in self._vocabs], state="readonly",
                                                  font=tema.fuente(10))
            voc.pack(fill="x")
            voc.bind("<<ComboboxSelected>>", lambda _e: self.cambiar_vocab(
                next((c for c, n in self._vocabs if n == self.vocab_var.get()), self.aj["vocab"])))

        self.status = tk.StringVar(value=tr("st.stopped") if not self.running else tr("st.opening"))
        estado = ttk.Label(r, textvariable=self.status, style="Estado.TLabel", padding=(px(10), px(5)),
                           anchor="w")
        estado.pack(side="bottom", fill="x")
        estado.bind("<Configure>", lambda e: estado.configure(wraplength=max(e.width - px(20), 100)))
        self._logo = ImageTk.PhotoImage(tema.logo(px(160)), master=r)
        self.video = tk.Label(r, text=tr("placeholder"), image=self._logo, compound="top", bg=tema.BG,
                              fg=tema.TEXT, font=tema.fuente(14), pady=px(12), takefocus=True,
                              highlightthickness=2, highlightbackground=tema.BG, highlightcolor=tema.FOCUS)
        self.video.pack(side="left", fill="both", expand=True)
        self.video.bind("<Configure>", lambda e: self.video.configure(
            wraplength=max(min(e.width - px(40), px(440)), 100)))
        self.video.bind("<Button-1>", lambda _e: self.video.focus_set())
        self._build_aviso_lento()
        self.caja_camara = selector.Caja(self.root, self)
        self._caja_puesta: tuple | None = None  # None = hidden

    # ---------- which camera ----------
    def listar_camaras(self) -> None:
        """Reads the device names (opens nothing) and finds the saved camera among them."""
        self.camaras = camaras.listar()
        cam, recordar = camaras.elegir(self.camaras, self.aj["camara"], self.aj["camara_nombre"],
                                       self.aj["camara_id"])
        self.cam = cam
        if cam is not None:
            self.aj["camara"] = str(cam.indice)
            if recordar:
                self.aj["camara_nombre"], self.aj["camara_id"] = cam.nombre, cam.huella

    def elegir_camara(self, cam: camaras.Camara) -> None:
        """The user picked one: remember it and use it right away if the camera was wanted."""
        self.cam = cam
        self.aj.update(camara=str(cam.indice), camara_nombre="" if cam.generica else cam.nombre,
                       camara_id=cam.huella)
        self._guardar()
        self.selector.pintar()
        if self.running or self.problema:
            self.reintentar()

    def reintentar(self) -> None:
        self.stop()
        self.start()

    # ---------- camera problems ----------
    def _camara_fallo(self) -> None:
        """The thread gave up (not opened, or read failed): camera off, subtitles settings stay."""
        self.stop()
        video = self.parar_sesion(False)
        self._pintar_boton_camara(False)
        self.status.set(f"{tr('r.done_title')}: {video[0]}" if video else tr("st.nopic"))
        self._photo = None
        self.video.configure(image=self._logo, text="", pady=self._px(12), bg=tema.BG)
        self.problema = "sin_imagen"

    def _pintar_problema(self) -> None:
        """The box over the picture; the teach window shows its own while it records."""
        ver = self.problema
        if ver and self.ventana is not None and self.ventana.quiere_camara:
            ver = None
        arriba = self.aj["pos"] == "arriba"
        oscuro = ver == "igual" and self._oscuro  # leave the dark warning in sight
        estado = (ver, arriba, oscuro, self.cam) if ver else None
        if estado == self._caja_puesta:
            return
        nuevo = self._caja_puesta is None
        self._caja_puesta = estado
        if estado is None:
            self.caja_camara.place_forget()
            return
        self.caja_camara.decir(ver)
        # away from the subtitles
        y = (0.78 if oscuro else 0.93) if arriba else (0.20 if oscuro else 0.05)
        self.caja_camara.place(in_=self.video, relx=0.5, rely=y, relwidth=0.94, anchor="s" if arriba else "n")
        self.caja_camara.lift()
        if nuevo:
            self.caja_camara.boton.focus_set()

    # ---------- "too slow" warning ----------
    def _build_aviso_lento(self) -> None:
        """Floats over the picture, where the dark warning goes, so nothing else moves."""
        px = self._px
        caja = self.aviso_lento = tk.Frame(self.root, bg=tema.CARD, padx=px(8), pady=px(3),
                                           highlightthickness=2, highlightbackground=tema.WARN_LINE)
        texto = self.lbl_lento = tk.Label(caja, bg=tema.CARD, fg=tema.WARN, font=tema.fuente(11, True))
        texto.pack(fill="x")
        caja.bind("<Configure>", lambda e: texto.configure(wraplength=max(e.width - px(32), 100)))
        self.btn_calidad = ttk.Button(caja, style="Card.TButton", command=self.bajar_calidad)
        self._estado_lento: tuple | None = None  # None = hidden

    def _aviso_lento(self, ver: bool) -> None:
        if not ver:
            if self._estado_lento is not None:
                self._estado_lento = None
                self.aviso_lento.place_forget()
            return
        menor = lento.siguiente(self.aj["calidad"])
        arriba, pregunta = self.aj["pos"] == "arriba", self.prueba is not None
        if (menor, arriba, pregunta) == self._estado_lento:
            return  # unchanged: do not touch it, no flicker
        self._estado_lento = (menor, arriba, pregunta)
        self.lbl_lento.configure(text=tr("w.slow" if menor else "w.slow_fast"))
        if menor:
            self.btn_calidad.configure(text=tr("w.slow_btn", c=tr(f"quality.{menor}")))
            self.btn_calidad.pack()
        else:
            self.btn_calidad.pack_forget()
        # away from the subtitles (and from the test-mode question)
        y = (0.74 if pregunta else 0.92) if arriba else (0.20 if pregunta else 0.07)
        self.aviso_lento.place(in_=self.video, relx=0.5, rely=y, relwidth=0.92, anchor="s" if arriba else "n")

    def bajar_calidad(self) -> None:
        menor = lento.siguiente(self.aj["calidad"])
        if menor is None:
            return
        self._set("calidad", menor)
        self.combo_calidad.set(tr(f"quality.{menor}"))
        self._aviso_lento(False)
        self.video.focus_set()
        self.restart()

    def _pintar_boton_camara(self, encendida: bool) -> None:
        """Quiet "Camera only" when off, a red stop button while the camera is on."""
        self.btn.configure(text=tr("stop") if encendida else tr("start"),
                           style="Rojo.TButton" if encendida else "Callado.TButton")

    def _build_subs(self, side: ttk.Frame) -> None:
        """Ajustes de los subtítulos (ocultos hasta activar «Subtítulos en vivo»)."""
        p = self.panel_subs = ttk.Frame(side)
        px = self._px
        caja = self._tarjeta(p, "card.subs")
        self._texto(caja, "s.lang")
        self._combo(caja, "idioma_subs", ("es", "en", "ambos"), "s.lang").pack(fill="x")
        self.umbral_txt = tk.StringVar()
        self._texto(caja, textvariable=self.umbral_txt)
        self.umbral_var = tk.DoubleVar(value=self.aj["umbral"])
        ttk.Scale(caja, from_=ajustes.UMBRAL_MIN, to=ajustes.UMBRAL_MAX, variable=self.umbral_var,
                  style="Card.Horizontal.TScale", command=lambda _v: self.sync_subs()).pack(fill="x")
        self._texto(caja, "s.threshold_help", "Sub.Card.TLabel")
        self.solo10_var = tk.BooleanVar(value=self.aj["solo10"])
        if self.cfg.get("modelo", {}).get("tipo") != "onnx_propio":  # el modelo propio ya es solo mis señas
            self._marca(caja, "s.only10", self.solo10_var, self.sync_subs)
        self.frases_var = tk.BooleanVar(value=self.aj["formar_frases"])
        if self.cfg.get("frases"):
            self._marca(caja, "s.phrases", self.frases_var, self.sync_subs)
            self._texto(caja, "s.phrases_help", "Sub.Card.TLabel")
        self.cand_var = tk.BooleanVar(value=self.aj["cand"])
        self._marca(caja, "s.cand", self.cand_var, self.sync_subs)

        # apariencia
        caja = self._tarjeta(p, "card.look")
        self._texto(caja, "s.size")
        self._combo(caja, "tam", ("pequeno", "mediano", "grande"), "s.size").pack(fill="x")
        self._texto(caja, "s.pos")
        self._combo(caja, "pos", ("abajo", "arriba"), "s.pos").pack(fill="x")
        self.contraste_var = tk.BooleanVar(value=self.aj["contraste"])
        self._marca(caja, "s.contrast", self.contraste_var, self.sync_subs)

        # ritmo de señas
        self.ritmo_txt = tk.StringVar()
        self._texto(caja, textvariable=self.ritmo_txt)
        self.ritmo_var = tk.DoubleVar(value=float(self.aj["ritmo"]))
        ttk.Scale(caja, from_=0, to=2, variable=self.ritmo_var, style="Card.Horizontal.TScale",
                  command=self._ritmo_movido).pack(fill="x")
        self._texto(caja, "s.pace_help", "Sub.Card.TLabel")

        # grabar sesión
        caja = self._tarjeta(p, "card.record")
        self.btn_rec = ttk.Button(caja, text=tr("r.stop") if self.sesion.activa else tr("r.start"),
                                  style="Card.Rojo.TButton", command=self.toggle_rec)
        self.btn_rec.pack(fill="x")
        self.burn_var = tk.BooleanVar(value=self.aj["sub_en_video"])
        self._marca(caja, "r.burn", self.burn_var, self.sync_subs)
        self._texto(caja, "r.help", "Sub.Card.TLabel")
        # subtitles for a stream: a text file that OBS reads
        caja = self._tarjeta(p, "card.obs")
        self.obs_var = tk.BooleanVar(value=self.aj["obs"])
        self._marca(caja, "o.send", self.obs_var, self.sync_subs)
        self._texto(caja, "o.help", "Sub.Card.TLabel")
        self.btn_ruta = ttk.Button(caja, text=tr("o.copy"), style="Card.TButton", command=self.copiar_ruta_obs)
        self.btn_ruta.pack(fill="x", pady=(px(4), 0))

        # modo prueba con usuario
        caja = self._tarjeta(p, "card.test")
        self.prueba_var = tk.BooleanVar(value=self.prueba is not None)
        self._marca(caja, "t.mode", self.prueba_var, self.toggle_prueba)
        self._texto(caja, "t.help", "Sub.Card.TLabel")
        self.prueba_frame = ttk.Frame(caja, style="Card.TFrame")
        fila = ttk.Frame(self.prueba_frame, style="Card.TFrame")
        fila.pack(fill="x")
        for i, (clave, resp) in enumerate((("t.ok", "correct"), ("t.bad", "wrong"), ("t.skip", "skipped"))):
            fila.columnconfigure(i, weight=1)
            b = ttk.Button(fila, text=tr(clave), style="Card.TButton", padding=(px(2), 0),
                           command=lambda r_=resp: self._tecla(r_))
            b.grid(row=0, column=i, sticky="ew")
        ttk.Button(self.prueba_frame, text=tr("t.missed"), style="Card.TButton",
                   command=self.falto_sena).pack(fill="x")
        self.nota_var = tk.StringVar()
        self._texto(self.prueba_frame, textvariable=self.nota_var, estilo="Sub.Card.TLabel")
        if self.prueba is not None:
            self.prueba_frame.pack(fill="x")
        self._actualizar_textos_subs()

    def _actualizar_textos_subs(self) -> None:
        self.umbral_txt.set(tr("s.threshold", v=self.aj["umbral"]))
        self.ritmo_txt.set(tr("s.pace", v=tr(f"s.pace.{self.aj['ritmo']}")))

    def sync_subs(self) -> None:
        """Lee los controles de subtítulos y los guarda en `aj` (el hilo de la cámara lee de ahí)."""
        self.aj["umbral"] = round(float(self.umbral_var.get()), 2)
        self.aj["solo10"] = self.solo10_var.get()
        self.aj["formar_frases"] = self.frases_var.get()
        self.aj["cand"] = self.cand_var.get()
        self.aj["contraste"] = self.contraste_var.get()
        self.aj["sub_en_video"] = self.burn_var.get()
        self.aj["obs"] = self.obs_var.get()
        self._actualizar_textos_subs()
        self._guardar()

    def copiar_ruta_obs(self) -> None:
        self.obs.escribir("")  # OBS can only pick a file that exists
        self.obs.ultimo = None  # the current subtitle, if any, is written again
        self.root.clipboard_clear()
        self.root.clipboard_append(str(self.obs.ruta))
        self.btn_ruta.configure(text=tr("o.copied"))

    def _ritmo_movido(self, valor: str) -> None:
        idx = int(round(float(valor)))
        if abs(float(valor) - idx) > 0.01:  # que el control salte a lento / normal / rápido
            self.ritmo_var.set(idx)
        if idx != self.aj["ritmo"]:
            self._set("ritmo", idx)
            self._actualizar_textos_subs()

    def ajustes_subs(self) -> tuple[float, str, bool, bool]:
        a = self.aj
        return a["umbral"], a["idioma_subs"], a["solo10"], a["cand"]

    def opciones(self) -> dict[str, Any]:
        """Opciones por cuadro para process_and_draw (las lee el hilo de la cámara)."""
        a = self.aj
        return {"aspecto": {"tam": a["tam"], "pos": a["pos"], "contraste": a["contraste"]},
                "ritmo": a["ritmo"], "sesion": self.sesion, "quemar": a["sub_en_video"],
                "obs_escritor": self.obs, "obs_on": a["obs"], "prueba": self.prueba,
                "formar": a["formar_frases"],
                "captura": self._capturar if self.ensenando else None}

    # ---------- subtítulos en vivo ----------
    def toggle_subs(self) -> None:
        if self.subs_on:
            self.subs_apagar()
            return
        faltan = [str(f) for f in reconocedor.archivos_faltantes(self.cfg)]
        if faltan:
            if self.cfg.get("modelo", {}).get("tipo") == "onnx_propio":  # modelo personal sin entrenar todavía
                messagebox.showinfo(tr("e.train_title"), tr("e.train_text", lengua=self.cfg["dir"].name))
            else:
                messagebox.showerror(tr("e.model_title"), tr("e.model_text", files="\n".join(faltan)))
            return
        self.subs_on = True
        self.btn_subs.configure(text=tr("subs_off"))
        self.panel_subs.pack(fill="x", after=self.btn)
        if not self.running:
            self.start()  # los subtítulos necesitan la cámara

    def subs_apagar(self, avisar: bool = True) -> None:
        self.subs_on = False
        self.btn_subs.configure(text=tr("subs_on"))
        self.panel_subs.pack_forget()
        self.parar_sesion(avisar)
        self._fin_prueba(avisar)
        self.obs.limpiar()

    # ---------- grabar sesión ----------
    def toggle_rec(self) -> None:
        if self.sesion.activa:
            self.parar_sesion(True)
            return
        if not (self.running and self.subs_on):
            messagebox.showinfo(tr("r.err_title"), tr("r.need_cam"))
            return
        self.sesion.iniciar(time.perf_counter())  # solo por orden del usuario
        self.btn_rec.configure(text=tr("r.stop"))

    def parar_sesion(self, avisar: bool = True) -> tuple | None:
        res = self.sesion.detener()
        if hasattr(self, "btn_rec"):
            self.btn_rec.configure(text=tr("r.start"))
        if res is None or not avisar:
            return res
        texto = tr("r.done_text", mp4=res[0], srt=res[1])
        if self.sesion.error:
            texto += "\n\n" + tr("r.error", e=self.sesion.error)
        if messagebox.askyesno(tr("r.done_title"), texto + "\n\n" + tr("r.open_q")):
            exportar.abrir_carpeta(res[0])

    # ---------- modo prueba ----------
    def toggle_prueba(self) -> None:
        if self.prueba_var.get():
            self.prueba = prueba_usuario.PruebaUsuario(self.cfg, SALIDAS)
            self.prueba_frame.pack(fill="x")
            self.video.focus_set()
        else:
            self._fin_prueba(True)

    def _fin_prueba(self, avisar: bool = True) -> None:
        if self.prueba is None:
            return
        res = self.prueba.cerrar()
        self.prueba = None
        if hasattr(self, "prueba_var"):
            self.prueba_var.set(False)
            self.prueba_frame.pack_forget()
        if avisar:
            messagebox.showinfo(tr("t.summary_title"),
                                prueba_usuario.texto_resumen(res, self.cfg, i18n.idioma(), tr))

    def _tecla(self, respuesta: str) -> None:
        if self.prueba is not None:
            self.prueba.responder(respuesta)

    def _espacio(self) -> None:
        if self.prueba is not None:
            self.prueba.responder("skipped")

    def falto_sena(self) -> None:
        if self.prueba is not None:
            self.prueba.falto()
            self.nota_var.set(tr("t.missed_note"))
            self.root.after(2000, lambda: self.nota_var.set(""))

    # ---------- idioma de la interfaz ----------
    def cambiar_ui(self, codigo: str) -> None:
        if codigo == i18n.idioma():
            return
        i18n.set_idioma(codigo)
        self._set("idioma_ui", codigo)
        self.root.after(10, self._reconstruir)  # fuera del evento del combobox que se va a destruir

    def cambiar_tema(self) -> None:
        """New look: redraw the controls. Never with the teach window open (it would lose the takes)."""
        def redibujar() -> None:
            if self.ventana is None:
                self._reconstruir()
                self.combo_tema.focus_set()  # keyboard users stay where they were
        self.root.after(10, redibujar)  # outside the event of the box that is going to be destroyed

    def cambiar_vocab(self, codigo: str) -> None:
        """Cambia de vocabulario (solo con la cámara parada; si no, pregunta)."""
        if codigo == self.aj["vocab"]:
            return
        if self.running:
            if not messagebox.askyesno(tr("v.title"), tr("v.stop_q")):
                self.vocab_var.set(next((n for c, n in self._vocabs if c == self.aj["vocab"]), ""))
                return
            self.stop()
            self.reset_ui()
        self._aplicar_vocab(codigo)
        self.root.after(10, self._reconstruir)

    def _aplicar_vocab(self, codigo: str) -> None:
        """Recarga cfg y guarda el vocabulario en ajustes."""
        self.cfg = lengua.cargar_config(codigo)
        self.prueba = None
        self.aj["vocab"] = codigo
        ajustes.ajustar_umbral(self.aj, self.cfg)
        self._guardar()

    def _reconstruir(self) -> None:
        """Recrea todos los controles con el idioma nuevo, conservando el estado."""
        self.cerrar_ensenar()
        for w in self.root.winfo_children():
            w.destroy()
        self._photo = None
        self._build_ui()
        if self.subs_on:
            self.panel_subs.pack(fill="x", after=self.btn)

    # ---------- teach a sign ----------
    def abrir_ensenar(self, pagina: str = "palabra") -> None:
        if self.ventana is not None:
            self.ventana.lift()
            self.ventana.focus_force()
            if pagina == "mis":
                self.ventana.pagina_mis()
            return
        self.ventana = ensenar.Ventana(self, self.root, pagina)
        self.combo_tema.configure(state="disabled")  # changing the look would close this window
        self.ventana.focus_force()

    def cerrar_ensenar(self) -> None:
        if self.ventana is not None:
            self.ventana.cerrar()

    def ensenar_cerrado(self) -> None:
        self.ventana = None
        self.ensenando = False
        if self.combo_tema.winfo_exists():
            self.combo_tema.configure(state="readonly")

    def _capturar(self, arr: np.ndarray, t: float) -> None:
        self.cuadros.put((arr, t))  # camera thread

    def tomar_cuadros(self) -> list:
        """Called by the teach window on every tick (interface thread)."""
        self.ensenando = self.ventana is not None and self.ventana.quiere_camara
        res = []
        while not self.cuadros.empty():
            res.append(self.cuadros.get())
        return res

    def stop_por_ensenar(self) -> None:
        """The teach window turns off the camera it turned on."""
        self.stop()
        self.reset_ui()

    def capa_cambiada(self) -> None:
        self.version_capa += 1

    def probar(self) -> None:
        if not self.subs_on:
            self.toggle_subs()  # also starts the camera
        elif not self.running:
            self.start()

    # ---------- estado compartido con el hilo ----------
    def sync_flags(self) -> None:
        self.show_hands = self.aj["hands"] = self.vars["hands"].get()
        self.show_face = self.aj["face"] = self.vars["face"].get()
        self.show_pose = self.aj["pose"] = self.vars["pose"].get()

    def on_hide(self) -> None:
        """Activa/desactiva la máscara en vivo (al activarla reinicia el hilo si hace falta)."""
        self.hide_face = self.hide_var.get()
        self._set("mascara", self.hide_face)
        self.checks["face"].configure(state="disabled" if self.hide_face else "normal")
        w = self.worker
        if self.hide_face and w is not None and not w.refine:
            self.restart()  # Holistic con 478 puntos (iris); entre tanto no se muestra nada

    def flags(self) -> tuple[bool, bool, bool]:
        return self.show_hands, self.show_face, self.show_pose

    def push(self, item: dict[str, Any], sesion_id: int | None = None) -> None:
        """Pone el último dato en la cola descartando el anterior (llamado desde el hilo)."""
        if sesion_id is not None:
            if sesion_id != self.sesion_id:
                return  # an abandoned thread
            item["sesion_id"] = sesion_id
        try:
            self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.q.put_nowait(item)
        except queue.Full:
            pass

    # ---------- control del hilo ----------
    @property
    def running(self) -> bool:
        return self.worker is not None

    def start(self) -> None:
        self.sync_flags()
        self.sesion_id += 1
        self.problema = None
        self.listar_camaras()  # the index of a camera changes when others come and go
        self.selector.pintar()
        if self.cam is None:
            self.problema = "ninguna"
            return
        n = self.cam.indice
        self.worker = Worker(self, n, QUALITY[self.aj["calidad"]], refine=self.hide_face,
                             sesion_id=self.sesion_id, anterior=self._hilos.get(n))
        self._hilos[n] = self.worker
        self._ultimo_cuadro = time.perf_counter()
        self._oscuro = False
        self.worker.start()
        self._pintar_boton_camara(True)
        self.status.set(tr("st.opening"))

    def stop(self, espera: float = 0.2) -> None:
        """Short wait only: a read() that never returns is left behind (daemon thread)."""
        self.sesion_id += 1
        if self.worker:
            self.worker.stop_event.set()
            self.worker.join(timeout=espera)
            self.worker = None
        self._ultimo_cuadro = self.problema = None
        self._aviso_lento(False)
        for cola in (self.q, self.cuadros):
            while not cola.empty():
                try:
                    cola.get_nowait()
                except queue.Empty:
                    break

    def reset_ui(self) -> None:
        self.subs_apagar()
        self._pintar_boton_camara(False)
        self.status.set(tr("st.stopped"))
        self._photo = None
        self.video.configure(image=self._logo, text=tr("placeholder"), pady=self._px(12), bg=tema.BG)

    def toggle(self) -> None:
        if self.running:
            self.stop()
            self.reset_ui()
        else:
            self.start()

    def restart(self) -> None:
        if self.running:
            self.stop()
            self.start()

    # ---------- bucle de interfaz ----------
    def _mask_txt(self, estado: str) -> str:
        t = tr(f"mask.{estado}")
        return estado if t.startswith("mask.") else t

    def poll(self) -> None:
        try:
            item = self.q.get_nowait()
        except queue.Empty:
            item = None
        if item and self.running and item.get("sesion_id", self.sesion_id) == self.sesion_id:
            if "error" in item:
                self._camara_fallo()
            elif "modelo_error" in item:
                self.subs_apagar()
                messagebox.showerror(tr("e.model_load_title"), tr("e.model_load", e=item["modelo_error"]))
            elif "mask_error" in item:
                self.stop()
                self.reset_ui()
                messagebox.showerror(tr("e.mask_title"), tr("e.mask", e=item["mask_error"]))
            else:
                if self._ultimo_cuadro is not None:
                    self._ultimo_cuadro = time.perf_counter()
                self._oscuro = bool(item.get("oscuro"))
                self.problema = "igual" if item.get("igual") else None
                if self.ventana is not None and self.ventana.quiere_camara:
                    self.ventana.mostrar(item["frame"])
                else:
                    self.show_frame(item["frame"])
                self._aviso_lento(bool(item.get("lento")) and not self.ensenando and not self.problema)
                sub = item.get("sub")
                extra = ""
                if self.sesion.activa:
                    extra += "● REC · "
                if not self.aj["detalles"]:
                    self.status.set(extra + tr("st.on"))
                    item = None  # shown: speed and detection figures are only for those who ask
                elif sub is not None:
                    extra += ("● " if sub["cap"] else "") + tr("st.sign") + ": " + (
                        f"{sub['ultima'][0]} {100 * sub['ultima'][1]:.0f}%" if sub["ultima"] else "—") + " · "
                if item:
                    self.status.set(extra + tr("st.line", fps=item["fps"], manos=item["hands"],
                                               cara=tr("yes" if item["face"] else "no"),
                                               pose=tr("yes" if item["pose"] else "no"),
                                               rostro=self._mask_txt(item["mask"])))
        # no frame for a while: read() or the opening is stuck. Frames that come late still count.
        if (self.running and self._ultimo_cuadro is not None and self.problema != "sin_imagen"
                and time.perf_counter() - self._ultimo_cuadro > SIN_IMAGEN_S):
            self.problema = "sin_imagen"
            self.status.set(tr("st.nopic"))
            self._aviso_lento(False)
        self._pintar_problema()
        self.root.after(15, self.poll)

    def show_frame(self, frame: np.ndarray) -> None:
        """Ajusta el frame al área de video (manteniendo proporción)."""
        borde = 4  # focus ring around the video
        w, h = max(self.video.winfo_width() - borde, 2), max(self.video.winfo_height() - borde, 2)
        fh, fw = frame.shape[:2]
        scale = min(w / fw, h / fh)
        size = (max(int(fw * scale), 1), max(int(fh * scale), 1))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        imagen = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if self._photo is None or (self._photo.width(), self._photo.height()) != size:
            self._photo = ImageTk.PhotoImage(imagen, master=self.root)
            self.video.configure(image=self._photo, text="", pady=0, bg=tema.ESCENARIO)
        else:  # same size: overwrite the pixels, much cheaper than a new image per frame
            self._photo.paste(imagen)

    def _rueda(self, e: tk.Event) -> None:
        """Rueda del ratón sobre el panel lateral = desplazar."""
        try:
            x, y = self.root.winfo_pointerxy()
            if str(self.root.winfo_containing(x, y)).startswith(str(self._canvas.master)):
                self._canvas.yview_scroll(int(-e.delta / 120), "units")
        except (tk.TclError, KeyError, AttributeError):
            pass

    def on_close(self) -> None:
        self.cerrar_ensenar()
        self.stop(espera=3)
        self.parar_sesion(False)   # cierra y guarda el video/.srt sin preguntar
        self._fin_prueba(False)
        self.obs.limpiar()
        self._guardar()
        self.root.destroy()

    # ---------- prueba sin cámara ----------
    def selftest(self) -> None:
        black = np.zeros((ALTO, ANCHO, 3), np.uint8)
        with capture.create_holistic(0, refine_face=True) as holistic:
            item = process_and_draw(holistic, black, self.flags(), 0.0)
            cubrir = privacidad.CubrirRostro(ANCHO, ALTO)
            item2 = process_and_draw(holistic, black.copy(), self.flags(), 0.0, cubrir)
            print("Máscara:", "3D" if cubrir.renderer else "2D", "| estado sin cara:", item2["mask"])
            # overlay del grabador sobre un frame real (sin cámara): cuenta atrás visible
            g = record_dataset.Grabador(self.cfg, Path(tempfile.gettempdir()) / "senas_nada")
            g.iniciar("hello", time.perf_counter())
            item3 = process_and_draw(holistic, black.copy(), self.flags(), 0.0, None, g)
            assert item3["grab"]["estado"] == "cuenta" and item3["frame"].any()
        # Grabador de punta a punta con resultados falsos (manos presentes), en carpeta temporal
        tmp = Path(tempfile.mkdtemp(prefix="senas_selftest_"))
        try:
            g = record_dataset.Grabador(self.cfg, tmp, cuenta_atras=0.3)
            assert g.iniciar("hello", 0.0)
            falso, t, guardado, vistos = landmarks.resultados_falsos(True), 0.0, None, set()
            while t < 10 and guardado is None:
                info = g.actualizar(falso, t)
                vistos.add(info["estado"])
                guardado = info["guardado"]
                t += 0.04
            assert guardado is not None and guardado.parent == tmp / "hello", "no se guardó"
            arr = np.load(guardado)
            assert arr.shape == (30, 543, 3) and arr.dtype == np.float32
            assert {"cuenta", "grabando"} <= vistos
            assert g.conteos()["hello"]["yo"] == 1
            print("Grabador OK:", guardado.name, arr.shape)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(Path(tempfile.gettempdir()) / "senas_nada", ignore_errors=True)
        assert not tmp.exists()
        # subtítulos: una seña falsa pasa por Segmentador + Reconocedor + Gestor y se dibuja el subtítulo
        vivo = Vivo(self.cfg)
        ajustes_ = (0.3, "es", False)
        t = 0.0
        for i in range(30):  # manos moviéndose
            r = landmarks.resultados_falsos(True)
            for mano in (r.left_hand_landmarks, r.right_hand_landmarks):
                for p in mano.landmark:
                    p.x += 0.01 * i
            vivo.alimentar(r, t, ajustes_)
            t += 1 / 30
        assert vivo.seg.capturando
        for _ in range(12):  # sin manos: termina el segmento y se reconoce
            vivo.alimentar(landmarks.resultados_falsos(False), t, ajustes_)
            t += 1 / 30
        # (con la ampliación activa, la seña falsa puede caer en «_nada» y no dar palabra: es lo esperado)
        assert not vivo.seg.capturando and (vivo.ultima is not None or vivo.rec.ampliacion_activa), \
            "no se reconoció el segmento"
        top = vivo.rec.predecir(np.random.default_rng(0).random((30, 543, 3), dtype=np.float32))
        assert len(top) == 5 and 0 < top[0][1] <= 1
        # ampliación PopSign: la regla de combinación (con datos falsos) y que sin el archivo todo sigue igual
        cls = ["want", "need", reconocedor.OTRA, reconocedor.NADA]
        base_f = [("hello", 0.9), ("yes", 0.05)]
        c = reconocedor.combinar_ampliacion
        assert c(base_f, np.array([0.8, 0.1, 0.05, 0.05]), cls, 0.6)[0][0] == "want"      # palabra nueva segura gana
        assert c(base_f, np.array([0.5, 0.1, 0.3, 0.1]), cls, 0.6) == base_f                # bajo el umbral: ganador
        assert c(base_f, np.array([0.1, 0.1, 0.7, 0.1]), cls, 0.6) == base_f                # «_otra»: ganador
        assert c(base_f, np.array([0.05, 0.05, 0.1, 0.8]), cls, 0.6) == base_f              # «_nada» sin supresión
        assert c(base_f, np.array([0.05, 0.05, 0.1, 0.8]), cls, 0.6, 5, 0.7) == []          # «_nada» con supresión
        assert c([("hello", 0.95)], np.array([0.8, 0.1, 0.05, 0.05]), cls, 0.6, 5, None, 0.9, 0.9)[0][0] == "hello"  # guardia
        assert c([("hello", 0.95)], np.array([0.95, 0.0, 0.03, 0.02]), cls, 0.6, 5, None, 0.9, 0.9)[0][0] == "want"
        rec2 = reconocedor.Reconocedor({**self.cfg, "ampliacion": {"archivo": "no_existe.onnx", "umbral": 0.6}})
        assert not rec2.ampliacion_activa
        _x = np.random.default_rng(0).random((30, 543, 3), dtype=np.float32)
        assert rec2.predecir(_x) == vivo.rec._predecir_base(_x, None, 5), "sin ampliación debe dar lo mismo que el ganador"
        if vivo.rec.ampliacion_activa:
            assert len(vivo.rec.amp_clases) > 2
            solo10 = vivo.rec.predecir(np.random.default_rng(0).random((30, 543, 3), dtype=np.float32), solo=set(self.cfg["signs"]))
            assert all(s in self.cfg["signs"] for s, _ in solo10), "«solo 10 señas» debe ignorar la ampliación"
        print("Ampliación:", "ACTIVA" if vivo.rec.ampliacion_activa else "no se usa con este modelo", "| regla de combinación OK")
        vivo.gestor.agregar("hello", 0.9, 0.0, 1.0)
        assert vivo.gestor.texto(2.0) == "Hola", vivo.gestor.texto(2.0)
        sub_img = np.zeros((ALTO, ANCHO, 3), np.uint8)
        vivo.dibujar(sub_img, 2.0, True)
        assert sub_img[-40:].any(), "el subtítulo no se dibujó"
        arriba = np.zeros((ALTO, ANCHO, 3), np.uint8)
        vivo.dibujar(arriba, 2.0, False, {"tam": "grande", "pos": "arriba", "contraste": True})
        assert arriba[:40].any() and not arriba[-40:].any(), "subtítulo arriba no se dibujó"
        vivo.aplicar_ritmo(2)
        assert vivo.seg.p["quieta_frames"] == 6 and vivo.seg.p["ausente_frames"] == 5
        print("Subtítulos OK: última seña falsa =",
              (vivo.ultima[0], f"{vivo.ultima[1]:.2f}") if vivo.ultima else "(suprimida como «nada»)",
              "| Pillow:", subtitulos.HAY_PILLOW)
        # exportar: sesión corta (video + .srt) y archivo de OBS en carpeta temporal
        tmp = Path(tempfile.mkdtemp(prefix="senas_selftest_"))
        try:
            ses = exportar.Sesion(tmp)
            ses.iniciar(0.0)
            for i in range(20):
                ses.cuadro(i / 30, sub_img, "Hola" if i >= 5 else "")
            mp4, srt = ses.detener(20 / 30)
            assert mp4.stat().st_size > 0 and "Hola" in srt.read_text(encoding="utf-8-sig")
            obs = exportar.EscritorTexto(tmp / "obs.txt")
            obs.escribir("Hola")
            assert (tmp / "obs.txt").read_text(encoding="utf-8") == "Hola"
            print("Exportar OK:", mp4.name, srt.name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.root.update()
        self.show_frame(item["frame"])
        self.root.update()
        assert self._photo is not None
        # cambio de idioma de la interfaz en vivo (se reconstruye y no se rompe)
        previo = i18n.idioma()
        i18n.set_idioma("en")
        self._reconstruir()
        self.root.update()
        i18n.set_idioma(previo)
        self._reconstruir()
        self.root.update()
        # one vocabulary -> no picker; teach window opens, walks through its pages and closes (no camera)
        assert (self.combo_vocab is None) == (len(lengua.vocabularios()) < 2)
        tmp = Path(tempfile.mkdtemp(prefix="senas_selftest_"))
        previas = ensenar.CARPETA_CAPA, ensenar.CARPETA_TOMAS, self.start
        ensenar.CARPETA_CAPA, ensenar.CARPETA_TOMAS = tmp / "capa", tmp / "tomas"
        self.start = lambda: None  # never open the camera here
        try:
            self.abrir_ensenar()
            v = self.ventana
            v.var_palabra.set("agua")
            v.seguir_palabra()
            self.root.update()
            assert v.pagina == "grabar" and v.quiere_camara
            item4 = None
            with capture.create_holistic(0) as holistic:
                item4 = process_and_draw(holistic, black.copy(), self.flags(), 0.0,
                                         opciones={"captura": self._capturar})
            assert len(self.tomar_cuadros()) == 1 and self.ensenando
            v.mostrar(item4["frame"])
            v.pagina_mis()
            self.root.update()
            self.cerrar_ensenar()
            assert self.ventana is None and not self.ensenando
        finally:
            ensenar.CARPETA_CAPA, ensenar.CARPETA_TOMAS, self.start = previas
            shutil.rmtree(tmp, ignore_errors=True)
        print("Teach window OK")
        print("SELFTEST OK")
        self.root.after(1500, self.on_close)


def main() -> None:
    rendimiento.velocidad_completa()  # Windows efficiency mode made the subtitles 4x slower
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="prueba sin abrir la cámara")
    ap.add_argument("--ocultar-rostro", action="store_true", help="arranca con la máscara activada")
    ap.add_argument("--iniciar", action="store_true", help="abre la cámara al arrancar")
    args = ap.parse_args()
    copia = None if args.selftest else datos.migrar(RAIZ)  # before reading the settings
    tema.nitidez()  # before Tk exists
    root = tk.Tk()
    root.geometry(f"{tema.px(root, 1100)}x{tema.px(root, 640)}")
    root.state("zoomed")  # maximizada: se ajusta a la pantalla sin quedar bajo la barra de tareas
    app = App(root, guardar_ajustes=not args.selftest)  # la prueba no toca ajustes.json
    if args.ocultar_rostro:
        app.hide_var.set(True)
        app.on_hide()   # antes de iniciar: el hilo nace ya con la máscara
    if args.iniciar and not args.selftest:
        root.after(300, app.start)
    if copia and (copia["sin_carpeta"] or copia["fallos"]):
        clave = "d.no_folder" if copia["sin_carpeta"] else "d.copy_failed"
        root.after(500, lambda: messagebox.showwarning(tr("d.title"), tr(clave)))
    fallo: list[BaseException] = []
    if args.selftest:
        def probar() -> None:
            try:
                app.selftest()
            except BaseException as exc:  # without this the window stays open forever
                fallo.append(exc)
                app.on_close()
                raise
        root.after(200, probar)
    root.mainloop()
    if fallo:
        sys.exit(1)


if __name__ == "__main__":
    main()
