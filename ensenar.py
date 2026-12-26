"""«Teach a sign» / «Enseñar una seña»: type the word, sign it a few times, done.

Three parts:
- `Toma`: state machine of ONE recording (countdown, record, stop when the hands rest). No Tk, no camera.
- `Almacen`: your own copy of the takes (mis_senas/tomas/), only needed to share them later.
- `Ventana`: the step by step window. It gets landmark frames through `alimentar(arr, t)`.

The recognition itself lives in personal.CapaPersonal. Nothing here sends anything.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import tkinter as tk
import zipfile
from datetime import date
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

import cv2
import numpy as np

import datos
import donar
import exportar
import i18n
import landmarks
import lengua
import respaldo
import segmentador
import selector
import tema
from i18n import tr

RAIZ = Path(__file__).resolve().parent
SALIDAS = datos.salidas(RAIZ)
CARPETA_CAPA: Path | None = None    # None = datos.MIS_SENAS (the user folder, see datos.py)
CARPETA_TOMAS: Path | None = None   # None = <signs folder>/tomas

N_TOMAS, MIN_TOMAS = 5, 3
CUENTA_S = 3.0        # visual 3-2-1 before a take the user starts
CUENTA_AUTO_S = 1.0   # countdown before a take that starts by itself
BAJAR_S = 0.5         # hands down or out of view this long before the next take
ESPERA_MAX_S = 6.0    # hands never came down: wait for the Record button
MAX_S = 5.0           # longest take
REPOSO_S = 0.35       # wrist seen below the hips this long -> stop
SIN_MANO_S = 0.6      # hand not detected this long -> stop (longer: detection flickers for a few frames)
# Do not shorten: real takes had pauses of about 1 s BEFORE the movement, a shorter value would cut the sign.
QUIETA_S = 1.2        # hands still this long (after moving) -> stop
MIN_MANO = 5          # frames with a raised hand before auto-stop may happen
MIN_MOVIDOS = 5       # moving frames before "still" may stop the take
MIN_CUADROS = 8       # shorter than this is not a sign
AVISO_SIN_MANOS_S = 1.0



def carpeta_senas() -> Path:
    return Path(CARPETA_CAPA or datos.MIS_SENAS)


def nueva_capa() -> Any:
    """A personal.CapaPersonal, or None if it cannot be created."""
    try:
        import personal

        class Capa(personal.CapaPersonal):
            def _propia(self, d: Path) -> bool:
                # folders from a newer version are left alone; «tomas» is not a word
                return d.name != "tomas" and datos.formato_de(d) <= datos.FORMATO and super()._propia(d)

        return Capa(carpeta_senas())
    except Exception as exc:  # missing module or model
        print("Personal signs not available:", exc)
        return None


# ====================================================================== one take
class Toma:
    """lista -> cuenta -> grabando -> hecha | fallo. Feed it with `actualizar(frame or None, t)`."""

    def __init__(self) -> None:
        self.cancelar()

    def cancelar(self) -> None:
        self.estado = "lista"
        self.cuenta = 0
        self.motivo = ""                       # "sin_manos" | "corta" | "sin_camara"
        self.seq: np.ndarray | None = None
        self.tiempos: list[float] = []
        self.sin_manos = False                 # show the "I can't see your hands" hint
        self._cuadros: list[tuple[np.ndarray, float, bool, bool]] = []  # frame, t, raised, moving
        self._medidor = segmentador.Segmentador()
        self._t0 = 0.0
        self._vista_mano: float | None = None
        self._reposo_desde: float | None = None   # not raised (below the hips or not detected)
        self._abajo_desde: float | None = None    # seen below the hips
        self._cuenta_s = CUENTA_S
        self._quieta_desde: float | None = None
        self._arriba = 0
        self._movidos = 0

    @property
    def ocupada(self) -> bool:
        return self.estado in ("cuenta", "grabando")

    def iniciar(self, t: float, cuenta: float = CUENTA_S) -> bool:
        if self.ocupada:
            return False
        self.cancelar()
        self.estado, self._t0, self.cuenta, self._cuenta_s = "cuenta", t, math.ceil(cuenta), cuenta
        return True

    def actualizar(self, frame: np.ndarray | None, t: float) -> str:
        """`frame` = (543,3) or None when only time passes."""
        if not self.ocupada:
            return self.estado
        hay = arriba = movida = False
        if frame is not None:
            hay, sobre, vel, pts = self._medidor._medir(frame)  # same rules as the live subtitles
            self._medidor._prev_manos = pts
            arriba = bool(hay and sobre)
            movida = bool(hay and vel > segmentador.VEL_QUIETA)
            if hay or self._vista_mano is None:
                self._vista_mano = t
            self.sin_manos = not hay and t - self._vista_mano >= AVISO_SIN_MANOS_S
        if self.estado == "cuenta":
            quedan = self._cuenta_s - (t - self._t0)
            if quedan > 0:
                self.cuenta = max(1, math.ceil(quedan))
                return self.estado
            self.estado, self._t0, self.cuenta = "grabando", t, 0
        if frame is not None:
            self._cuadros.append((np.array(frame, np.float32), t, arriba, movida))
            self._arriba += arriba
            self._movidos += movida and arriba
            empezo = self._arriba >= MIN_MANO
            self._reposo_desde = None if arriba else (self._reposo_desde or t)
            self._abajo_desde = (self._abajo_desde or t) if hay and not arriba else None
            self._quieta_desde = (self._quieta_desde or t) if arriba and not movida else None
            if empezo and ((self._abajo_desde is not None and t - self._abajo_desde >= REPOSO_S)
                           or (self._reposo_desde is not None and t - self._reposo_desde >= SIN_MANO_S)):
                return self.detener(t)
            if (empezo and self._movidos >= MIN_MOVIDOS and self._quieta_desde is not None
                    and t - self._quieta_desde >= QUIETA_S):
                return self.detener(t)
        if t - self._t0 >= MAX_S:
            return self.detener(t)
        return self.estado

    def detener(self, t: float) -> str:
        """Ends the recording (automatic or the Stop button). Trims the rest before and after."""
        if self.estado == "cuenta":
            self.cancelar()
            return self.estado
        if self.estado != "grabando":
            return self.estado
        c = self._cuadros
        arriba = [i for i, x in enumerate(c) if x[2]]
        self.estado = "fallo"
        if len(arriba) < MIN_MANO:
            self.motivo = "sin_manos" if c else "sin_camara"
            return self.estado
        movidos = [i for i in arriba if c[i][3]]
        ini, ult = arriba[0], (movidos[-1] if movidos else arriba[-1])
        # keep a little after the last movement, and at least one second (held signs)
        fin = ult
        while fin < arriba[-1] and (c[fin][1] - c[ult][1] < 0.4 or c[fin][1] - c[ini][1] < 1.0):
            fin += 1
        tramo = c[max(ini - 2, 0):fin + 1]
        if len(tramo) < MIN_CUADROS:
            self.motivo = "corta"
            return self.estado
        if np.mean([landmarks.hay_mano(x[0]) for x in tramo]) < 0.5:
            self.motivo = "sin_manos"
            return self.estado
        self.seq = np.stack([x[0] for x in tramo])
        self.tiempos = [x[1] - tramo[0][1] for x in tramo]
        self.estado = "hecha"
        return self.estado


# ====================================================================== takes on disk
class Almacen:
    """One .npz per taught sign: landmarks with only 8 face points, plus the variant note."""

    def __init__(self, carpeta: Path | None = None) -> None:
        self.carpeta = Path(carpeta or CARPETA_TOMAS or datos.MIS_SENAS / "tomas")

    def ruta(self, sid: object) -> Path:
        # the id comes from outside: hash it so it can never become a path
        return self.carpeta / (hashlib.sha256(str(sid).encode("utf-8")).hexdigest()[:24] + ".npz")

    def guardar(self, sid: object, tomas: list, variante: str) -> None:
        self.carpeta.mkdir(parents=True, exist_ok=True)
        meta = {"variante": variante, "formato": datos.FORMATO}
        matrices: dict[str, np.ndarray] = {"meta": np.array(json.dumps(meta))}
        for i, (seq, t) in enumerate(tomas):
            matrices[f"s{i:02d}"] = donar.quitar_cara(seq)
            matrices[f"t{i:02d}"] = np.asarray(t, np.float32)
        tmp = self.ruta(sid).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **matrices)
        os.replace(tmp, self.ruta(sid))

    def cargar(self, sid: object) -> tuple[list, str] | None:
        try:
            with np.load(self.ruta(sid), allow_pickle=False) as z:
                tomas = [(z[k], [float(x) for x in z["t" + k[1:]]]) for k in sorted(z.files) if k.startswith("s")]
                meta = json.loads(str(z["meta"]))
                if meta.get("formato", 1) != datos.FORMATO:
                    return None
                return tomas, str(meta.get("variante", ""))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile):
            return None

    def borrar(self, sid: object) -> None:
        self.ruta(sid).unlink(missing_ok=True)


def sugerencias(escrito: str, palabras: list[tuple[str, str]], propias: list[str], maximo: int = 6) -> list[str]:
    """Words that start with (then contain) what was typed, in EN or ES, ignoring accents."""
    def plano(s: str) -> str:
        import unicodedata
        return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    q = plano(donar.limpiar_texto(escrito, donar.MAX_PALABRA))
    if not q:
        return []
    ui = i18n.idioma()
    pares = [(p, "") for p in propias] + [((es, en) if ui == "es" else (en, es)) for en, es in palabras]
    res: list[tuple[int, str]] = []
    vistos: set[str] = set()
    for a, b in pares:
        for w in (a, b):
            if w and q in plano(w) and plano(w) not in vistos:
                vistos.add(plano(w))
                res.append((0 if plano(w).startswith(q) else 1, w))
                break
    return [w for _, w in sorted(res, key=lambda x: (x[0], len(x[1]), x[1].lower()))[:maximo]]


def vocabulario_en_es(cfg: dict) -> list[tuple[str, str]]:
    """[(english, spanish)] of the words the app already knows."""
    return [(d.get("en", k), d.get("es", "")) for k, d in lengua._etiquetas(cfg).items()]


# ====================================================================== skeleton drawing
_DEDOS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
          (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
_CUERPO = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24)]


def dibujar_esqueleto(lienzo: tk.Canvas, f: np.ndarray, w: int, h: int) -> None:
    """One frame (543,3) as lines and dots, mirrored like the camera preview. No video."""
    lienzo.delete("all")

    def xy(i: int):
        p = f[i]
        return ((1 - float(p[0])) * w, float(p[1]) * h) if np.isfinite(p[:2]).all() else None

    def lineas(inicio: int, pares, color: str, grosor: int) -> None:
        for a, b in pares:
            pa, pb = xy(inicio + a), xy(inicio + b)
            if pa and pb:
                lienzo.create_line(*pa, *pb, fill=color, width=grosor)

    lineas(landmarks.POSE.start, _CUERPO, tema.BODY_LINE, 3)
    for inicio, color in ((landmarks.LHAND.start, tema.HAND_LEFT), (landmarks.RHAND.start, tema.HAND_RIGHT)):
        lineas(inicio, _DEDOS, color, 3)
    for i in donar.features.CARA:
        p = xy(i)
        if p:
            lienzo.create_oval(p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3, fill=tema.STAGE_TEXT, outline="")


# ====================================================================== window
class Ventana(tk.Toplevel):
    """`host` is the app: running, start(), stop_por_ensenar(), probar(), capa_cambiada(),
    tomar_cuadros(), ensenar_cerrado(), cfg."""

    VISTA = (400, 300)

    def __init__(self, host: Any, master: tk.Misc, pagina: str = "palabra") -> None:
        super().__init__(master)
        self.host = host
        self.title(f"SeeMyWords - {tr('e2.title')}")
        tema.aplicar(self)
        self.configure(bg=tema.BG)
        tema.barra_titulo(self)
        self.VISTA = (tema.px(self, 400), tema.px(self, 300))
        self._vista_max = self.VISTA
        alto = min(tema.px(self, 760), self.winfo_screenheight() - 90)
        ancho = min(tema.px(self, 860), self.winfo_screenwidth() - 60)
        self.geometry(f"{ancho}x{alto}+40+10")
        self.minsize(640, 480)
        self.capa = nueva_capa()
        self.almacen = Almacen()
        self.toma = Toma()
        self.palabra, self.variante = "", ""
        self.tomas: list[tuple[np.ndarray, list[float]]] = []
        self.pendiente: tuple[np.ndarray, list[float]] | None = None
        self.sid: Any = None
        self.pagina = ""
        # recording page: "" the user starts each take; then by itself: "espera" (hands down), "toma",
        # "pausa", "completo" (all takes done)
        self.fase = ""
        self.repitiendo = False
        self.encendio_camara = False
        self._foto: tk.PhotoImage | None = None
        self._ultimo_cuadro = 0.0
        self._tareas: dict[str, str] = {}
        self._estilo()
        self._marco()
        self.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.bind("<Escape>", lambda _e: self.cerrar())
        self.bind("<space>", self._barra)
        self.bind("<Return>", self._intro)
        self.bind("<MouseWheel>", lambda e: self._lienzo.yview_scroll(int(-e.delta / 120), "units"))
        self.bind("<FocusIn>", self._ver_foco)
        (self.pagina_mis if pagina == "mis" else self.pagina_palabra)()
        self._tic()

    # ---------- frame, style, helpers ----------
    def _px(self, n: float) -> int:
        return tema.px(self, n)

    def _estilo(self) -> None:
        tema.aplicar(self).botones(ensenar=True)
        st = ttk.Style(self)
        st.configure("E.TFrame", background=tema.BG)
        for nombre, tam, color, fuerte in (("E.TLabel", 13, tema.TEXT, False), ("ETit.TLabel", 22, tema.TEXT, True),
                                           ("ESub.TLabel", 11, tema.SOFT, False),
                                           ("EAviso.TLabel", 13, tema.WARN, True),
                                           ("EEstado.TLabel", 28, tema.TEXT, True),
                                           ("EPuntos.TLabel", 20, tema.ACCENT_TEXT, False)):
            st.configure(nombre, background=tema.BG, foreground=color, font=tema.fuente(tam, fuerte))

    def _marco(self) -> None:
        self._lienzo = tk.Canvas(self, bg=tema.BG, highlightthickness=0)
        barra = ttk.Scrollbar(self, orient="vertical", command=self._lienzo.yview)
        self._lienzo.pack(side="left", fill="both", expand=True)
        self.cuerpo = ttk.Frame(self._lienzo, style="E.TFrame", padding=(self._px(24), self._px(16)))
        item = self._lienzo.create_window((0, 0), window=self.cuerpo, anchor="nw")
        self._ancho = self._px(760)     # text wraps at the window width
        self._envueltos: list[tuple[tk.Widget, int]] = []   # (widget, margin around it)

        def ancho(e: tk.Event) -> None:
            self._lienzo.itemconfigure(item, width=e.width)
            self._ancho = max(e.width - self._px(56), self._px(200))
            for w, margen in self._envueltos:
                if w.winfo_exists():
                    w.configure(wraplength=self._ancho - margen)

        self._lienzo.bind("<Configure>", ancho)
        tema.zona_scroll(self._lienzo, barra, self.cuerpo)

    def _envolver(self, w: tk.Widget, margen: int = 0) -> None:
        self._envueltos.append((w, margen))
        w.configure(wraplength=self._ancho - margen)

    def _ver_foco(self, e: tk.Event) -> None:
        tema.ver_foco(self._lienzo, self.cuerpo, e.widget)

    def _limpiar(self, pagina: str) -> ttk.Frame:
        self.pagina = pagina
        self.fase = ""
        self._parar_repeticion()
        for w in self.cuerpo.winfo_children():
            w.destroy()
        self._envueltos.clear()
        self._lienzo.yview_moveto(0)
        return self.cuerpo

    def texto(self, padre: tk.Misc, t: str, estilo: str = "E.TLabel", **pack) -> ttk.Label:
        lb = ttk.Label(padre, text=t, style=estilo, justify="left")
        self._envolver(lb, self._px(32) if "Card." in estilo else 0)
        lb.pack(**{"anchor": "w", "pady": 4, **pack})
        return lb

    def boton(self, padre: tk.Misc, t: str, orden, estilo: str = "E.TButton", **pack) -> ttk.Button:
        b = ttk.Button(padre, text=t, command=orden, style=estilo)
        b.pack(**{"side": "left", "padx": (0, self._px(6)), "pady": 2, **pack})
        return b

    def marca(self, padre: tk.Misc, t: str, var: tk.Variable, orden, valor: str | None = None,
              fondo: str | None = None) -> tk.Widget:
        """Checkbox, or radio button if `valor` is given. Classic Tk: empty really looks empty."""
        vacia, puesta = tema.aplicar(self).marcas[valor is not None]
        fondo = fondo or tema.BG
        opciones = dict(text=t, variable=var, command=orden, font=tema.fuente(12), bg=fondo, fg=tema.TEXT,
                        activebackground=fondo, activeforeground=tema.HOVER_TEXT, selectcolor=fondo,
                        image=vacia, selectimage=puesta, tristateimage=vacia, compound="left",
                        indicatoron=False, bd=0, relief="flat", offrelief="flat", overrelief="flat",
                        highlightthickness=2, highlightbackground=fondo, highlightcolor=tema.FOCUS,
                        anchor="w", justify="left")
        if valor is None:
            w = tk.Checkbutton(padre, **opciones)
        else:
            w = tk.Radiobutton(padre, value=valor, tristatevalue="?", **opciones)
        if valor is None:
            self._envolver(w, self._px(60))
        return w

    def fila(self, padre: tk.Misc, estilo: str = "E.TFrame", **pack) -> ttk.Frame:
        f = ttk.Frame(padre, style=estilo)
        f.pack(**{"anchor": "w", "fill": "x", "pady": 6, **pack})
        return f

    def entrada(self, padre: tk.Misc, var: tk.StringVar, tam: int, ancho: int) -> ttk.Entry:
        e = ttk.Entry(padre, textvariable=var, font=tema.fuente(tam), width=ancho, style="Campo.TEntry")
        e.pack(anchor="w", pady=4)
        return e

    def _barra(self, e: tk.Event) -> None:
        # buttons and text boxes already use the space bar themselves
        if self.pagina == "grabar" and not isinstance(e.widget, (ttk.Button, tk.Entry)):
            self.pulsar_grabar()

    def _intro(self, e: tk.Event) -> None:
        if isinstance(e.widget, ttk.Button) and self.bind_class("TButton", "<Return>"):
            return  # the app already presses buttons with Enter: twice would undo it
        if isinstance(e.widget, (ttk.Button, tk.Checkbutton, tk.Radiobutton)):
            e.widget.invoke()

    def cerrar(self) -> None:
        for tarea in self._tareas.values():
            self.after_cancel(tarea)
        self._tareas.clear()
        self.toma.cancelar()
        self._soltar_camara()
        self.destroy()
        self.host.ensenar_cerrado()

    def _soltar_camara(self) -> None:
        if self.encendio_camara:
            self.encendio_camara = False
            self.host.stop_por_ensenar()

    @property
    def quiere_camara(self) -> bool:
        return self.pagina == "grabar"

    # ---------- step 1: the word ----------
    def pagina_palabra(self) -> None:
        self._soltar_camara()
        c = self._limpiar("palabra")
        self.texto(c, tr("e2.q_word"), "ETit.TLabel")
        self.texto(c, tr("e2.q_word_help"), "ESub.TLabel")
        self.var_palabra = tk.StringVar(value=self.palabra)
        self.ent_palabra = self.entrada(c, self.var_palabra, 24, 30)
        caja = tema.tarjeta(c, estilo="E.Tarjeta.TFrame")
        caja.pack(anchor="w", pady=(0, 10))
        self.lista = tk.Listbox(caja, height=6, width=34, font=tema.fuente(13), bg=tema.CARD, fg=tema.TEXT,
                                selectbackground=tema.SEL, selectforeground=tema.SEL_INK, relief="flat", bd=0,
                                highlightthickness=2, highlightbackground=tema.CARD, highlightcolor=tema.FOCUS,
                                exportselection=False, activestyle="underline")
        self.lista.pack()
        self.texto(c, tr("e2.q_variant"), pady=(8, 2))
        self.var_variante = tk.StringVar(value=self.variante)
        self.entrada(c, self.var_variante, 14, 56)
        self.lbl_falta = self.texto(c, "", "EAviso.TLabel")
        f = self.fila(c)
        self.boton(f, tr("e2.next"), self.seguir_palabra, "EGo.TButton")
        self.boton(f, tr("e2.my_signs"), self.pagina_mis)
        self.boton(f, tr("e2.cancel"), self.cerrar)

        self._vocab = vocabulario_en_es(self.host.cfg)
        propias = [str(p["palabra"]) for p in self._palabras_capa()]

        def filtrar(*_):
            self.lista.delete(0, "end")
            for s in sugerencias(self.var_palabra.get(), self._vocab, propias):
                self.lista.insert("end", s)

        def elegir(_e=None):
            sel = self.lista.curselection()
            if sel:
                self.var_palabra.set(self.lista.get(sel[0]))
                self.ent_palabra.focus_set()
                self.ent_palabra.icursor("end")

        def bajar(_e=None):
            if self.lista.size():
                self.lista.focus_set()
                self.lista.selection_clear(0, "end")
                self.lista.selection_set(0)
                self.lista.activate(0)
            return "break"

        self.var_palabra.trace_add("write", filtrar)
        self.ent_palabra.bind("<Down>", bajar)
        self.ent_palabra.bind("<Return>", lambda _e: self.seguir_palabra())
        self.lista.bind("<ButtonRelease-1>", elegir)
        self.lista.bind("<Return>", lambda _e: (self.lista.selection_clear(0, "end"),
                                                self.lista.selection_set("active"), elegir()))
        filtrar()
        self.ent_palabra.focus_set()

    def seguir_palabra(self) -> None:
        palabra = donar.limpiar_texto(self.var_palabra.get(), donar.MAX_PALABRA).lstrip("_").strip()
        if not palabra:
            self.lbl_falta.configure(text="⚠ " + tr("e2.need_word"))
            self.ent_palabra.focus_set()
            return
        if palabra != self.palabra:
            self.tomas = []
        self.palabra = palabra
        self.variante = donar.limpiar_texto(self.var_variante.get())
        self.pagina_grabar()

    # ---------- step 2: record ----------
    def pagina_grabar(self, aviso: str = "") -> None:
        self.toma.cancelar()
        self.pendiente = None
        self.repitiendo = False
        c = self._limpiar("grabar")
        if len(self.tomas) >= N_TOMAS:
            self.fase = "completo"
        self.texto(c, tr("e2.sign_it", w=self.palabra, n=N_TOMAS), "ETit.TLabel")
        self.lbl_puntos = self.texto(c, "", "EPuntos.TLabel", pady=0)
        self.lbl_estado = self.texto(c, "", "EEstado.TLabel", pady=2)
        self.lbl_aviso = self.texto(c, "", "EAviso.TLabel", pady=2)
        # buttons above the picture: always in sight, also in a short window
        f = self.fila(c)
        self.btn_grabar = ttk.Button(f, command=self.pulsar_grabar)
        self.btn_repetir = ttk.Button(f, text=tr("e2.repeat"), command=self.repetir, style="E.TButton")
        self.btn_terminar = ttk.Button(f, text=tr("e2.finish"), command=self._pulsar_terminar)
        self.btn_atras = ttk.Button(f, text=tr("e2.back"), command=self.pagina_palabra, style="E.TButton")
        self._botones: tuple = ()
        self.caja_camara: selector.Caja | None = None  # built only if the camera has a problem
        self._caja_puesta: tuple | None = None
        # smaller picture in a short window
        alto = self.winfo_height() if self.winfo_height() > 1 else self._px(760)
        alto = max(min(alto - self._px(290), self._vista_max[1]), self._px(150))
        self.VISTA = (alto * 4 // 3, alto)
        marco = tk.Frame(c, width=self.VISTA[0] + 12, height=self.VISTA[1] + 12, bg=tema.PANEL)
        marco.pack(anchor="w", pady=4)
        marco.pack_propagate(False)
        self.marco_video = marco
        self.video = tk.Label(marco, text=tr("e2.camera_wait"), bg=tema.STAGE, fg=tema.STAGE_SOFT,
                              font=tema.fuente(12), wraplength=self.VISTA[0] - 40)
        self.video.pack(fill="both", expand=True, padx=6, pady=6)
        self.lienzo_rep = tk.Canvas(marco, width=self.VISTA[0], height=self.VISTA[1], bg=tema.STAGE,
                                    highlightthickness=0)
        self.texto(c, tr("e2.record_help"), "ESub.TLabel")
        self._mensaje = aviso
        self._pintar()
        (self.btn_terminar if self.fase == "completo" else self.btn_grabar).focus_set()
        if not self.host.running:
            self.encendio_camara = True
            self.host.start()

    def _puntos(self) -> str:
        n = len(self.tomas)
        return " ".join("●" if i < n else "○" for i in range(N_TOMAS)) + "   " + tr("e2.count", a=n, b=N_TOMAS)

    def pulsar_grabar(self, t: float | None = None) -> None:
        """The main button (and the space bar): Record / Stop, or Pause / Continue between takes."""
        if self.pagina != "grabar" or self.fase == "completo":
            return
        t = time.perf_counter() if t is None else t
        if self.host.running and getattr(self.host, "problema", None) == "sin_imagen":
            return  # nothing to record: the box offers another camera
        if self.fase in ("espera", "toma"):
            self.pausar()
        elif self.fase == "pausa":
            self._esperar(t)
        elif self.toma.ocupada:
            self.toma.detener(t)
            self._tras_toma(t)
        else:
            if not self.host.running:
                self.encendio_camara = True
                self.host.start()
            self.btn_grabar.focus_set()
            self._empezar(t, CUENTA_S)

    def _empezar(self, t: float, cuenta: float) -> None:
        self.toma.iniciar(t, cuenta)
        self._ultimo_cuadro = t
        self._mensaje = ""
        self._pintar()

    def pausar(self) -> None:
        """A take in progress is thrown away; the ones already saved stay."""
        self.toma.cancelar()
        self.fase = "pausa"
        self._pintar()

    def repetir(self, t: float | None = None) -> None:
        """Removes only the last take and records it again."""
        if self.pagina != "grabar" or not self.tomas or self.repitiendo or self.toma.estado == "grabando":
            return
        self.tomas.pop()
        self.repitiendo = True
        self.toma.cancelar()
        self.btn_grabar.configure(text=tr("e2.pause"))
        self._esperar(time.perf_counter() if t is None else t)
        self.btn_grabar.focus_set()

    def _esperar(self, t: float) -> None:
        """Between takes: the next one starts when the hands have come down."""
        self.fase = "espera"
        self._mensaje = ""
        self._medidor = segmentador.Segmentador()
        self._espera_desde = t
        self._abajo_desde: float | None = None
        self._mirado: float | None = None
        self._pintar()

    def _mirar_manos(self, arr: np.ndarray | None, t: float) -> None:
        if arr is not None:
            hay, sobre = self._medidor._medir(arr)[:2]
            hueco = self._mirado is not None and t - self._mirado > BAJAR_S  # no picture: does not count
            self._mirado = t
            if hay and sobre:
                self._abajo_desde = None
            elif self._abajo_desde is None or hueco:
                self._abajo_desde = t
            elif t - self._abajo_desde >= BAJAR_S:
                self.fase = "toma"
                self._empezar(t, CUENTA_AUTO_S)
                return
        if t - self._espera_desde > ESPERA_MAX_S:
            self._a_mano(tr("e2.hands_up"))

    def _a_mano(self, mensaje: str) -> None:
        """Stops going by itself and waits for the Record button."""
        self.toma.cancelar()
        self.fase = ""
        self._mensaje = mensaje
        self._pintar()

    def alimentar(self, arr: np.ndarray | None, t: float) -> None:
        """One frame of landmarks from the camera (or None: only time passed)."""
        if self.pagina != "grabar":
            return
        if not self.host.running and (self.toma.ocupada or self.fase in ("espera", "pausa")):
            self._a_mano(tr("e2.camera_off"))  # the camera was stopped: nothing keeps recording
            return
        if self.fase == "espera":
            self._mirar_manos(arr, t)
            return
        if not self.toma.ocupada:
            return
        if arr is not None:
            self._ultimo_cuadro = t
        self.toma.actualizar(arr, t)
        if self.toma.ocupada and arr is None and t - self._ultimo_cuadro > 8:  # no camera
            self.toma.estado, self.toma.motivo = "fallo", "sin_camara"
        self._tras_toma(t)

    def _tras_toma(self, t: float) -> None:
        if self.toma.estado == "hecha":
            toma = (self.toma.seq, self.toma.tiempos)
            self.toma.cancelar()
            if self._diferente(toma[0]):  # an odd take stops here: the user decides
                self.pendiente = toma
                self.pagina_revisar()
            else:
                self._conservar(toma, t)
        elif self.toma.estado == "fallo":  # a bad take never goes on by itself
            self._a_mano("⚠ " + tr(f"e2.fail.{self.toma.motivo}"))
        elif self.toma.estado == "lista":  # stopped during the countdown
            self._a_mano("")
        else:
            self._pintar()

    def _conservar(self, toma: tuple[np.ndarray, list[float]], t: float) -> None:
        """Keeps a good take (in memory only) and gets ready for the next one."""
        self.tomas.append(toma)
        self.repitiendo = False
        if len(self.tomas) < N_TOMAS:
            self._esperar(t)
            return
        self.fase = "completo"
        self._completo_desde = time.perf_counter()
        self._pintar()
        self.btn_terminar.focus_set()

    def _pulsar_terminar(self) -> None:
        # a space bar meant for Pause, pressed just as the last take ended, must not save
        if self.fase != "completo" or time.perf_counter() - getattr(self, "_completo_desde", 0.0) > 0.8:
            self.terminar()

    def _pintar(self) -> None:
        """Texts, buttons and picture of the recording page for the current state."""
        if self.pagina != "grabar":
            return
        fase, estado, n = self.fase, self.toma.estado, len(self.tomas)
        guardada = tr("e2.redo") if self.repitiendo else tr("e2.saved", a=n, b=N_TOMAS)
        aviso = self._mensaje
        if estado == "cuenta":
            titulo = tr("e2.get_ready", n=self.toma.cuenta)
            aviso = guardada if fase == "toma" else ""
        elif estado == "grabando":
            titulo, aviso = "● " + tr("e2.recording"), ""
        elif fase == "espera":
            titulo, aviso = guardada, tr("e2.lower")
        elif fase == "pausa":
            titulo, aviso = tr("e2.paused"), guardada
        elif fase == "completo":
            titulo, aviso = guardada, tr("e2.all_done")
        else:
            titulo = tr("e2.ready")
        if self.toma.ocupada and self.toma.sin_manos:
            aviso = "⚠ " + tr("e2.fail.sin_manos")
        self.lbl_puntos.configure(text=self._puntos())
        self.lbl_estado.configure(text=titulo)
        self.lbl_aviso.configure(text=aviso)
        self.marco_video.configure(bg=tema.RECORDING if estado == "grabando" else tema.PANEL)

        if fase in ("espera", "toma"):
            principal = (tr("e2.pause"), "EGo.TButton")
        elif fase == "pausa":
            principal = (tr("e2.continue"), "EGo.TButton")
        else:
            principal = (tr("e2.stop") if self.toma.ocupada else tr("e2.record"), "ERec.TButton")
        self.btn_grabar.configure(text=principal[0], style=principal[1])
        self.btn_repetir.configure(state="disabled" if self.repitiendo or estado == "grabando" else "normal")
        self.btn_terminar.configure(style="EGo.TButton" if fase in ("", "completo") else "E.TButton")
        botones = tuple(b for b, ver in ((self.btn_grabar, fase != "completo"),
                                         (self.btn_repetir, bool(fase)),
                                         (self.btn_terminar, n >= MIN_TOMAS),
                                         (self.btn_atras, True)) if ver)
        if botones != self._botones:
            self._botones = botones
            for b in (self.btn_grabar, self.btn_repetir, self.btn_terminar, self.btn_atras):
                b.pack_forget()
            for b in botones:
                b.pack(side="left", padx=(0, self._px(6)), pady=2)

        # between takes the picture shows the last one again; the camera comes back to record
        repasar = bool(n) and not self.repitiendo and (fase in ("espera", "pausa", "completo")
                                                       or (fase == "toma" and estado == "cuenta"))
        if repasar and "repeticion" not in self._tareas:
            self.video.pack_forget()
            self.lienzo_rep.pack(padx=6, pady=6)
            self._repetir_toma(self.lienzo_rep, *self.tomas[-1], tr("e2.replay"))
        elif not repasar and self.lienzo_rep.winfo_manager():
            self._parar_repeticion()
            self.lienzo_rep.pack_forget()
            self.video.pack(fill="both", expand=True, padx=6, pady=6)

    def _repetir_toma(self, lienzo: tk.Canvas, seq: np.ndarray, tiempos: list[float], rotulo: str = "",
                      i: int = 0) -> None:
        w, h = self.VISTA
        dibujar_esqueleto(lienzo, seq[i], w, h)
        if rotulo:
            lienzo.create_text(10, 8, text=rotulo, anchor="nw", fill=tema.STAGE_SOFT, font=tema.fuente(11))
        paso = (tiempos[i + 1] - tiempos[i]) if i + 1 < len(seq) else 0.7  # short pause at the end
        self._tareas["repeticion"] = self.after(max(int(paso * 1000), 20), self._repetir_toma, lienzo, seq,
                                                tiempos, rotulo, (i + 1) % len(seq))

    def _parar_repeticion(self) -> None:
        if "repeticion" in self._tareas:
            self.after_cancel(self._tareas.pop("repeticion"))

    def mostrar(self, frame: np.ndarray) -> None:
        """Mirrored camera preview (already masked by the app if the user hides the face)."""
        if self.pagina != "grabar":
            return
        h, w = frame.shape[:2]
        k = min(self.VISTA[0] / w, self.VISTA[1] / h)
        chico = cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        datos = f"P6 {chico.shape[1]} {chico.shape[0]} 255\n".encode() + cv2.cvtColor(chico, cv2.COLOR_BGR2RGB).tobytes()
        self._foto = tk.PhotoImage(master=self, data=datos, format="PPM")
        self.video.configure(image=self._foto, text="")

    def _tic(self) -> None:
        for arr, t in self.host.tomar_cuadros():
            self.alimentar(arr, t)
        self.alimentar(None, time.perf_counter())
        if self.pagina == "grabar" and not self.host.running:
            self._foto = None
            self.video.configure(image="", text=tr("e2.camera_off"))
        self._pintar_problema()
        self._tareas["tic"] = self.after(30, self._tic)

    def _pintar_problema(self) -> None:
        """No picture, or always the same one: say it here, with a chooser. Saved takes stay."""
        if self.pagina != "grabar":
            return
        ver = getattr(self.host, "problema", None)
        if ver in ("sin_imagen", "ninguna"):
            if self.toma.ocupada or self.fase in ("espera", "pausa"):
                self._a_mano("")  # drop the take in progress only
            self._foto = None
            self.video.configure(image="", text="")
        estado = (ver, self.host.cam) if ver else None
        if estado == self._caja_puesta:
            return
        nuevo = self._caja_puesta is None
        self._caja_puesta = estado
        if estado is None:
            self.caja_camara.pack_forget()
            self.lbl_estado.pack(anchor="w", pady=2, after=self.lbl_puntos)
            self.lbl_aviso.pack(anchor="w", pady=2, after=self.lbl_estado)
            return
        if self.caja_camara is None:
            self.caja_camara = selector.Caja(self.cuerpo, self.host, "Card.E.TButton")
        self.caja_camara.decir(ver)
        self.caja_camara.pack(fill="x", pady=4, after=self.lbl_puntos)
        self.lbl_estado.pack_forget()  # "Ready when you are" would not help, and the box needs the room
        self.lbl_aviso.pack_forget()
        if nuevo:
            self.caja_camara.boton.focus_set()

    # ---------- step 2b: review (only for a take that looks different) ----------
    def pagina_revisar(self) -> None:
        seq, tiempos = self.pendiente
        c = self._limpiar("revisar")
        self.texto(c, tr("e2.review"), "ETit.TLabel")
        self.texto(c, self._puntos(), "EPuntos.TLabel")
        self.texto(c, "⚠ " + tr("e2.different"), "EAviso.TLabel")
        f = self.fila(c)
        keep = self.boton(f, "✓ " + tr("e2.keep"), self.guardar_toma, "EGo.TButton")
        self.boton(f, "↻ " + tr("e2.again"), self.pagina_grabar)
        keep.focus_set()
        w, h = self.VISTA
        lienzo = tk.Canvas(c, width=w, height=h, bg=tema.STAGE, highlightthickness=0)
        lienzo.pack(anchor="w", pady=8)
        self.repeticion = lienzo
        self.texto(c, tr("e2.review_help"), "ESub.TLabel")
        self._repetir_toma(lienzo, seq, tiempos)

    def guardar_toma(self, t: float | None = None) -> None:
        if self.pendiente is None:
            return
        self.tomas.append(self.pendiente)
        self.pendiente = None
        if len(self.tomas) >= N_TOMAS:
            self.terminar()
        else:
            self.pagina_grabar()
            self._esperar(time.perf_counter() if t is None else t)

    def _diferente(self, seq: np.ndarray) -> bool:
        if self.capa is None or not self.tomas:
            return False
        try:
            return not self.capa.consistencia([s for s, _ in self.tomas] + [seq])[-1]
        except Exception as exc:  # only a hint: never block
            print("consistencia:", exc)
            return False

    # ---------- step 3: done ----------
    def terminar(self) -> None:
        if len(self.tomas) < MIN_TOMAS:
            return
        self.toma.cancelar()
        self._soltar_camara()
        c = self._limpiar("guardando")
        self.texto(c, tr("e2.saving"), "ETit.TLabel")
        self.update_idletasks()
        try:
            self.sid = self.capa.agregar(self.palabra, [s for s, _ in self.tomas],
                                         meta={"variante": self.variante, "formato": datos.FORMATO})
        except Exception as exc:
            print("Could not save the sign:", exc)
            self.pagina_error()
            return
        try:
            self.almacen.guardar(self.sid, self.tomas, self.variante)
        except OSError as exc:  # the sign works anyway; only later sharing is lost
            print("Could not keep the takes:", exc)
        self.host.capa_cambiada()
        self.pagina_listo()

    def pagina_error(self) -> None:
        c = self._limpiar("error")
        self.texto(c, "⚠ " + tr("e2.save_error"), "ETit.TLabel")
        self.texto(c, tr("e2.save_error_help"))
        f = self.fila(c)
        self.boton(f, tr("e2.retry"), self.terminar, "EGo.TButton").focus_set()
        self.boton(f, tr("e2.close"), self.cerrar)

    def pagina_listo(self) -> None:
        c = self._limpiar("listo")
        self.texto(c, "✓ " + tr("e2.done"), "ETit.TLabel")
        self.texto(c, tr("e2.done_word", w=self.palabra))
        f = self.fila(c, pady=14)
        b = self.boton(f, tr("e2.try"), self.probar, "EGo.TButton")
        self.boton(f, tr("e2.another"), self.otra)
        self.boton(self.fila(c, pady=0), tr("e2.share_help"),  # own row: three long buttons do not fit
                   lambda: self.pagina_compartir(self.palabra, self.variante, self.tomas))
        self.texto(c, tr("e2.share_optional"), "ESub.TLabel")
        self.boton(self.fila(c), tr("e2.close"), self.cerrar)
        b.focus_set()

    def probar(self) -> None:
        self.encendio_camara = False
        host = self.host
        self.cerrar()
        host.probar()

    def otra(self) -> None:
        self.palabra, self.variante, self.tomas, self.sid = "", "", [], None
        self.pagina_palabra()

    # ---------- step 4: share ----------
    def pagina_compartir(self, palabra: str, variante: str, tomas: list) -> None:
        self._soltar_camara()
        c = self._limpiar("compartir")
        self._compartir = (palabra, variante, tomas)
        self.texto(c, tr("s2.title", w=palabra), "ETit.TLabel")
        for clave in ("s2.what", "s2.licence", "s2.identity", "s2.recall", "s2.remove", "s2.optional"):
            self.texto(c, tr(clave))
        self.var_nivel, self.var_mano = tk.StringVar(value="-"), tk.StringVar(value="-")
        for titulo, var, claves, pre in (("s2.level", self.var_nivel, donar.NIVELES, "s2.lvl"),
                                         ("s2.hand", self.var_mano, donar.MANOS_DOMINANTES, "s2.hnd")):
            self.texto(c, tr(titulo), pady=(12, 2))
            f = self.fila(c, pady=0)
            for k in claves:
                self.marca(f, tr(f"{pre}.{k}"), var, self._revisar_permiso, k).pack(side="left", padx=(0, 16))
        self.var_lengua, self.var_region = tk.StringVar(value="ASL"), tk.StringVar()
        self.texto(c, tr("s2.language"), pady=(12, 2))
        self.entrada(c, self.var_lengua, 13, 34)
        self.texto(c, tr("s2.region"), pady=(8, 2))
        self.entrada(c, self.var_region, 13, 34)
        self.var_edad, self.var_acepto = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        for var, clave in ((self.var_edad, "s2.age"), (self.var_acepto, "s2.agree")):
            self.marca(c, tr(clave), var, self._revisar_permiso).pack(anchor="w", pady=4)
        self.lbl_permiso = self.texto(c, "", "ESub.TLabel")
        f = self.fila(c)
        self.btn_crear = self.boton(f, tr("s2.create"), self.crear_archivo, "EGo.TButton")
        self.boton(f, tr("s2.not_now"), self.cerrar)
        self.focus_set()  # no button focused: the page must open at the top, on the text
        self._revisar_permiso()

    def _revisar_permiso(self) -> bool:
        ok = (self.var_nivel.get() in donar.NIVELES and self.var_mano.get() in donar.MANOS_DOMINANTES
              and self.var_edad.get() and self.var_acepto.get())
        self.btn_crear.configure(state="normal" if ok else "disabled")
        self.lbl_permiso.configure(text="" if ok else tr("s2.missing"))
        return ok

    def crear_archivo(self) -> None:
        if not self._revisar_permiso():
            return
        palabra, variante, tomas = self._compartir
        try:
            ruta, codigo = donar.crear_contribucion(
                tomas, palabra, SALIDAS, nivel=self.var_nivel.get(), mano=self.var_mano.get(),
                consentimiento=self.var_acepto.get(), mayor_18=self.var_edad.get(), variante=variante,
                lengua_senas=self.var_lengua.get(), region=self.var_region.get(), idioma_ui=i18n.idioma())
        except (OSError, ValueError) as exc:
            print("Could not create the file:", exc)
            self.lbl_permiso.configure(text="⚠ " + tr("s2.error"), style="EAviso.TLabel")
            return
        self.pagina_compartido(ruta, codigo)
        exportar.abrir_carpeta(ruta)

    def pagina_compartido(self, ruta: Path, codigo: str) -> None:
        c = self._limpiar("compartido")
        self.texto(c, "✓ " + tr("s2.created"), "ETit.TLabel")
        self.texto(c, tr("s2.code"))
        var = tk.StringVar(value=codigo)
        e = self.entrada(c, var, 22, 22)
        e.configure(state="readonly")
        self.var_codigo = var
        self.texto(c, tr("s2.code_help"), "ESub.TLabel")
        self.texto(c, tr("s2.file", f=ruta.name), pady=(14, 4))
        self.texto(c, tr("s2.send", url=donar.URL_SUBIDA) if donar.URL_SUBIDA else tr("s2.no_page"))
        self.texto(c, tr("s2.nothing_sent"))
        f = self.fila(c, pady=12)
        self.boton(f, tr("s2.open"), lambda: exportar.abrir_carpeta(ruta), "EGo.TButton").focus_set()
        self.boton(f, tr("e2.another"), self.otra)
        self.boton(f, tr("e2.close"), self.cerrar)

    # ---------- My signs ----------
    def _palabras_capa(self) -> list[dict]:
        try:
            return list(self.capa.palabras()) if self.capa is not None else []
        except Exception as exc:
            print("palabras:", exc)
            return []

    def pagina_mis(self, confirmar: Any = None, aviso: str = "") -> None:
        self._soltar_camara()
        c = self._limpiar("mis")
        self.texto(c, tr("e2.my_signs"), "ETit.TLabel")
        if aviso:
            self.texto(c, aviso, "EAviso.TLabel")
        senas = self._palabras_capa()
        nuevas = respaldo.de_version_nueva(carpeta_senas())
        if not senas and not nuevas:
            self.texto(c, tr("m.empty"))
        for w in nuevas:
            self.texto(c, "⚠ " + tr("m.newer", w=w), "EAviso.TLabel")
        for s in senas:
            sid, n = s["id"], s.get("ejemplos")
            caja = tema.tarjeta(c, estilo="E.Tarjeta.TFrame")
            caja.pack(fill="x", pady=5)
            n = len(n) if isinstance(n, (list, tuple)) else n
            self.texto(caja, f"{s['palabra']}", "Palabra.Card.TLabel", pady=0)
            self.texto(caja, tr("m.takes", n=n), "Sub.Card.TLabel", pady=0)
            if s.get("dudosa"):  # its recordings no longer look alike to the current model
                self.texto(caja, "⚠ " + tr("m.doubt"), "Aviso.Card.TLabel", pady=(2, 0))
            f = self.fila(caja, "Card.TFrame", pady=(4, 0))
            if confirmar == sid:  # ask before deleting
                self.texto(f, "⚠ " + tr("m.confirm", w=s["palabra"]), "Aviso.Card.TLabel")
                self.boton(f, tr("m.yes_delete"), lambda i=sid: self.borrar(i), "Card.ERec.TButton")
                self.boton(f, tr("m.no_keep"), self.pagina_mis, "Card.E.TButton").focus_set()
                continue
            activa = bool(s.get("activa", True))
            var = tk.BooleanVar(value=activa)
            self.marca(f, tr("m.on") if activa else tr("m.off"), var,
                       lambda i=sid, v=var: self.activar(i, v.get()), fondo=tema.CARD
                       ).pack(side="left", padx=(0, 18))
            b = self.boton(f, tr("m.share"), lambda i=sid, w=s["palabra"]: self.compartir_guardada(i, w),
                           "Card.E.TButton")
            if not self.almacen.ruta(sid).is_file():
                b.configure(state="disabled")
                self.texto(caja, tr("m.no_share"), "Sub.Card.TLabel", pady=0)
            self.boton(f, tr("m.delete"), lambda i=sid: self.pagina_mis(confirmar=i), "Card.E.TButton")
        f = self.fila(c, pady=14)
        b = self.boton(f, tr("m.teach"), self.otra, "EGo.TButton")
        self.boton(f, tr("e2.close"), self.cerrar)
        self.texto(c, tr("m.backup_help"), "ESub.TLabel")
        f = self.fila(c)
        copia = self.boton(f, tr("m.save_copy"), self.guardar_copia)
        if not senas:
            copia.configure(state="disabled")
        self.boton(f, tr("m.restore"), self.restaurar_copia)
        self.texto(c, tr("m.where", f=carpeta_senas()), "ESub.TLabel", pady=(10, 2))
        self.boton(self.fila(c, pady=0), tr("m.open_folder"), self.abrir_carpeta_senas)
        if aviso:
            self.focus_set()  # stay at the top, on the message
        elif confirmar is None:
            b.focus_set()

    def abrir_carpeta_senas(self) -> None:
        try:
            carpeta_senas().mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print("Could not create the folder:", exc)
        exportar.abrir_carpeta(carpeta_senas() / "-")  # opens the folder that holds this name

    def guardar_copia(self) -> None:
        ruta = filedialog.asksaveasfilename(parent=self, title=tr("m.save_copy"), defaultextension=".zip",
                                            initialfile=f"SeeMyWords-{tr('m.file_name')}-{date.today()}.zip",
                                            filetypes=[("ZIP", "*.zip")])
        if not ruta:
            return
        self._trabajando()
        try:
            res = respaldo.guardar(Path(ruta), carpeta_senas())
        except (OSError, ValueError) as exc:
            print("Could not save the copy:", type(exc).__name__)
            self.pagina_mis(aviso="⚠ " + tr("m.save_fail"))
            return
        self.pagina_mis(aviso=self._resumen(tr("m.saved", n=res["palabras"]), res))

    def restaurar_copia(self) -> None:
        ruta = filedialog.askopenfilename(parent=self, title=tr("m.restore"), filetypes=[("ZIP", "*.zip")])
        if not ruta:
            return
        self._trabajando()
        res = None
        try:
            res = respaldo.restaurar(Path(ruta), carpeta_senas())
        except respaldo.VersionNueva:
            error = "m.restore_newer"
        except ValueError as exc:
            print("Copy rejected:", exc)
            error = "m.restore_bad"
        except OSError as exc:
            print("Could not restore:", type(exc).__name__)
            error = "m.restore_disk"
        self.capa = nueva_capa()
        self.host.capa_cambiada()
        self.pagina_mis(aviso="⚠ " + tr(error) if res is None else
                        self._resumen(tr("m.restored", a=res["nuevas"], b=res["ejemplos"]), res))

    def _trabajando(self) -> None:
        self.texto(self._limpiar("trabajando"), tr("m.working"), "ETit.TLabel")
        self.update_idletasks()

    @staticmethod
    def _resumen(texto: str, res: dict) -> str:
        if res["saltadas"]:
            texto += "\n⚠ " + tr("m.skipped", w=", ".join(res["saltadas"][:10]))
        return "✓ " + texto

    def activar(self, sid: Any, si: bool) -> None:
        try:
            self.capa.activar(sid, si)
            self.host.capa_cambiada()
        except Exception as exc:
            print("activar:", exc)
        self.pagina_mis()

    def borrar(self, sid: Any) -> None:
        try:
            self.capa.borrar(sid)
            self.almacen.borrar(sid)
            self.host.capa_cambiada()
        except Exception as exc:
            print("borrar:", exc)
        self.pagina_mis()

    def compartir_guardada(self, sid: Any, palabra: str) -> None:
        guardado = self.almacen.cargar(sid)
        if guardado:
            self.pagina_compartir(str(palabra), guardado[1], guardado[0])
