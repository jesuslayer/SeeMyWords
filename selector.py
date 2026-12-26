"""The camera chooser (by name) and the "no picture" box, shared by the main and the teach window.

`app` provides: camaras, cam, listar_camaras(), elegir_camara(cam), reintentar().
"""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont, ttk
from typing import Any

import tema
from i18n import tr


def etiqueta(c: Any) -> str:
    return c.nombre if c.fisica or "virtual" in c.nombre.lower() else f"{c.nombre} (virtual)"


class Selector(ttk.Frame):
    """Read-only list of camera names; the full name goes below when the box is too narrow for it."""

    def __init__(self, padre: tk.Misc, app: Any, ancho: int = 20) -> None:
        super().__init__(padre, style="Card.TFrame")
        self.app = app
        self._lista: list = []
        self.var = tk.StringVar()
        ttk.Style(self).configure("Cam.Card.TCombobox", postoffset=(0, 0, tema.px(self, 48), 0))  # wider list
        self.combo = ttk.Combobox(self, textvariable=self.var, state="readonly", width=ancho,
                                  style="Cam.Card.TCombobox", font=tema.fuente(10), postcommand=self.refrescar)
        self.combo.pack(fill="x")
        self.combo.bind("<<ComboboxSelected>>", self._elegida)
        self.combo.bind("<Configure>", lambda _e: self._completo(), add="+")
        self.entero = ttk.Label(self, style="Sub.Card.TLabel", justify="left")
        self.entero.bind("<Configure>", lambda e: self.entero.configure(wraplength=max(e.width, 100)))
        self.pintar()

    def refrescar(self) -> None:
        """When the list drops down: cameras may have been plugged in or removed."""
        self.app.listar_camaras()
        self.pintar()

    def pintar(self) -> None:
        self._lista = sorted(self.app.camaras, key=lambda c: not c.fisica)  # real ones first
        self.combo.configure(values=[etiqueta(c) for c in self._lista])
        self.var.set(etiqueta(self.app.cam) if self.app.cam else tr("cam.none"))
        self._completo()

    def _completo(self) -> None:
        ancho = self.combo.winfo_width()
        largo = tkfont.Font(self, font=tema.fuente(10)).measure(self.var.get())
        if ancho > 1 and largo > ancho - tema.px(self, 40):
            self.entero.configure(text=self.var.get())
            self.entero.pack(fill="x")
        else:
            self.entero.pack_forget()

    def _elegida(self, _e: object = None) -> None:
        i = self.combo.current()
        if 0 <= i < len(self._lista):
            self._completo()
            self.app.elegir_camara(self._lista[i])


class Caja(tk.Frame):
    """What is wrong with the camera, a chooser and "Try again". Looks like the "too slow" warning."""

    def __init__(self, padre: tk.Misc, app: Any, boton: str = "Card.TButton") -> None:
        px = tema.px(padre, 1)
        super().__init__(padre, bg=tema.CARD, padx=8 * px, pady=6 * px, highlightthickness=2,
                         highlightbackground=tema.WARN_LINE)
        self.app = app
        self.texto = tk.Label(self, bg=tema.CARD, fg=tema.WARN, font=tema.fuente(11, True))
        self.texto.pack(fill="x")
        fila = tk.Frame(self, bg=tema.CARD)
        fila.pack(pady=(4 * px, 0))
        self.selector = Selector(fila, app, 30)
        self.boton = ttk.Button(fila, text=tr("w.retry"), style=boton, command=app.reintentar)
        self.boton.pack(side="right")  # packed first: in a narrow window the list shrinks, not the button
        self.selector.pack(side="left", padx=(0, 6 * px))
        self.bind("<Configure>", lambda e: self.texto.configure(wraplength=max(e.width - 32 * px, 100)))

    def decir(self, problema: str) -> None:
        cam = self.app.cam
        clave = {"sin_imagen": "w.nopic", "igual": "w.same", "ninguna": "w.nocam"}[problema]
        self.texto.configure(text="⚠ " + tr(clave, n=cam.nombre if cam else ""))
        self.selector.pintar()
