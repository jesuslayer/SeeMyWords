"""Look of the app: colours, fonts, rounded widgets and the logo. No behaviour lives here.

The widgets stay ttk widgets. Only their clam elements are replaced by small images drawn with Pillow
(3x, then downscaled, then stretched as 9-slices), so keyboard and states work as before. The images are
flattened on the colour behind them: Tk paints images with transparency much more slowly on Windows.
"""
from __future__ import annotations

import sys
import tkinter as tk
from functools import lru_cache
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

BG = "#10212b"          # window
PANEL = "#17303b"
CARD = "#1f3d4a"
TEXT = "#f4f1ea"
SOFT = "#b9c9ce"
CORAL = "#ff8a65"       # main action
CORAL_HOVER = "#ffa184"
CORAL_DOWN = "#f4764f"
INK = "#10212b"         # text on coral and on light fields
SECOND = "#28505f"
SECOND_HOVER = "#316073"
SECOND_DOWN = "#224654"
RED = "#c22f3d"         # record and stop, always with white text
RED_HOVER = "#a92633"
WHITE = "#ffffff"
FOCUS = "#ffd54a"       # keyboard focus ring and warnings
OFF = "#2a4550"         # disabled fill
OFF_TEXT = "#a3b8bf"
LINE = "#7ea3b0"        # borders of boxes and fields
FIELD = "#f4f1ea"       # text boxes
RECORDING = "#e5484d"   # frame around the preview while recording
STAGE = "#0b171e"       # behind the skeleton replay
BODY_LINE = "#9a9a9a"   # skeleton replay: body and both hands
HAND_LEFT = "#5ec8ff"
HAND_RIGHT = FOCUS

FONT = "Segoe UI"
STRONG = "Segoe UI Semibold"
_AA = 3                 # supersampling


def nitidez() -> None:
    """Windows: draw at the real DPI (sharp) on screens up to 1920x1200. Call before tk.Tk().
    On bigger screens Windows keeps scaling the window, so the video never costs more to show."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        dc = ctypes.windll.user32.GetDC(0)
        ancho = ctypes.windll.gdi32.GetDeviceCaps(dc, 118)   # physical pixels
        alto = ctypes.windll.gdi32.GetDeviceCaps(dc, 117)
        ctypes.windll.user32.ReleaseDC(0, dc)
        if ancho * alto <= 1920 * 1200:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (OSError, AttributeError):
        pass


def escala(w: tk.Misc) -> float:
    return max(1.0, w.winfo_fpixels("1i") / 96.0)


def px(w: tk.Misc, n: float) -> int:
    return round(n * escala(w))


def fuente(tam: int, fuerte: bool = False) -> tuple[str, int]:
    return (STRONG if fuerte else FONT, tam)


# ------------------------------------------------------------------ drawing
def _lienzo(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", (w * _AA, h * _AA), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def _fin(im: Image.Image) -> Image.Image:
    return im.resize((im.width // _AA, im.height // _AA), Image.Resampling.BOX)


def _caja(d: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, r: float,
          fill: str | None = None, linea: str | None = None, grosor: float = 0) -> None:
    d.rounded_rectangle([x0 * _AA, y0 * _AA, x1 * _AA - 1, y1 * _AA - 1], radius=max(r, 0) * _AA,
                        fill=fill, outline=linea, width=round(grosor * _AA))


def plano(im: Image.Image, fondo: str) -> Image.Image:
    return Image.alpha_composite(Image.new("RGBA", im.size, fondo), im).convert("RGB")


@lru_cache(maxsize=None)
def forma(w: int, h: int, r: float, fill: str | None, margen: float = 0, anillo: float = 0,
          linea: str | None = None, grosor: float = 0) -> Image.Image:
    """Rounded rectangle inset by `margen`; `anillo` > 0 draws the focus ring in that margin."""
    im, d = _lienzo(w, h)
    if anillo:
        _caja(d, 0, 0, w, h, r + margen, linea=FOCUS, grosor=anillo)
    _caja(d, margen, margen, w - margen, h - margen, r, fill, linea, grosor)
    return _fin(im)


def marca(lado: int, redonda: bool, puesta: bool, apagada: bool = False, anillo: bool = False,
          s: float = 1.0) -> Image.Image:
    """Checkbox (rounded square) or radio (circle), with room on the right before the text.
    Empty is a dark hole with a light edge, so it really looks empty."""
    m = round(4 * s)
    total = lado + 2 * m
    im, d = _lienzo(total + round(5 * s), total)
    r = lado / 2 if redonda else 6 * s
    if anillo:
        _caja(d, 0, 0, total, total, r + m, linea=FOCUS, grosor=2.5 * s)
    acento = OFF_TEXT if apagada else CORAL
    if puesta and not redonda:
        _caja(d, m, m, m + lado, m + lado, r, acento)
        pts = [((m + lado * x) * _AA, (m + lado * y) * _AA) for x, y in ((.22, .52), (.42, .72), (.79, .32))]
        d.line(pts, fill=INK, width=round(2.8 * s * _AA), joint="curve")
    else:
        borde = acento if puesta else (OFF_TEXT if apagada else LINE)
        _caja(d, m, m, m + lado, m + lado, r, BG, borde, 2 * s)
        if puesta:
            q = lado * .27
            _caja(d, m + q, m + q, m + lado - q, m + lado - q, lado, acento)
    return _fin(im)


def logo(lado: int) -> Image.Image:
    """Speech bubble with an open eye inside."""
    im, d = _lienzo(lado, lado)
    u = lado * _AA / 100

    def p(x: float, y: float) -> tuple[float, float]:
        return x * u, y * u

    d.rounded_rectangle([*p(4, 8), *p(96, 78)], radius=30 * u, fill=CORAL)
    d.polygon([p(22, 68), p(20, 96), p(50, 76)], fill=CORAL)
    # almond: two circle arcs that meet at the corners of the eye
    cx, cy, a, b = 50.0, 43.0, 32.0, 19.0
    radio = (a * a + b * b) / (2 * b)
    puntos = []
    for signo in (-1, 1):
        for i in range(41):
            x = -a + 2 * a * i / 40
            x = x if signo < 0 else -x
            y = (radio * radio - x * x) ** .5 - (radio - b)
            puntos.append(p(cx + x, cy + signo * y))
    d.polygon(puntos, fill=TEXT)
    d.ellipse([*p(cx - 13, cy - 13), *p(cx + 13, cy + 13)], fill=INK)
    d.ellipse([*p(cx + 1, cy - 9), *p(cx + 9, cy - 1)], fill=FOCUS)
    return _fin(im)


# ------------------------------------------------------------------ ttk elements
# style name -> (fill, hover, pressed, text, surface, font, height, outline)
_BOTONES = {
    "TButton": (SECOND, SECOND_HOVER, SECOND_DOWN, TEXT, PANEL, fuente(10, True), 40, None),
    "Principal.TButton": (CORAL, CORAL_HOVER, CORAL_DOWN, INK, PANEL, fuente(14, True), 52, None),
    "Grande.TButton": (SECOND, SECOND_HOVER, SECOND_DOWN, TEXT, PANEL, fuente(12, True), 44, None),
    "Callado.TButton": (PANEL, SECOND, SECOND_DOWN, TEXT, PANEL, fuente(10), 40, LINE),
    "Rojo.TButton": (RED, RED_HOVER, RED_HOVER, WHITE, PANEL, fuente(11, True), 40, None),
    "Card.TButton": (SECOND, SECOND_HOVER, SECOND_DOWN, TEXT, CARD, fuente(9, True), 40, None),
    "Card.Rojo.TButton": (RED, RED_HOVER, RED_HOVER, WHITE, CARD, fuente(11, True), 40, None),
    "E.TButton": (SECOND, SECOND_HOVER, SECOND_DOWN, TEXT, BG, fuente(13, True), 44, None),
    "EGo.TButton": (CORAL, CORAL_HOVER, CORAL_DOWN, INK, BG, fuente(13, True), 44, None),
    "ERec.TButton": (RED, RED_HOVER, RED_HOVER, WHITE, BG, fuente(13, True), 44, None),
    "Card.E.TButton": (SECOND, SECOND_HOVER, SECOND_DOWN, TEXT, CARD, fuente(12, True), 42, None),
    "Card.ERec.TButton": (RED, RED_HOVER, RED_HOVER, WHITE, CARD, fuente(12, True), 42, None),
}


class _Tema:
    def __init__(self, root: tk.Misc) -> None:
        self.root = root
        self.s = escala(root)
        self.st = ttk.Style(root)
        self.fotos: list = []          # Tk forgets images that nothing references
        self.st.theme_use("clam")
        self._base()
        self._hechos: set[str] = set()
        self.botones()
        self._casillas()
        self._campos()
        self._barras()
        self._tarjetas()

    def n(self, v: float) -> int:
        return round(v * self.s)

    def foto(self, im: Image.Image) -> str:
        p = ImageTk.PhotoImage(im, master=self.root)
        self.fotos.append(p)
        return str(p)

    def elemento(self, nombre: str, normal: Image.Image, estados: tuple = (), **kw) -> None:
        self.st.element_create(nombre, "image", self.foto(normal),
                               *[(*e[:-1], self.foto(e[-1])) for e in estados], **kw)

    def _base(self) -> None:
        st = self.st
        st.configure(".", background=PANEL, foreground=TEXT, font=fuente(10), troughcolor=BG,
                     selectbackground=SECOND, selectforeground=TEXT, bordercolor=SECOND,
                     lightcolor=SECOND, darkcolor=SECOND, focuscolor=FOCUS)
        st.map(".", background=[], foreground=[("disabled", OFF_TEXT)])
        st.configure("TFrame", background=PANEL)
        st.configure("Card.TFrame", background=CARD)
        for nombre, fondo, color, letra in (
                ("TLabel", PANEL, TEXT, fuente(10)), ("Sub.TLabel", PANEL, SOFT, fuente(9)),
                ("Titulo.TLabel", PANEL, TEXT, fuente(16, True)), ("Estado.TLabel", BG, SOFT, fuente(9)),
                ("Card.TLabel", CARD, TEXT, fuente(10)), ("Head.Card.TLabel", CARD, TEXT, fuente(11, True)),
                ("Sub.Card.TLabel", CARD, SOFT, fuente(9)), ("Aviso.Card.TLabel", CARD, FOCUS, fuente(12, True)),
                ("Palabra.Card.TLabel", CARD, TEXT, fuente(17, True))):
            st.configure(nombre, background=fondo, foreground=color, font=letra)

    def botones(self, ensenar: bool = False) -> None:
        """Button styles. Those of the teach window are only drawn when it opens (faster start)."""
        st = self.st
        margen = self.n(4)
        for nombre, (fill, encima, abajo, color, superficie, letra, alto, borde) in _BOTONES.items():
            if nombre in self._hechos or (".E" in f".{nombre}") != ensenar:
                continue
            self._hechos.add(nombre)
            h = self.n(alto) + 2 * margen
            w, r = h + self.n(24), self.n(alto) / 2
            linea = {"linea": borde, "grosor": 1.5 * self.s} if borde else {}

            def img(relleno: str, foco: bool = False) -> Image.Image:
                return plano(forma(w, h, r, relleno, margen, 2.5 * self.s if foco else 0, **linea), superficie)

            apagado = OFF if superficie != CARD else "#294753"
            el = f"Smw.{nombre}.borde"
            self.elemento(el, img(fill),
                          (("disabled", "focus", img(apagado, True)), ("disabled", img(apagado)),
                           ("pressed", "focus", img(abajo, True)), ("pressed", img(abajo)),
                           ("active", "focus", img(encima, True)), ("active", img(encima)),
                           ("focus", img(fill, True))),
                          border=(h // 2, h // 2 - 1), padding=margen, sticky="nsew")
            st.layout(nombre, [(el, {"sticky": "nsew", "children": [
                ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
            st.configure(nombre, background=superficie, foreground=color, font=letra, anchor="center",
                         justify="center", padding=(self.n(12), 0), width=0)
            st.map(nombre, background=[("disabled", superficie), ("pressed", superficie), ("active", superficie)],
                   foreground=[("disabled", OFF_TEXT)])

    def _casillas(self) -> None:
        lado = self.n(20)

        for nombre, superficie in (("TCheckbutton", PANEL), ("Card.TCheckbutton", CARD)):
            def img(puesta: bool, apagada: bool = False, foco: bool = False) -> Image.Image:
                return plano(marca(lado, False, puesta, apagada, foco, self.s), superficie)

            el = f"Smw.{nombre}.casilla"
            self.elemento(el, img(False),
                          (("disabled", "selected", img(True, True)), ("disabled", img(False, True)),
                           ("selected", "focus", img(True, foco=True)), ("focus", img(False, foco=True)),
                           ("selected", img(True))), sticky="w")
            self.st.layout(nombre, [("Checkbutton.padding", {"sticky": "nsew", "children": [
                (el, {"side": "left", "sticky": ""}),
                ("Checkbutton.label", {"side": "left", "sticky": "w"})]})])
            self.st.configure(nombre, background=superficie, foreground=TEXT, padding=(0, self.n(1)),
                              wraplength=self.n(200))
            self.st.map(nombre, background=[("disabled", superficie), ("pressed", superficie),
                                            ("active", superficie)], foreground=[("disabled", OFF_TEXT)])
        # classic widgets (teach window): (empty, chosen)
        self.marcas = {redonda: tuple(self.foto(marca(self.n(22), redonda, p, s=self.s)) for p in (False, True))
                       for redonda in (False, True)}

    def _campos(self) -> None:
        """Comboboxes, their drop-down list and text boxes."""
        st = self.st
        margen, alto = self.n(3), self.n(34)
        h = alto + 2 * margen
        w, r = h + self.n(24), self.n(12)
        borde = (self.n(16), h // 2 - 1)
        for nombre, fill, superficie in (("Smw.TCombobox.field", BG, PANEL), ("Smw.Card.TCombobox.field", BG, CARD),
                                         ("Smw.entrada", FIELD, BG)):
            def img(foco: bool = False) -> Image.Image:
                return plano(forma(w, h, r, fill, margen, 2.5 * self.s if foco else 0, LINE, 1.5 * self.s),
                             superficie)
            self.elemento(nombre, img(), (("focus", img(True)),), border=borde, padding=margen, sticky="nsew")
        flecha, d = _lienzo(self.n(26), self.n(20))
        d.line([(self.n(x) * _AA, self.n(y) * _AA) for x, y in ((7, 8), (12, 13), (17, 8))], fill=TEXT,
               width=round(2 * self.s * _AA), joint="curve")
        self.elemento("Smw.downarrow", _fin(flecha), sticky="")  # transparent: it overlaps the edge
        for nombre, superficie in (("TCombobox", PANEL), ("Card.TCombobox", CARD)):
            st.layout(nombre, [(f"Smw.{nombre}.field", {"sticky": "nsew", "children": [
                ("Smw.downarrow", {"side": "right", "sticky": ""}),
                ("Combobox.padding", {"sticky": "nsew", "children": [
                    ("Combobox.textarea", {"sticky": "nsew"})]})]})])
            st.configure(nombre, background=superficie, foreground=TEXT, fieldbackground=BG,
                         padding=(self.n(9), 0, 0, 0), selectbackground=BG, selectforeground=TEXT)
            st.map(nombre, background=[], foreground=[("readonly", TEXT)], fieldbackground=[("readonly", BG)],
                   selectbackground=[("readonly", BG)], selectforeground=[("readonly", TEXT)])
        st.configure("ComboboxPopdownFrame", background=LINE, borderwidth=1, relief="solid",
                     bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        for clave, valor in (("background", CARD), ("foreground", TEXT), ("selectBackground", CORAL),
                             ("selectForeground", INK), ("font", fuente(11)), ("borderWidth", 0),
                             ("highlightThickness", 0), ("relief", "flat")):
            self.root.option_add(f"*TCombobox*Listbox.{clave}", valor)
        st.layout("Campo.TEntry", [("Smw.entrada", {"sticky": "nsew", "children": [
            ("Entry.padding", {"sticky": "nsew", "children": [("Entry.textarea", {"sticky": "nsew"})]})]})])
        st.configure("Campo.TEntry", background=BG, foreground=INK, fieldbackground=FIELD, insertcolor=INK,
                     padding=(self.n(10), self.n(2)), selectbackground=SECOND, selectforeground=TEXT)
        st.map("Campo.TEntry", background=[], foreground=[("readonly", INK)], fieldbackground=[])

    def _barras(self) -> None:
        """Sliders and scrollbars."""
        st = self.st
        d_ = self.n(20)
        m = self.n(3)
        lado = d_ + 2 * m
        pista = forma(lado * 2, lado, self.n(3), None)
        dib = ImageDraw.Draw(pista)
        dib.rounded_rectangle([0, lado // 2 - self.n(3), lado * 2 - 1, lado // 2 + self.n(3)],
                              radius=self.n(3), fill=LINE)
        for nombre, superficie in (("Horizontal.TScale", PANEL), ("Card.Horizontal.TScale", CARD)):
            riel, bola = f"Smw.{nombre}.trough", f"Smw.{nombre}.slider"

            def punto(color: str, foco: bool = False) -> Image.Image:
                return plano(forma(lado, lado, d_ / 2, color, m, 2.5 * self.s if foco else 0), superficie)

            self.elemento(riel, plano(pista, superficie), border=(self.n(5), 0), sticky="ew")
            self.elemento(bola, punto(CORAL), (("focus", punto(CORAL, True)), ("active", punto(CORAL_HOVER))),
                          sticky="")
            st.layout(nombre, [(riel, {"sticky": "ew", "children": [(bola, {"side": "left", "sticky": ""})]})])
            st.configure(nombre, background=superficie)
            st.map(nombre, background=[])
        w, h, m = self.n(12), self.n(36), self.n(2)

        def pulgar(color: str) -> Image.Image:
            return plano(forma(w, h, (w - 2 * m) / 2, color, m), BG)

        self.elemento("Smw.Vertical.Scrollbar.trough", Image.new("RGB", (w, w), BG), border=1, sticky="ns")
        self.elemento("Smw.Vertical.Scrollbar.thumb", pulgar(SECOND_HOVER),
                      (("pressed", pulgar(CORAL)), ("active", pulgar(LINE))),
                      border=(0, self.n(8)), sticky="ns")
        st.layout("Vertical.TScrollbar", [("Smw.Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
            ("Smw.Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nsew"})]})])
        st.configure("Vertical.TScrollbar", background=BG, arrowsize=w)
        st.map("Vertical.TScrollbar", background=[])

    def _tarjetas(self) -> None:
        r = self.n(14)
        lado = 2 * r + self.n(48)
        for nombre, superficie in (("Tarjeta.TFrame", PANEL), ("E.Tarjeta.TFrame", BG)):
            el = f"Smw.{nombre}.borde"
            self.elemento(el, plano(forma(lado, lado, r, CARD), superficie), border=r, padding=0, sticky="nsew")
            self.st.layout(nombre, [(el, {"sticky": "nsew"})])
            self.st.configure(nombre, background=superficie)


def aplicar(win: tk.Misc) -> _Tema:
    """Sets up the styles once per Tk interpreter (safe with several roots) and the window icon."""
    root = win._root()
    tema = getattr(root, "_tema_smw", None)
    if tema is None:
        tema = root._tema_smw = _Tema(root)
        tema.iconos = [ImageTk.PhotoImage(logo(n), master=root) for n in (16, 32, 48, 256)]
        root.iconphoto(True, *tema.iconos)
    return tema


# ------------------------------------------------------------------ layout helpers
def tarjeta(padre: tk.Misc, titulo: str | None = None, estilo: str = "Tarjeta.TFrame") -> ttk.Frame:
    """A rounded card. Widgets inside use the "Card." styles. The caller packs it."""
    caja = ttk.Frame(padre, style=estilo, padding=px(padre, 12))
    if titulo:
        ttk.Label(caja, text=titulo, style="Head.Card.TLabel").pack(anchor="w", pady=(0, px(padre, 4)))
    return caja


def zona_scroll(lienzo: tk.Canvas, barra: ttk.Scrollbar, contenido: tk.Widget) -> None:
    """Content starts at the top and the scrollbar shows only when the content does not fit."""
    def ajustar(_e=None) -> None:
        alto, visible = contenido.winfo_reqheight(), lienzo.winfo_height()
        lienzo.configure(scrollregion=(0, 0, lienzo.winfo_width(), max(alto, visible)))
        if alto <= visible:
            lienzo.yview_moveto(0)

    def mover(a: str, b: str) -> None:
        barra.set(a, b)
        falta = float(a) > 0 or float(b) < 1
        if falta and not barra.winfo_manager():
            barra.pack(side="right", fill="y", before=lienzo)
        elif not falta and barra.winfo_manager():
            barra.pack_forget()

    lienzo.configure(yscrollcommand=mover)
    contenido.bind("<Configure>", ajustar, add="+")
    lienzo.bind("<Configure>", ajustar, add="+")


def ver_foco(lienzo: tk.Canvas, contenido: tk.Widget, w: object) -> None:
    """Keyboard users: scroll so the focused control is visible."""
    if not isinstance(w, tk.Widget) or not str(w).startswith(str(contenido) + ".") or not w.winfo_ismapped():
        return
    total = max(contenido.winfo_height(), 1)
    y = w.winfo_rooty() - contenido.winfo_rooty()
    arriba, abajo = (v * total for v in lienzo.yview())
    if y < arriba or y + w.winfo_height() > abajo:
        lienzo.yview_moveto(max(y - px(w, 60), 0) / total)
