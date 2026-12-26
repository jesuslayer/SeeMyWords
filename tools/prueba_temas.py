"""Looks: contrast of every colour pair used, Ocean unchanged, the setting, and live switching. No camera."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="smw_prueba_data_")  # never the real settings
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402  (imports ai_edge_litert first)
import ajustes  # noqa: E402
import capture  # noqa: E402
import datos  # noqa: E402
import ensenar  # noqa: E402
import tema  # noqa: E402
import tkinter as tk  # noqa: E402


def _sin_camara(*_a, **_k):
    raise AssertionError("the test must never open the camera")


capture.open_camera = _sin_camara

# ------------------------------------------------------------------ contrast (WCAG)
# (what is drawn, what it is drawn on) as palette names, with the lowest ratio allowed
TEXTO = 4.5   # normal text
OTRO = 3.0    # large text, disabled text, focus rings, field edges, icons
PARES = {
    TEXTO: "TEXT:BG TEXT:PANEL TEXT:CARD SOFT:BG SOFT:PANEL SOFT:CARD WARN:BG WARN:CARD INK:CORAL "
           "INK:CORAL_HOVER INK:CORAL_DOWN TEXT:SECOND TEXT:SECOND_HOVER TEXT:SECOND_DOWN WHITE:RED "
           "WHITE:RED_HOVER FIELD_INK:FIELD TEXT:BOX TEXT:LIST SEL_INK:SEL HOVER_TEXT:BG HOVER_TEXT:CARD "
           "STAGE_TEXT:STAGE STAGE_SOFT:STAGE",
    OTRO: "OFF_TEXT:OFF OFF_TEXT:OFF_CARD OFF_TEXT:PANEL OFF_TEXT:CARD OFF_TEXT:BG OFF_TEXT:BOX "
          "ACCENT_TEXT:BG FOCUS:BG FOCUS:PANEL FOCUS:CARD LINE:BG LINE:PANEL LINE:CARD LINE:BOX "
          "WARN_LINE:BG WARN_LINE:CARD MARK:PANEL MARK:CARD MARK:BOX MARK_HOVER:PANEL MARK_HOVER:CARD "
          "TICK:MARK RECORDING:PANEL BODY_LINE:STAGE HAND_LEFT:STAGE HAND_RIGHT:STAGE",
}
SOLO_NUEVOS = "THUMB:BG THUMB_HOVER:BG"  # Ocean's scrollbar stays as it always was


def luminancia(color: str) -> float:
    canales = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return sum(k * (c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4)
               for k, c in zip((.2126, .7152, .0722), canales))


def contraste(a: str, b: str) -> float:
    claro, oscuro = sorted((luminancia(a), luminancia(b)), reverse=True)
    return (claro + .05) / (oscuro + .05)


for nombre, paleta in tema.PALETAS.items():
    assert paleta.keys() == tema.PALETAS["oceano"].keys(), nombre
    colores = {**{k: getattr(tema, k) for k in ("STAGE_TEXT", "STAGE_SOFT", "BODY_LINE", "HAND_LEFT", "HAND_RIGHT")},
               **paleta}
    minimos = []
    grupos = [*PARES.items(), *(((OTRO, SOLO_NUEVOS),) if nombre != "oceano" else ())]
    for minimo, pares in grupos:
        peor = min((contraste(*(colores[c] for c in par.split(":"))), par) for par in pares.split())
        malos = [(par, round(contraste(*(colores[c] for c in par.split(":"))), 2)) for par in pares.split()
                 if contraste(*(colores[c] for c in par.split(":"))) < minimo]
        assert not malos, (nombre, minimo, malos)
        minimos.append(f"{minimo}: {peor[0]:.2f} ({peor[1]})")
    print(nombre, "lowest contrast |", " | ".join(minimos))

# ------------------------------------------------------------------ the setting
assert ajustes.cargar()["tema"] == "oceano"
datos.AJUSTES.parent.mkdir(parents=True, exist_ok=True)
for malo in ("neon", 3, None, ["rosa"]):
    datos.AJUSTES.write_text(json.dumps({"tema": malo, "nueva_clave": 1}), encoding="utf-8")
    assert ajustes.cargar()["tema"] == "oceano", malo
assert ajustes.guardar({**ajustes.cargar(), "tema": "rosa"}) and ajustes.cargar()["tema"] == "rosa"
assert json.loads(datos.AJUSTES.read_text(encoding="utf-8"))["nueva_clave"] == 1
datos.AJUSTES.unlink()

# ------------------------------------------------------------------ Ocean: the same pixels as 0.2.2
# hash of the element images drawn by version 0.2.2 (same code as huella() below) at 100 % and 150 %
ANTES = {1.0: "137 3013f96fae57b65422b93d2f", 1.5: "137 dbfb72ae7118b4ca9e8ec81c"}


def huella(escala: float) -> str:
    imagenes: dict = {}
    original = tema._Tema.elemento, tema.escala

    def elemento(self, nombre, normal, estados=(), **kw):
        for clave, im in (("", normal), *((" ".join(e[:-1]), e[-1]) for e in estados)):
            if not (clave == "disabled" and nombre.endswith("TCombobox.field")):  # new: the look box
                imagenes[f"{nombre}|{clave}"] = im
        original[0](self, nombre, normal, estados, **kw)

    tema._Tema.elemento, tema.escala = elemento, lambda _w: escala
    root = tk.Tk()
    try:
        tema.aplicar(root).botones(ensenar=True)
    finally:
        tema._Tema.elemento, tema.escala = original
        root.destroy()
    for redonda in (False, True):
        for puesta in (False, True):
            imagenes[f"marca {redonda} {puesta}"] = tema.marca(round(22 * escala), redonda, puesta, s=escala)
    for lado in (16, 44, 160, 256):
        imagenes[f"logo {lado}"] = tema.logo(lado)
    h = hashlib.sha256()
    for clave in sorted(imagenes):
        h.update(f"{clave} {imagenes[clave].size} {imagenes[clave].mode}".encode() + imagenes[clave].tobytes())
    return f"{len(imagenes)} {h.hexdigest()[:24]}"


for escala, esperada in ANTES.items():
    assert huella(escala) == esperada, ("Ocean changed", escala, huella(escala))
print("Ocean element images: identical to 0.2.2")

# ------------------------------------------------------------------ live switching
root = tk.Tk()
fallos: list = []
root.report_callback_exception = lambda *e: fallos.append(e[1])
x = app.App(root, guardar_ajustes=True)
root.geometry("900x560+0+0")
camara = type("C", (), {"stop_event": type("E", (), {"set": lambda s: None})(), "refine": False,
                        "join": lambda s, timeout=None: None})
x.start = lambda: setattr(x, "worker", camara())
imagen = app.np.full((480, 640, 3), 90, app.np.uint8)


def esperar(ms: int = 60) -> None:
    fin = tk.BooleanVar(root, False)
    root.after(ms, fin.set, True)
    root.wait_variable(fin)
    root.update()


def elegir(nombre: str) -> None:
    """Through the list itself, as a user does it."""
    x.combo_tema.current(list(tema.PALETAS).index(nombre))
    x.combo_tema.event_generate("<<ComboboxSelected>>")
    esperar()


def cuadro() -> None:
    x.push({"frame": imagen, "fps": 30.0, "hands": 1, "face": True, "pose": True, "mask": "visible",
            "grab": None, "sub": None, "lento": True})
    esperar(40)


assert x.aj["tema"] == "oceano" and x.combo_tema.instate(("readonly",))
x.toggle_subs()
assert x.subs_on and x.running
for nombre in ("rosa", "oscuro", "oceano"):  # draws the three once
    elegir(nombre)
    cuadro()
cuantas = len(root.tk.call("image", "names"))
for i in range(30):
    nombre = ("rosa", "oscuro", "oceano")[i % 3]
    elegir(nombre)
    assert x.aj["tema"] == ajustes.cargar()["tema"] == nombre
    assert root.cget("bg") == tema.PALETAS[nombre]["BG"]
    assert root.tk.call("ttk::style", "theme", "use") == f"smw_{nombre}"
    assert x.subs_on and x.running and x.panel_subs.winfo_ismapped()
    assert str(x.combo_tema) == str(root.focus_get()), root.focus_get()
    cuadro()
    assert x.aviso_lento.winfo_ismapped() and x.aviso_lento.cget("highlightbackground") == tema.WARN_LINE
    assert x.video.cget("bg") == tema.ESCENARIO
ahora = len(root.tk.call("image", "names"))
assert ahora <= cuantas + 2, ("images pile up", cuantas, ahora)
print(f"30 switches: {cuantas} -> {ahora} images")
x.stop()
x.reset_ui()
assert x.video.cget("bg") == tema.BG

# teach window open: the look cannot change, so no take is lost
elegir("rosa")
ensenar.CARPETA_CAPA = Path(os.environ["SEEMYWORDS_DATA"]) / "capa"
x.abrir_ensenar()
v = x.ventana
v.tomas = [(app.np.zeros((30, 543, 3), app.np.float32), [i / 20 for i in range(30)])]
assert x.combo_tema.instate(("disabled",))
assert v.cget("bg") == tema.PALETAS["rosa"]["BG"]
x.cambiar_tema()
esperar()
assert x.ventana is v and v.winfo_exists() and len(v.tomas) == 1
v.cerrar()
assert x.combo_tema.instate(("readonly",))
x.on_close()

# the saved look is used at the next start
ajustes.guardar({**ajustes.cargar(), "tema": "oscuro"})
root = tk.Tk()
x = app.App(root, guardar_ajustes=False)
root.update()
assert root.cget("bg") == tema.PALETAS["oscuro"]["BG"] and x.combo_tema.get() == app.tr("look.oscuro")
x.on_close()
assert not fallos, fallos
shutil.rmtree(os.environ["SEEMYWORDS_DATA"], ignore_errors=True)
print("LOOKS TEST OK")
