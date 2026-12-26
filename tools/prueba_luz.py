"""Tests the "too dark" warning and the full-speed setting. No camera."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402  (imports ai_edge_litert first)
import capture  # noqa: E402
import luz  # noqa: E402
import numpy as np  # noqa: E402
import rendimiento  # noqa: E402


def img(v):
    return np.full((480, 640, 3), v, np.uint8)


a = luz.AvisoLuz()
assert not a.actualizar(img(10), 0.0) and not a.actualizar(img(10), 0.9)   # short dips do not warn
assert a.actualizar(img(10), 1.1)
assert a.actualizar(img(40), 3.0) and a.actualizar(img(40), 9.0)           # between limits: no flicker
assert a.actualizar(img(120), 10.0) and not a.actualizar(img(120), 10.6)   # light on: warning goes away
b = luz.AvisoLuz()
assert not any(b.actualizar(img(90), t / 10) for t in range(50))
fondo = img(10); fondo[:, :100] = 255                                      # bright window at one side
assert luz.brillo(fondo) < luz.OSCURO
with capture.create_holistic(0) as h:
    for idioma in ("es", "en"):
        app.i18n.set_idioma(idioma)
        for pos, filas in (("abajo", slice(0, 100)), ("arriba", slice(380, 480))):
            op = {"aspecto": {"pos": pos}}
            sin = app.process_and_draw(h, img(10), (True,) * 3, 30.0, opciones=op)["frame"]
            con = app.process_and_draw(h, img(10), (True,) * 3, 30.0, opciones={**op, "oscuro": True})["frame"]
            assert (sin == 10).all() and (con[filas] != 10).any()
            if len(sys.argv) > 1:
                app.cv2.imwrite(str(Path(sys.argv[1]) / f"oscuro_{idioma}_{pos}.png"), con)
assert rendimiento.velocidad_completa() == (sys.platform == "win32")
print("LIGHT AND SPEED TEST OK")
