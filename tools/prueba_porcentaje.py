"""Tests the "word and percentage" line: sure, unsure, and no word. No camera."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402
import ajustes  # noqa: E402
import cv2  # noqa: E402
import lengua  # noqa: E402
import numpy as np  # noqa: E402

assert ajustes.POR_DEFECTO["cand"] is True and ajustes._limpiar({"cand": False})["cand"] is False
v = app.Vivo(lengua.cargar_config("asl"))
textos = []
original = app.subtitulos.dibujar_subtitulo
app.subtitulos.dibujar_subtitulo = lambda img, t, c=None, **k: (textos.append(c), original(img, t, c, **k))[1]
v.seg.empujar = lambda arr, t: [(np.zeros((12, 543, 3), np.float32), t - 1, t)]
nada = type("R", (), dict.fromkeys(("face_landmarks", "pose_landmarks", "left_hand_landmarks",
                                    "right_hand_landmarks")))()
for idioma in ("en", "es"):
    app.i18n.set_idioma(idioma)
    for n, salida in enumerate(([("hello", 0.82)], [("hungry", 0.41)], [])):
        v.rec.predecir = lambda *a, s=salida, **k: s
        v.alimentar(nada, 10.0 * (n + 1), (0.55, idioma, False))
        img = np.full((480, 640, 3), 70, np.uint8)
        v.dibujar_extras(img, True, {"pos": "abajo"})
        assert (img[:40] != 70).any()
        if len(sys.argv) > 1:
            cv2.imwrite(str(Path(sys.argv[1]) / f"pct_{idioma}_{n}.png"), img[:60])
print(textos)
assert "82" in textos[0] and "41" in textos[1] and "55" in textos[1]
assert len(textos) == 6 and "82" in textos[3] and "41" in textos[4] and textos[5] == app.tr("s.cand_none")
img = np.full((480, 640, 3), 70, np.uint8)
v.dibujar_extras(img, False, {})
assert (img == 70).all()          # switched off: nothing is drawn
print("WORD AND PERCENTAGE TEST OK")
