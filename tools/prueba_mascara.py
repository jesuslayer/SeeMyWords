"""Prueba SIN cámara de privacidad.CubrirRostro con imágenes y puntos inventados.

Uso:  python tools/prueba_mascara.py [carpeta_para_guardar_png]
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import privacidad  # noqa: E402

W, H = 1280, 720
CX, CY, RX, RY = W // 2, H // 2, 110, 150          # la "cara" falsa
FALLOS = []


def ok(cond: bool, msg: str) -> None:
    print(("  OK    " if cond else "  FALLA ") + msg)
    if not cond:
        FALLOS.append(msg)


def lm(x, y):
    return NS(x=x / W, y=y / H, z=0.0, visibility=1.0)


def cara_falsa(dx: float = 0.0):
    """468 puntos en un óvalo; 33 y 263 son los ojos."""
    ang = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    pts = [(CX + dx + RX * np.cos(a), CY + RY * np.sin(a)) for a in ang]
    pts[33], pts[263] = (CX + dx - 50, CY - 35), (CX + dx + 50, CY - 35)
    return NS(landmark=[lm(*q) for q in pts])


def pose_falsa():
    pos = {0: (CX, CY + 10), 7: (CX - 110, CY), 8: (CX + 110, CY)}
    return NS(landmark=[lm(*pos.get(i, (CX + (i - 5) * 18, CY - 20))) for i in range(33)])


def fondo() -> np.ndarray:
    """Ruido fijo: si algo de la zona de la cara queda igual, se ve."""
    return np.random.default_rng(1).integers(0, 256, (H, W, 3), np.uint8)


ZONA = cv2.ellipse(np.zeros((H, W), np.uint8), (CX, CY), (RX, RY), 0, 0, 360, 255, -1) > 0


def visible(img: np.ndarray) -> float:
    """Fracción de píxeles de la cara que siguen idénticos al original."""
    return float(np.mean(np.all(img[ZONA] == fondo()[ZONA], axis=1)))


def main() -> int:
    res = NS(face_landmarks=cara_falsa(), pose_landmarks=pose_falsa())
    sin_cara = NS(face_landmarks=None, pose_landmarks=pose_falsa())
    nada = NS(face_landmarks=None, pose_landmarks=None)
    rota = NS(face_landmarks=NS(landmark=None), pose_landmarks=None)
    imagenes = {}

    c = privacidad.CubrirRostro(W, H)
    ok(c.estado == "visible", "estado inicial")
    for _ in range(3):
        img = c.aplicar(fondo(), res)
    imagenes["mascara"] = img
    ok(c.estado == "oculto (2D)" and visible(img) < 0.01, f"con cara: {c.estado}")

    img = c.aplicar(fondo(), sin_cara)
    ok(c.estado == "oculto (2D)" and visible(img) < 0.01, f"cara perdida con pose: {c.estado}")
    img = c.aplicar(fondo(), nada)
    ok(c.estado == "pixelado (todo)" and visible(img) < 0.01, f"cara perdida sin pose: {c.estado}")
    for _ in range(20):
        img = c.aplicar(fondo(), sin_cara)
    imagenes["pixelado"] = img
    ok(c.estado == "pixelado" and visible(img) < 0.05, f"tras 20 cuadros: {c.estado}")

    img = c.aplicar(fondo(), nada)
    ok(c.estado == "pixelado (todo)" and visible(img) < 0.01, f"sin nada: {c.estado}")
    img = c.aplicar(fondo(), rota)
    ok(c.estado == "pixelado (todo)" and visible(img) < 0.01, f"datos rotos: {c.estado}")

    # salto brusco de la cara: la posición actual debe quedar tapada
    c = privacidad.CubrirRostro(W, H)
    c.aplicar(fondo(), NS(face_landmarks=cara_falsa(-250), pose_landmarks=None))
    ok(visible(c.aplicar(fondo(), res)) < 0.01, "salto brusco")

    original = privacidad.dibujar_mascara
    privacidad.dibujar_mascara = lambda *a, **k: 1 / 0
    try:
        img = privacidad.CubrirRostro(W, H).aplicar(fondo(), res)
        ok(visible(img) < 0.01, "error al dibujar: pixelado")
    finally:
        privacidad.dibujar_mascara = original

    if len(sys.argv) > 1:
        salida = Path(sys.argv[1])
        salida.mkdir(parents=True, exist_ok=True)
        liso = np.full((H, W, 3), 110, np.uint8)    # para revisar el diseño
        imagenes["diseno"] = privacidad.CubrirRostro(W, H).aplicar(liso, res)
        for nombre, img in imagenes.items():
            cv2.imwrite(str(salida / f"{nombre}.png"), img)

    print("PRUEBA MASCARA OK" if not FALLOS else f"PRUEBA MASCARA: {len(FALLOS)} FALLOS")
    return 1 if FALLOS else 0


if __name__ == "__main__":
    sys.exit(main())
