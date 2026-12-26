"""Mide cuánto tarda el procesamiento de UN cuadro (sin cámara): 100 iteraciones sobre un cuadro 640x480.

Etapas: Holistic sobre cuadro negro (sin persona el detector corre en cada cuadro: es solo una referencia, no el valor con una persona real),
máscara 3D sobre una cara falsa, dibujo de landmarks falsos, espejo + subtítulo grande quemado + copia
para el video. Además mide `process_and_draw` completo (Holistic + máscara + subtítulo + sesión) sobre cuadro negro.
Uso:  .venv\\Scripts\\python.exe tools\\medir_rendimiento.py [--n 100]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import reconocedor  # noqa: E402,F401  (importa ai_edge_litert ANTES que pandas)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.framework.formats import landmark_pb2  # noqa: E402

import app  # noqa: E402
import capture  # noqa: E402
import exportar  # noqa: E402
import lengua  # noqa: E402
import privacidad  # noqa: E402
import subtitulos  # noqa: E402

W, H = 640, 480


def proto(puntos: np.ndarray) -> landmark_pb2.NormalizedLandmarkList:
    lst = landmark_pb2.NormalizedLandmarkList()
    for x, y, z in puntos:
        lst.landmark.add(x=float(x), y=float(y), z=float(z), visibility=1.0)
    return lst


def resultados_falsos():
    """Cara (óvalo sintético), pose y dos manos con puntos plausibles."""
    ang = np.linspace(0, 2 * np.pi, 468)   # simple oval, enough to measure time
    v = np.c_[7 * np.cos(ang), 9 * np.sin(ang), np.zeros(468)]
    s = 0.40 / (v[:, 1].max() - v[:, 1].min())
    c = (v.max(0) + v.min(0)) / 2
    cara = np.c_[0.5 + (v[:, 0] - c[0]) * s, 0.35 - (v[:, 1] - c[1]) * s, -(v[:, 2] - c[2]) * s]
    ojos = [cara[[33, 133, 159, 145]].mean(0), cara[[362, 263, 386, 374]].mean(0)]
    iris = [p + d for p in ojos for d in ([0, 0, 0], [0.01, 0, 0], [0, -0.01, 0], [-0.01, 0, 0], [0, 0.01, 0])]
    cara = np.vstack([cara, iris])  # 478 puntos
    rng = np.random.default_rng(1)
    pose = np.c_[rng.uniform(0.3, 0.7, 33), rng.uniform(0.2, 0.9, 33), np.zeros(33)]
    pose[0] = (0.5, 0.35, 0)
    mano = lambda cx: np.c_[cx + rng.uniform(-0.05, 0.05, 21), 0.6 + rng.uniform(-0.05, 0.05, 21), np.zeros(21)]  # noqa: E731
    return NS(face_landmarks=proto(cara), pose_landmarks=proto(pose),
              left_hand_landmarks=proto(mano(0.3)), right_hand_landmarks=proto(mano(0.7)))


def medir(fn, n: int) -> float:
    fn()  # calentamiento
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return 1000 * (time.perf_counter() - t) / n


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    n = ap.parse_args().n
    cfg = lengua.cargar_config()
    negro = np.zeros((H, W, 3), np.uint8)
    falsos = resultados_falsos()
    cubrir = privacidad.CubrirRostro(W, H)
    fondo = np.full((H, W, 3), 110, np.uint8)
    cv2.circle(fondo, (W // 2, 170), 80, (120, 150, 200), -1)
    tmp = Path(tempfile.mkdtemp(prefix="senas_perf_"))
    ses = exportar.Sesion(tmp)
    res: dict[str, float] = {}
    with capture.create_holistic(1, refine_face=True) as holistic:
        res["Holistic (cuadro negro, referencia)"] = medir(lambda: capture.process_frame(holistic, negro), n)
        res["Máscara " + ("3D" if cubrir.renderer else "2D") + " (cara falsa)"] = medir(
            lambda: cubrir.aplicar(fondo.copy(), falsos), n)
        dib = fondo.copy()
        res["Dibujar landmarks (cara+pose+manos)"] = medir(
            lambda: capture.draw_landmarks(dib, falsos, show_face=False, show_pose=True, show_hands=True), n)

        def quemar():
            v = cv2.flip(fondo, 1)
            subtitulos.dibujar_subtitulo(v, "Hola · Gracias · Por favor", tam="grande")
            v.copy()  # copia que recibe el grabador
        res["Espejo + subtítulo grande + copia"] = medir(quemar, n)
        total_parcial = sum(res.values())

        # cadena completa real (process_and_draw) con Vivo, máscara y sesión grabando, cuadro negro
        vivo = app.Vivo(cfg)
        vivo.gestor.agregar("hello", 0.9, 0.0, 1.0)
        ses.iniciar(time.perf_counter())
        op = {"aspecto": {"tam": "grande", "pos": "abajo", "contraste": False}, "ritmo": 1,
              "sesion": ses, "quemar": True}
        completo = medir(lambda: app.process_and_draw(
            holistic, negro, (True, False, True), 30.0, cubrir, None, vivo, (0.55, "es", False, False), op), n)
        ses.detener()
    shutil_ok = True
    try:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        shutil_ok = False
    print(f"Rendimiento por cuadro ({n} iteraciones, {W}x{H}, calidad Normal):")
    for k, v in res.items():
        print(f"  {k:<42}{v:7.2f} ms")
    print(f"  {'Suma de etapas':<42}{total_parcial:7.2f} ms  -> máx. ≈ {1000 / total_parcial:5.1f} FPS")
    print(f"  {'process_and_draw completo (con grabación)':<42}{completo:7.2f} ms  -> máx. ≈ {1000 / completo:5.1f} FPS")
    print("Nota: con una persona real Holistic rastrea en vez de detectar y los tiempos cambian; la cámara real limita a ~30 FPS.")
    return 0 if shutil_ok else 1


if __name__ == "__main__":
    sys.exit(main())
