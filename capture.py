"""Fase 1: captura de webcam con MediaPipe Holistic (todo local, sin red)."""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework.formats import landmark_pb2

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils
WINDOW = "Captura - Q para salir"


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Abre la cámara (DirectShow en Windows) con la resolución pedida."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def create_holistic(model_complexity: int = 1, refine_face: bool = False):
    """Crea el contexto de Holistic (usar con `with`). refine_face=True da 478 puntos (con iris)."""
    return mp_holistic.Holistic(
        model_complexity=model_complexity,
        refine_face_landmarks=refine_face,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def process_frame(holistic, frame_bgr: np.ndarray):
    """Corre Holistic sobre un frame BGR sin espejar y devuelve los resultados."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False  # evita una copia interna
    results = holistic.process(rgb)
    rgb.flags.writeable = True
    return results


def draw_landmarks(image_bgr: np.ndarray, results, show_face: bool = True,
                   show_pose: bool = True, show_hands: bool = True) -> None:
    """Dibuja cara (contornos finos), pose y manos sobre la imagen, in situ."""
    thin = mp_draw.DrawingSpec(color=(180, 180, 180), thickness=1, circle_radius=0)
    if show_face:
        mp_draw.draw_landmarks(image_bgr, results.face_landmarks,
                               mp_holistic.FACEMESH_CONTOURS, thin, thin)
    if show_pose and results.pose_landmarks is not None:
        pose = results.pose_landmarks
        if not show_face:
            # sin cara: tampoco se dibujan los puntos de la cabeza de la pose (0..10)
            pose = landmark_pb2.NormalizedLandmarkList()
            pose.CopyFrom(results.pose_landmarks)
            for i in range(11):
                pose.landmark[i].visibility = 0.0  # drawing_utils salta los < 0.5
        mp_draw.draw_landmarks(image_bgr, pose, mp_holistic.POSE_CONNECTIONS)
    if show_hands:
        mp_draw.draw_landmarks(image_bgr, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(image_bgr, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)


class FPSCounter:
    """FPS suavizado con media móvil exponencial."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.fps = 0.0
        self._last = time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0.0 else self.alpha * inst + (1 - self.alpha) * self.fps
        return self.fps


def draw_text(image: np.ndarray, text: str, org: tuple[int, int],
              scale: float = 0.8, color: tuple[int, int, int] = (255, 255, 255)) -> None:
    """Texto con contorno oscuro para que se lea sobre cualquier fondo."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, org, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, org, font, scale, color, 2, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description="Captura con MediaPipe Holistic")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--model-complexity", type=int, choices=[0, 1, 2], default=1)
    args = ap.parse_args()

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara {args.camera}. Prueba con otro índice "
              "(--camera 1, --camera 2) y cierra apps que la usen (OBS, Camo).")
        return 1

    fps = FPSCounter()
    with create_holistic(args.model_complexity) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = process_frame(holistic, frame)  # sin espejar
            draw_landmarks(frame, results)
            view = cv2.flip(frame, 1)  # espejo (selfie) solo para mostrar
            draw_text(view, f"FPS: {fps.tick():.1f}", (10, 30))
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
