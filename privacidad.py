"""Privacidad: tapa el rostro antes de mostrar o guardar nada.

La máscara es un diseño propio y simple (óvalo liso, dos ojos y una sonrisa), sin parecido
con ningún personaje. Si algo falla o se pierde la cara, se pixela: nunca se muestra el rostro.

Ojo: la expresión facial es parte de la gramática de ASL. Tapar la cara quita significado
para quienes señan y miran el video.

Uso:  cubrir = CubrirRostro(w, h);  frame = cubrir.aplicar(frame_bgr, results)
(frame SIN espejar; el espejo se aplica después). `cubrir.estado` dice qué se está viendo.
Solo tapa a UNA persona (la que detecta MediaPipe).
"""
from __future__ import annotations

import cv2
import numpy as np

PERDIDA_MAX = 12     # cuadros que se sigue dibujando la máscara con la cara perdida
MOSAICO = 24         # el recorte se reduce a 1/24 y se vuelve a ampliar
SUAVE_ANT, SUAVE_NUEVO = 0.45, 0.55

# índices de MediaPipe Face Mesh: comisuras externas de los ojos
OJO_A, OJO_B = 33, 263

# colores BGR de la máscara
COLOR = (150, 140, 60)     # verde azulado liso
BORDE = (100, 90, 35)
TRAZO = (245, 245, 245)


def pixelar_elipse(frame: np.ndarray, centro: tuple[float, float], rx: float, ry: float) -> None:
    """Mosaico fuerte dentro de una elipse (in situ)."""
    h, w = frame.shape[:2]
    cx, cy = float(centro[0]), float(centro[1])
    x0, x1 = max(int(cx - rx) - 2, 0), min(int(cx + rx) + 3, w)
    y0, y1 = max(int(cy - ry) - 2, 0), min(int(cy + ry) + 3, h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = frame[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    pequeno = cv2.resize(roi, (max(rw // MOSAICO, 1), max(rh // MOSAICO, 1)),
                         interpolation=cv2.INTER_AREA)
    mosaico = cv2.resize(pequeno, (rw, rh), interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((rh, rw), np.uint8)
    cv2.ellipse(mask, (int(cx - x0), int(cy - y0)), (max(int(rx), 1), max(int(ry), 1)),
                0, 0, 360, 255, -1)
    roi[mask > 0] = mosaico[mask > 0]


def pixelar_todo(frame: np.ndarray) -> None:
    """Mosaico sobre toda la imagen (in situ)."""
    h, w = frame.shape[:2]
    chico = cv2.resize(frame, (max(1, w // 32), max(1, h // 32)), interpolation=cv2.INTER_AREA)
    frame[:] = cv2.resize(chico, (w, h), interpolation=cv2.INTER_NEAREST)


def dibujar_mascara(frame: np.ndarray, puntos: np.ndarray, angulo: float) -> None:
    """Óvalo opaco que encierra todos los `puntos` (N, 2), girado `angulo` radianes (in situ)."""
    co, se = np.cos(angulo), np.sin(angulo)
    giro = np.array([[co, -se], [se, co]])
    local = puntos @ giro                      # coordenadas alineadas con la cabeza
    mn, mx = local.min(axis=0), local.max(axis=0)
    cl = (mn + mx) / 2
    ancho, alto = (mx - mn) / 2
    rx, ry = ancho * 1.35 + 6, alto * 1.45 + 6  # margen: cubre frente, mentón y orillas
    cl = cl - np.array([0.0, alto * 0.12])      # un poco hacia arriba, por el cabello
    centro = cl @ giro.T

    def punto(dx: float, dy: float) -> tuple[int, int]:
        q = centro + np.array([dx * rx, dy * ry]) @ giro.T
        return int(round(q[0])), int(round(q[1]))

    c = punto(0, 0)
    ejes = (max(int(rx), 1), max(int(ry), 1))
    grados = float(np.degrees(angulo))
    grosor = max(2, int(rx * 0.04))
    cv2.ellipse(frame, c, ejes, grados, 0, 360, COLOR, -1, cv2.LINE_AA)
    cv2.ellipse(frame, c, ejes, grados, 0, 360, BORDE, grosor, cv2.LINE_AA)
    for lado in (-0.34, 0.34):                  # ojos: dos puntos
        cv2.circle(frame, punto(lado, -0.1), max(2, int(rx * 0.085)), TRAZO, -1, cv2.LINE_AA)
    boca = np.array([punto(x, 0.34 + 0.13 * (1 - (x / 0.34) ** 2))
                     for x in np.linspace(-0.34, 0.34, 15)], np.int32)
    cv2.polylines(frame, [boca], False, TRAZO, grosor + 1, cv2.LINE_AA)


class CubrirRostro:
    def __init__(self, w: int, h: int, usar_3d: bool = True) -> None:
        """`usar_3d` se acepta por compatibilidad; la máscara actual es solo 2D."""
        self.w, self.h = w, h
        self.renderer = None
        self.estado = "visible"
        self._suave: np.ndarray | None = None
        self._angulo = 0.0
        self._perdida = 0

    # ---------- utilidades ----------
    def _puntos(self, results) -> np.ndarray | None:
        lm = results.face_landmarks
        if lm is None or len(lm.landmark) < 468:
            return None
        h, w = self.h, self.w
        p = np.array([(l.x * w, l.y * h) for l in lm.landmark[:468]], np.float64)
        return p if np.isfinite(p).all() else None

    def _pixelar_cabeza(self, frame: np.ndarray, pose) -> bool:
        """Mosaico sobre la cabeza según la pose (puntos 0..10). False si no hay datos."""
        if pose is None:
            return False
        h, w = frame.shape[:2]
        lm = pose.landmark
        cabeza = np.array([(lm[i].x * w, lm[i].y * h) for i in range(11)])
        if not np.isfinite(cabeza).all():
            return False
        nariz, oreja_i, oreja_d = cabeza[0], cabeza[7], cabeza[8]
        if not (-0.1 * w <= nariz[0] <= 1.1 * w and -0.1 * h <= nariz[1] <= 1.1 * h):
            return False   # cabeza estimada fuera de la imagen: no es fiable
        centro = (nariz + oreja_i + oreja_d) / 3
        d = float(np.linalg.norm(oreja_i - oreja_d))
        d = max(d, float(np.ptp(cabeza[:, 0])), 0.08 * h)   # vista de perfil: orejas casi juntas
        r = 1.6 * d
        pixelar_elipse(frame, (centro[0], centro[1] - 0.15 * r), r * 0.9, r)
        return True

    def _sin_cara(self, frame: np.ndarray, pose) -> str:
        """Pixela la cabeza, o toda la imagen si no se sabe dónde está."""
        if self._pixelar_cabeza(frame, pose):
            return "pixelado"
        pixelar_todo(frame)
        return "pixelado (todo)"

    # ---------- principal ----------
    def aplicar(self, frame_bgr: np.ndarray, results) -> np.ndarray:
        """Modifica y devuelve el cuadro. Ante cualquier error: imagen pixelada o negra."""
        frame = frame_bgr
        try:
            self._aplicar(frame, results)
        except Exception as exc:
            print("Error tapando la cara, pixelo todo:", exc)
            self._suave = None
            try:
                pixelar_todo(frame)
                self.estado = "pixelado (todo)"
            except Exception:
                frame = np.zeros_like(frame_bgr)
                self.estado = "pixelado (todo)"
        return frame

    def _aplicar(self, frame: np.ndarray, results) -> None:
        p = self._puntos(results)
        pose = getattr(results, "pose_landmarks", None)
        if p is not None:
            self._perdida = 0
            self._suave = p if self._suave is None else self._suave * SUAVE_ANT + p * SUAVE_NUEVO
            dx, dy = self._suave[OJO_B] - self._suave[OJO_A]
            self._angulo = float(np.arctan2(dy, dx))
            # suavizados + actuales: al moverse rápido no queda cara fuera de la máscara
            dibujar_mascara(frame, np.vstack([self._suave, p]), self._angulo)
            self.estado = "oculto (2D)"
            return

        # cara perdida
        if self._suave is not None and self._perdida < PERDIDA_MAX:
            self._perdida += 1
            # la cara pudo moverse: primero se pixela, encima va la máscara anterior
            estado = self._sin_cara(frame, pose)
            dibujar_mascara(frame, self._suave, self._angulo)
            self.estado = "oculto (2D)" if estado == "pixelado" else estado
            return
        self._suave = None
        self.estado = self._sin_cara(frame, pose)
