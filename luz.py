"""Looks at the raw camera picture: too dark to see the hands, or always exactly the same."""
from __future__ import annotations

import numpy as np

OSCURO, CLARO = 35.0, 45.0      # mean brightness 0..255: warn below OSCURO, stop above CLARO
ESPERA_ON, ESPERA_OFF = 1.0, 0.5  # seconds it must last, so the warning does not flicker


def brillo(frame_bgr: np.ndarray) -> float:
    """Mean brightness of the middle of the picture, where the person is."""
    h, w = frame_bgr.shape[:2]
    return float(frame_bgr[h // 6: h - h // 6: 8, w // 5: w - w // 5: 8].mean())


class AvisoLuz:
    def __init__(self) -> None:
        self.oscuro = False
        self._desde: float | None = None

    def actualizar(self, frame_bgr: np.ndarray, t: float) -> bool:
        """Raw camera frame + time in seconds -> True while the picture is too dark."""
        b = brillo(frame_bgr)
        cambia = b > CLARO if self.oscuro else b < OSCURO
        if not cambia:
            self._desde = None
        elif self._desde is None:
            self._desde = t
        elif t - self._desde >= (ESPERA_OFF if self.oscuro else ESPERA_ON):
            self.oscuro, self._desde = not self.oscuro, None
        return self.oscuro


FIJA_S = 5.0  # a real camera always has some noise; an idle virtual one repeats the same picture


class AvisoFijo:
    def __init__(self) -> None:
        self._previo: np.ndarray | None = None
        self._desde = 0.0

    def actualizar(self, frame_bgr: np.ndarray, t: float) -> bool:
        """True once the picture has been exactly the same for FIJA_S seconds."""
        if self._previo is None or not np.array_equal(frame_bgr, self._previo):
            self._previo, self._desde = frame_bgr.copy(), t  # copy: the landmarks are drawn on the frame
        return t - self._desde >= FIJA_S
