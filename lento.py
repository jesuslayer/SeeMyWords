"""Decides when to say that the analysis is too slow to catch every sign. No Tk, no camera."""
from __future__ import annotations

ARRANQUE_S = 5.0                  # the first frames are always slow (models loading)
BAJO, ALTO = 20.0, 23.0           # frames per second: warn below BAJO, stop above ALTO
ESPERA_ON, ESPERA_OFF = 5.0, 3.0  # seconds it must last, so the warning does not flicker

_UN_PASO = {"alta": "normal", "normal": "rapida"}


def siguiente(calidad: str) -> str | None:
    """One quality step down, or None if already at the fastest."""
    return _UN_PASO.get(calidad)


class AvisoLento:
    """One per camera start."""

    def __init__(self) -> None:
        self.lento = False
        self._inicio: float | None = None
        self._desde: float | None = None

    def actualizar(self, fps: float, t: float, oscuro: bool = False) -> bool:
        """Smoothed FPS + time in seconds -> True while the warning must show."""
        if self._inicio is None:
            self._inicio = t
        if oscuro:  # poor light also lowers the FPS: the dark warning speaks first, we start over
            self.lento, self._desde = False, None
        elif t - self._inicio >= ARRANQUE_S:
            if not (fps > ALTO if self.lento else fps < BAJO):
                self._desde = None
            elif self._desde is None:
                self._desde = t
            elif t - self._desde >= (ESPERA_OFF if self.lento else ESPERA_ON):
                self.lento, self._desde = not self.lento, None
        return self.lento
