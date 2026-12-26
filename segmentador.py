"""Segmentador: corta el flujo en vivo de landmarks en señas sueltas (Fase 4).

El modelo se entrenó con señas AISLADAS, así que hay que decidir dónde empieza y termina cada una.
Se alimenta cuadro a cuadro con `empujar(frame (543,3), t)` y devuelve los segmentos terminados
como [(frames (T,543,3) float32, t_inicio, t_fin)].

Reglas
- "Activo": hay al menos una mano Y (la muñeca está por encima de la cadera O la mano se mueve).
- Empieza tras INICIO_FRAMES cuadros activos seguidos, con PREROLL cuadros de antes.
- Termina si: no hay manos durante AUSENTE_FRAMES, o las manos quedan casi quietas durante
  QUIETA_FRAMES (pausa), o el segmento llega a MAX_FRAMES (corte forzado; sigue con uno nuevo).
- Se recortan los cuadros finales inactivos y se descartan segmentos de menos de MIN_FRAMES
  (o sin casi movimiento).

Caso real: sentado ante la mesa las manos pueden quedarse visibles descansando. La regla de quietud
corta la seña al hacer una pausa, y después de una pausa por quietud NO se vuelve a empezar hasta que
haya movimiento (o las manos desaparezcan y vuelvan a entrar), así una mano en reposo no genera
señas fantasma.

Ajustes: constantes de abajo, o `Segmentador(quieta_frames=14, ...)` para cambiarlas.
"""
from __future__ import annotations

from collections import deque

import numpy as np

import landmarks as lm

INICIO_FRAMES = 2      # cuadros activos seguidos para empezar
PREROLL = 4            # cuadros previos que se incluyen al empezar
AUSENTE_FRAMES = 8     # sin manos tantos cuadros -> fin
QUIETA_FRAMES = 10     # manos quietas tantos cuadros -> fin (pausa)
MAX_FRAMES = 90        # largo máximo (~3 s a 30 fps) -> corte forzado
MIN_FRAMES = 10        # menos que esto se descarta
MIN_MOVIDOS = 3        # mínimo de cuadros con movimiento para aceptar un segmento
VEL_QUIETA = 0.012     # velocidad media de la mano (anchos de hombro por cuadro) bajo la cual está quieta
MARGEN_FINAL = 2       # cuadros que se dejan tras el último con movimiento al recortar
ANCHO_HOMBROS_DEF = 0.25  # si no se ve la pose (coordenadas normalizadas)

_L_MUNECA, _R_MUNECA = lm.LHAND.start, lm.RHAND.start
_HOMBRO_I, _HOMBRO_D = lm.POSE.start + 11, lm.POSE.start + 12
_CADERA_I, _CADERA_D = lm.POSE.start + 23, lm.POSE.start + 24


class Segmentador:
    def __init__(self, **kw) -> None:
        self.p = dict(inicio_frames=INICIO_FRAMES, preroll=PREROLL, ausente_frames=AUSENTE_FRAMES,
                      quieta_frames=QUIETA_FRAMES, max_frames=MAX_FRAMES, min_frames=MIN_FRAMES,
                      min_movidos=MIN_MOVIDOS, vel_quieta=VEL_QUIETA, margen_final=MARGEN_FINAL)
        desconocidos = set(kw) - set(self.p)
        if desconocidos:
            raise TypeError(f"Parámetros desconocidos: {sorted(desconocidos)}")
        self.p.update(kw)
        self.reiniciar()

    def reiniciar(self) -> None:
        self._previos: deque = deque(maxlen=self.p["preroll"] + self.p["inicio_frames"])
        self._prev_manos: np.ndarray | None = None  # puntos de mano del cuadro anterior (42,2)
        self._ancho = ANCHO_HOMBROS_DEF
        self._seg: list | None = None  # [(frame, t, presente, movido)]
        self._activos = 0
        self._ausente = 0
        self._quieta = 0
        self._armado = True  # puede empezar con manos quietas por encima de la cadera
        self.ultima_velocidad = 0.0

    @property
    def capturando(self) -> bool:
        return self._seg is not None

    # ---------- medidas por cuadro ----------
    def _medir(self, f: np.ndarray):
        """-> (hay_mano, sobre_cadera, velocidad, puntos_mano)"""
        izq, der = f[lm.LHAND, :2], f[lm.RHAND, :2]
        pts = np.concatenate([izq, der])
        ok = np.isfinite(pts[:, 0])
        hay = bool(ok.any())
        hi, hd = f[_HOMBRO_I, :2], f[_HOMBRO_D, :2]
        if np.isfinite(hi).all() and np.isfinite(hd).all():
            ancho = float(np.linalg.norm(hi - hd))
            if ancho > 0.02:
                self._ancho = ancho
        if not hay:
            return False, False, 0.0, None
        # ¿muñeca por encima de la cadera? (y crece hacia abajo)
        cad = f[[_CADERA_I, _CADERA_D], 1]
        cad = cad[np.isfinite(cad)]
        sobre = True
        if cad.size:
            y_cad = float(cad.mean())
            munecas = [f[i, 1] for i, lado in ((_L_MUNECA, izq), (_R_MUNECA, der))
                       if np.isfinite(f[i, 1])]
            if not munecas:  # muñeca sin punto: usar el centro de la mano
                munecas = [float(np.nanmean(pts[ok, 1]))]
            sobre = min(munecas) < y_cad
        # velocidad media de los puntos visibles en ambos cuadros
        vel = None
        if self._prev_manos is not None:
            ambos = ok & np.isfinite(self._prev_manos[:, 0])
            if ambos.sum() >= 5:
                d = np.linalg.norm(pts[ambos] - self._prev_manos[ambos], axis=1)
                vel = float(d.mean()) / self._ancho
        if vel is None:  # mano recién aparecida: cuenta como movimiento
            vel = 1.0
        return True, sobre, vel, np.where(ok[:, None], pts, np.nan)

    # ---------- entrada ----------
    def empujar(self, frame: np.ndarray, t: float) -> list[tuple[np.ndarray, float, float]]:
        """Procesa un cuadro (543,3) con su tiempo (s). Devuelve los segmentos que terminaron."""
        p = self.p
        hay, sobre, vel, pts = self._medir(frame)
        self._prev_manos = pts
        self.ultima_velocidad = vel
        movida = hay and vel > p["vel_quieta"]
        activo = hay and (movida or (sobre and self._armado))
        salida: list = []

        if self._seg is None:
            self._previos.append((frame, t))
            if hay:
                self._ausente = 0
            else:
                self._ausente += 1
                self._activos = 0
                if self._ausente >= p["ausente_frames"]:
                    self._armado = True
            if hay and not movida and not self._armado:
                self._activos = 0
            elif activo:
                self._activos += 1
            else:
                self._activos = 0
            if self._activos >= p["inicio_frames"]:
                self._seg = [(f, tt, True, True) for f, tt in self._previos]
                self._quieta = 0
                self._ausente = 0
                self._activos = 0
            return salida

        # dentro de un segmento
        self._seg.append((frame, t, hay, movida))
        self._ausente = 0 if hay else self._ausente + 1
        self._quieta = self._quieta + 1 if (hay and not movida) else 0
        if movida:
            self._armado = True
        if self._ausente >= p["ausente_frames"]:
            self._cerrar(salida, rearmar=True)
        elif self._quieta >= p["quieta_frames"]:
            self._cerrar(salida, rearmar=False)
        elif len(self._seg) >= p["max_frames"]:
            self._cerrar(salida, rearmar=True, continuar=True)
        return salida

    def terminar(self) -> list[tuple[np.ndarray, float, float]]:
        """Fin del flujo: cierra el segmento abierto (si lo hay)."""
        salida: list = []
        if self._seg is not None:
            self._cerrar(salida, rearmar=True)
        return salida

    # ---------- cierre ----------
    def _cerrar(self, salida: list, rearmar: bool, continuar: bool = False) -> None:
        p = self.p
        seg = self._seg
        self._seg = None
        movidos = sum(1 for s in seg if s[3] and s[2])
        ult = max((i for i, s in enumerate(seg) if s[2] and s[3]), default=-1)
        fin = min(len(seg), ult + 1 + p["margen_final"])
        seg_rec = seg[:fin] if not continuar else seg
        if len(seg_rec) >= p["min_frames"] and movidos >= p["min_movidos"]:
            arr = np.stack([s[0] for s in seg_rec]).astype(np.float32)
            salida.append((arr, seg_rec[0][1], seg_rec[-1][1]))
        self._quieta = 0
        self._armado = rearmar
        self._ausente = 0
        self._activos = 0
        self._previos.clear()
        if continuar:  # corte forzado: sigue con un segmento nuevo desde los últimos cuadros
            cola = seg[-p["preroll"]:]
            self._seg = [(f, tt, True, True) for f, tt, _, _ in cola]
