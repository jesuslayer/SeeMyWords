"""Fase 5: grabar la sesión (video .mp4 + subtítulos .srt) y enviar el subtítulo a OBS.

- `Sesion`: graba EXACTAMENTE lo que ve el público (espejo, máscara, puntos) a 30 fps constantes.
  Los cuadros se escriben según su tiempo real (se duplican/omiten) para que la duración del video
  coincida con el reloj y el .srt quede alineado. La escritura va en un hilo con cola acotada.
- Los cues del .srt copian la línea que había en pantalla (cada cambio = cue nuevo).
- `eventos_a_srt`: modo "una palabra por cue" a partir de GestorSubtitulos.eventos().
- `EscritorTexto`: archivo de texto atómico para OBS (Fuente → Texto → Leer desde archivo).
Sin red de ningún tipo.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import datos
import lengua

FPS = 30
COLA_MAX = 90          # cuadros en espera (3 s); si se llena, se omite un cuadro (la hora lo compensa)
DURACION_MIN = 0.8     # s que dura como mínimo un cue de una palabra


# ---------- .srt ----------
def tiempo_srt(s: float) -> str:
    """Segundos -> HH:MM:SS,mmm (redondeo al milisegundo, nunca negativo)."""
    ms = max(0, int(round(s * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    seg, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{seg:02d},{ms:03d}"


def cues_a_srt(cues: list[tuple[float, float, str]]) -> str:
    """[(t_ini, t_fin, texto)] -> texto .srt (ordenado, sin solaparse, sin cues vacíos)."""
    cues = sorted((c for c in cues if c[2].strip()), key=lambda c: c[0])
    bloques = []
    for i, (a, b, texto) in enumerate(cues):
        if i + 1 < len(cues):
            b = min(b, cues[i + 1][0])
        b = max(b, a + 0.001)
        bloques.append(f"{i + 1}\n{tiempo_srt(a)} --> {tiempo_srt(b)}\n{texto.strip()}\n")
    return "\n".join(bloques)


def eventos_a_srt(eventos: list[tuple[float, float, str, float]], cfg: dict | None = None,
                  idioma: str = "es", t0: float = 0.0, dur_min: float = DURACION_MIN) -> str:
    """Modo una palabra por cue. `eventos` = GestorSubtitulos.eventos() [(t_ini, t_fin, seña, prob)];
    t0 = instante de inicio de la grabación (los tiempos del .srt son relativos a él)."""
    cues = []
    for ini, fin, sena, _p in eventos:
        texto = lengua.etiqueta(cfg, sena, idioma) if cfg else sena
        cues.append((max(0.0, ini - t0), max(fin - t0, ini - t0 + dur_min), texto))
    return cues_a_srt(cues)


def guardar_srt(ruta: Path, srt: str) -> None:
    """UTF-8 con BOM: así los reproductores de Windows ven bien tildes y ñ."""
    Path(ruta).write_text(srt, encoding="utf-8-sig", newline="\n")


class RegistroLineas:
    """Cada vez que cambia la línea de subtítulo se cierra el cue anterior y se abre uno nuevo."""

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self._texto = ""
        self._ini = 0.0
        self.cues: list[tuple[float, float, str]] = []

    def actualizar(self, t: float, texto: str) -> None:
        if texto == self._texto:
            return
        self._cerrar(t)
        self._texto, self._ini = texto, t

    def _cerrar(self, t: float) -> None:
        if self._texto:
            self.cues.append((max(0.0, self._ini - self.t0), max(0.0, t - self.t0), self._texto))

    def terminar(self, t: float) -> list[tuple[float, float, str]]:
        self._cerrar(t)
        self._texto = ""
        return list(self.cues)


# ---------- grabación de la sesión ----------
class Sesion:
    """Grabación de video + .srt. El hilo de la cámara llama `cuadro()`; la interfaz `iniciar()`/`detener()`."""

    def __init__(self, carpeta: Path | None = None, fps: int = FPS) -> None:
        self.carpeta = Path(carpeta) if carpeta else datos.salidas(Path(__file__).resolve().parent)
        self.fps = fps
        self.activa = False
        self.error: str | None = None
        self.omitidos = 0
        self.ruta_mp4: Path | None = None
        self.ruta_srt: Path | None = None
        self._lock = threading.Lock()
        self._cola: queue.Queue = queue.Queue(maxsize=COLA_MAX)
        self._hilo: threading.Thread | None = None
        self._reg: RegistroLineas | None = None
        self.escritos = 0

    def iniciar(self, t0: float, ahora: datetime | None = None) -> Path:
        """Empieza (solo por orden del usuario). `t0` en el reloj de los cuadros (perf_counter)."""
        with self._lock:
            if self.activa:
                raise RuntimeError("La grabación ya está en curso")
            self.carpeta.mkdir(parents=True, exist_ok=True)
            marca = (ahora or datetime.now()).strftime("%Y%m%d_%H%M%S")
            self.ruta_mp4 = self.carpeta / f"sesion_{marca}.mp4"
            self.ruta_srt = self.carpeta / f"sesion_{marca}.srt"
            self.error, self.omitidos, self.escritos = None, 0, 0
            self._cola = queue.Queue(maxsize=COLA_MAX)
            self._reg = RegistroLineas(t0)
            self._t0 = t0
            self._hilo = threading.Thread(target=self._escribir, daemon=True)
            self._hilo.start()
            self.activa = True
            return self.ruta_mp4

    def cuadro(self, t: float, imagen: np.ndarray, texto: str) -> None:
        """Un cuadro tal como lo ve el público (se copia aquí; nunca bloquea la cámara)."""
        if not self.activa:
            return
        with self._lock:
            if not self.activa or self._reg is None:
                return
            self._reg.actualizar(t, texto)
            try:
                self._cola.put_nowait(("f", max(0.0, t - self._t0), imagen.copy()))
            except queue.Full:
                self.omitidos += 1

    def detener(self, t_fin: float | None = None, esperar: float = 60.0) -> tuple[Path, Path] | None:
        """Cierra, vacía la cola y escribe el .srt. Devuelve (mp4, srt) o None si no estaba grabando."""
        with self._lock:
            if not self.activa:
                return None
            self.activa = False
            t_fin = time.perf_counter() if t_fin is None else t_fin
            cues = self._reg.terminar(t_fin) if self._reg else []
            self._cola.put(("fin", t_fin - self._t0, None))  # bloquea un instante si la cola está llena
        if self._hilo:
            self._hilo.join(timeout=esperar)
        guardar_srt(self.ruta_srt, cues_a_srt(cues))
        return self.ruta_mp4, self.ruta_srt

    # --- hilo de escritura ---
    def _escribir(self) -> None:
        escritor = None
        previo = None          # último cuadro recibido (se mantiene hasta que llegue el siguiente)
        sig = 0                # índice del próximo cuadro a escribir
        try:
            while True:
                tipo, t, img = self._cola.get()
                if tipo == "f" and escritor is None:
                    h, w = img.shape[:2]
                    escritor = cv2.VideoWriter(str(self.ruta_mp4), cv2.VideoWriter_fourcc(*"mp4v"),
                                               self.fps, (w, h))
                    if not escritor.isOpened():
                        self.error = "No se pudo crear el archivo de video (códec mp4v)."
                        escritor = None
                        continue
                # índice (redondeo hacia arriba en .5) hasta el que cubre el cuadro anterior
                destino = int(t * self.fps + 0.5)
                if previo is not None and escritor is not None:
                    while sig < destino:
                        escritor.write(previo)
                        sig += 1
                        self.escritos += 1
                if tipo == "fin":
                    break
                previo = img
        except Exception as exc:  # que un fallo del códec no tumbe la app
            self.error = f"Error al escribir el video: {exc}"
        finally:
            if escritor is not None:
                escritor.release()


# ---------- archivo de texto para OBS ----------
class EscritorTexto:
    """Escribe el subtítulo actual en un archivo (UTF-8) solo cuando cambia; reemplazo atómico."""

    def __init__(self, ruta: Path | None = None) -> None:
        self.ruta = Path(ruta) if ruta else datos.salidas(Path(__file__).resolve().parent) / "obs_subtitulo.txt"
        self.ultimo: str | None = None
        self._lock = threading.Lock()

    def escribir(self, texto: str) -> bool:
        """True si escribió (el texto cambió)."""
        with self._lock:
            if texto == self.ultimo:
                return False
            try:
                self.ruta.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.ruta.with_name(self.ruta.name + ".tmp")
                tmp.write_text(texto, encoding="utf-8", newline="")
                for intento in range(5):  # OBS puede estar leyéndolo justo ahora
                    try:
                        os.replace(tmp, self.ruta)
                        break
                    except PermissionError:
                        if intento == 4:
                            raise
                        time.sleep(0.02)
            except OSError:
                return False
            self.ultimo = texto
            return True

    def limpiar(self) -> None:
        """Vacía el archivo solo si alguna vez se escribió algo (no crea archivos de balde)."""
        if self.ultimo:
            self.escribir("")


def abrir_carpeta(ruta: Path) -> None:
    """Abre la carpeta en el Explorador de Windows."""
    try:
        os.startfile(str(Path(ruta).parent))  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        pass
