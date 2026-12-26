"""Fase 2: grabar ejemplos de señas con la webcam (ventana de OpenCV).

Teclas 1..9 y 0 = las señas (8 en «Mi frase») en el orden del config; n = "nada" (modo continuo, otra vez n lo detiene);
q / Esc = salir. Cada clip = 30 cuadros de landmarks -> data/<clase>/yo_<fecha>.npy (ver landmarks.py).
La clase `Grabador` se reutiliza desde app.py.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

import datos
import landmarks
import lengua

RAIZ = Path(__file__).resolve().parent
CUENTA_ATRAS = 1.5      # segundos de 3-2-1
MENSAJE_SEG = 2.5       # cuánto dura un mensaje en pantalla
MIN_MANOS = 0.5         # se rechaza el clip si hay mano en <= 50% de los cuadros
REPOSO, CUENTA, GRABANDO, GUARDADO = "reposo", "cuenta", "grabando", "guardado"


def sin_tildes(texto: str) -> str:
    """OpenCV no dibuja tildes ni ñ: se muestran sin ellas."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


class Grabador:
    """Máquina de estados: reposo -> cuenta atrás -> grabando -> guardado -> reposo.
    Se alimenta con `actualizar(results, t)` en cada cuadro (t en segundos, reloj monótono)."""

    def __init__(self, cfg: dict, carpeta_data: Path | None = None, n: int | None = None,
                 cuenta_atras: float = CUENTA_ATRAS) -> None:
        self.cfg = cfg
        self.data = Path(carpeta_data) if carpeta_data else (datos.DATOS if datos.CONGELADO else RAIZ) / cfg.get("carpeta_datos", "data")
        self.n = n or int(cfg.get("sequence_length", 30))
        self.cuenta_atras = cuenta_atras
        self.estado = REPOSO
        self.clase = ""
        self.continuo = False
        self._t0 = 0.0
        self._cuadros: list[np.ndarray] = []
        self._mensaje = ""
        self._mensaje_hasta = 0.0
        self._fin_guardado = 0.0
        self._conteos: dict[str, dict[str, int]] | None = None
        self.ultimo_guardado: Path | None = None

    # ---------- control ----------
    @property
    def ocupado(self) -> bool:
        return self.estado != REPOSO

    def iniciar(self, clase: str, t: float, continuo: bool = False) -> bool:
        if self.ocupado or clase not in self.cfg["clases"]:
            return False
        self.clase, self.continuo = clase, continuo
        self.estado, self._t0 = CUENTA, t
        self._cuadros = []
        return True

    def detener(self) -> None:
        self.estado, self.continuo, self._cuadros = REPOSO, False, []

    def _msg(self, texto: str, t: float) -> None:
        self._mensaje, self._mensaje_hasta = texto, t + MENSAJE_SEG

    # ---------- por cuadro ----------
    def actualizar(self, results, t: float) -> dict:
        """Avanza la máquina con los resultados de este cuadro. Devuelve info para dibujar."""
        guardado = None
        if self.estado == CUENTA and t - self._t0 >= self.cuenta_atras and not self.continuo:
            self.estado = GRABANDO
        elif self.estado == CUENTA and self.continuo:
            self.estado = GRABANDO  # modo continuo: sin cuenta atrás entre clips
        if self.estado == GRABANDO:
            self._cuadros.append(landmarks.results_to_array(results))
            if len(self._cuadros) >= self.n:
                guardado = self._terminar(t)
        elif self.estado == GUARDADO and t >= self._fin_guardado:
            self.estado = REPOSO
        quedan = max(self.cuenta_atras - (t - self._t0), 0.0)
        return {"estado": self.estado, "clase": self.clase,
                "cuenta": max(1, math.ceil(quedan / (self.cuenta_atras / 3))) if self.estado == CUENTA else None,
                "cuadros": len(self._cuadros), "total": self.n, "continuo": self.continuo,
                "mensaje": self._mensaje if t < self._mensaje_hasta else "",
                "guardado": guardado}

    def _terminar(self, t: float) -> Path | None:
        seq = np.stack(self._cuadros).astype(np.float32)
        self._cuadros = []
        con_mano = np.mean([landmarks.hay_mano(f) for f in seq])
        es_nada = self.clase == self.cfg["idle_class"]
        if not es_nada and con_mano <= MIN_MANOS:
            self._msg("No se vio la mano. Repite la seña.", t)
            self.estado = GUARDADO
            self._fin_guardado = t + 0.8
            self.continuo = False
            return None
        carpeta = self.data / self.clase
        carpeta.mkdir(parents=True, exist_ok=True)
        ahora = datetime.now()
        nombre = f"yo_{ahora:%Y%m%d_%H%M%S}_{ahora.microsecond // 1000:03d}.npy"
        ruta = carpeta / nombre
        np.save(ruta, seq)
        self._conteos = None
        self.ultimo_guardado = ruta
        self._msg(f"Guardado: {lengua.etiqueta(self.cfg, self.clase)}", t)
        if self.continuo:
            self.estado = CUENTA  # sigue otro clip de inmediato
        else:
            self.estado = GUARDADO
            self._fin_guardado = t + 0.8
        return ruta

    # ---------- conteos ----------
    def conteos(self) -> dict[str, dict[str, int]]:
        """{clase: {"yo": n, "kaggle": n}} (se recalcula solo después de guardar)."""
        if self._conteos is None:
            c = {}
            for clase in self.cfg["clases"]:
                d = self.data / clase
                c[clase] = {"yo": len(list(d.glob("yo_*.npy"))) if d.is_dir() else 0,
                            "kaggle": len(list(d.glob("kaggle_*.npy"))) if d.is_dir() else 0}
            self._conteos = c
        return self._conteos


def dibujar_overlay(view: np.ndarray, info: dict) -> None:
    """Cuenta atrás / GRABANDO / mensaje sobre la imagen YA espejada (texto sin espejo)."""
    import cv2
    h, w = view.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    def texto(t, org, escala, color, grosor=2):
        t = sin_tildes(t)
        cv2.putText(view, t, org, font, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
        cv2.putText(view, t, org, font, escala, color, grosor, cv2.LINE_AA)

    if info["estado"] == CUENTA and info["cuenta"] is not None and not info["continuo"]:
        s = str(info["cuenta"])
        (tw, th), _ = cv2.getTextSize(s, font, 5, 8)
        texto(s, ((w - tw) // 2, (h + th) // 2), 5, (0, 255, 255), 8)
    elif info["estado"] == GRABANDO:
        cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
        texto(f"GRABANDO {info['cuadros']}/{info['total']}", (52, 40), 0.9, (0, 0, 255))
    if info["mensaje"]:
        texto(info["mensaje"], (10, h - 15), 0.8, (255, 255, 255))


def main() -> int:
    ap = argparse.ArgumentParser(description="Grabar señas (landmarks) con la webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--ocultar-rostro", action="store_true")
    ap.add_argument("--lengua", default=None, help="vocabulario (carpeta de config/), p. ej. asl_mi_frase")
    args = ap.parse_args()

    import cv2
    import capture
    import privacidad

    cfg = lengua.cargar_config(args.lengua)
    signs = cfg["signs"]
    teclas = {ord(k): s for k, s in zip("1234567890", signs)}
    cap = capture.open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        print(f"No se pudo abrir la cámara {args.camera}. Prueba --camera 1 y cierra OBS, Camo o Zoom.")
        return 1
    graba = Grabador(cfg)
    cubrir = None  # se crea en este mismo hilo
    ventana = "Grabar senas - Q para salir"
    with capture.create_holistic(1, refine_face=args.ocultar_rostro) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = capture.process_frame(holistic, frame)   # landmarks ANTES de dibujar
            info = graba.actualizar(results, time.perf_counter())
            if args.ocultar_rostro:
                if cubrir is None:
                    cubrir = privacidad.CubrirRostro(frame.shape[1], frame.shape[0])
                frame = cubrir.aplicar(frame, results)   # solo para mostrar
            capture.draw_landmarks(frame, results, show_face=not args.ocultar_rostro)
            view = cv2.flip(frame, 1)
            dibujar_overlay(view, info)
            cont = graba.conteos()
            y = 60
            capture.draw_text(view, "Teclas: 1-9,0 senas | n = nada (continuo)", (10, y), 0.5)
            for k, s in zip("1234567890", signs):
                y += 20
                c = cont[s]
                capture.draw_text(view, sin_tildes(f"{k} {lengua.etiqueta(cfg, s)}: yo {c['yo']} / kaggle {c['kaggle']}"),
                                  (10, y), 0.5, (0, 255, 0) if graba.clase == s and graba.ocupado else (255, 255, 255))
            c = cont[cfg["idle_class"]]
            capture.draw_text(view, f"n Nada: yo {c['yo']}", (10, y + 20), 0.5)
            cv2.imshow(ventana, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                if graba.continuo:
                    graba.detener()
                else:
                    graba.iniciar(cfg["idle_class"], time.perf_counter(), continuo=True)
            elif key in teclas:
                graba.iniciar(teclas[key], time.perf_counter())
            if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
