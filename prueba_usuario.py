"""Modo prueba con usuario: la persona (o quien la acompaña) dice si cada palabra fue correcta.

Guarda SOLO TEXTO en salidas/prueba_usuario_YYYYmmdd_HHMMSS.csv (nunca video ni imágenes):
  time_s, word, word_es, prob, top3, answer
`answer`: correct | wrong | skipped | no_answer | missed_sign
Hilos: `nueva_palabra` la llama el hilo de la cámara; `responder`/`falto`/`cerrar` la interfaz.
"""
from __future__ import annotations

import csv
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import datos
import lengua

COLUMNAS = ["time_s", "word", "word_es", "prob", "top3", "answer"]
RESPUESTAS = ("correct", "wrong", "skipped")


class PruebaUsuario:
    def __init__(self, cfg: dict, carpeta: Path | None = None, t0: float | None = None,
                 ahora: datetime | None = None) -> None:
        self.cfg = cfg
        carpeta = Path(carpeta) if carpeta else datos.salidas(Path(__file__).resolve().parent)
        carpeta.mkdir(parents=True, exist_ok=True)
        marca = (ahora or datetime.now()).strftime("%Y%m%d_%H%M%S")
        self.ruta = carpeta / f"prueba_usuario_{marca}.csv"
        self.t0 = time.perf_counter() if t0 is None else t0
        self._lock = threading.Lock()
        self._pend: dict | None = None   # palabra en espera de respuesta
        self.filas: list[dict] = []
        self.cerrada = False
        with open(self.ruta, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(COLUMNAS)

    # ---------- entrada ----------
    def nueva_palabra(self, t: float, sena: str, prob: float,
                      top: list[tuple[str, float]]) -> None:
        """Una palabra salió en pantalla. Si la anterior seguía sin respuesta se anota como `no_answer`."""
        with self._lock:
            if self.cerrada:
                return
            self._cerrar_pendiente("no_answer")
            self._pend = {"t": t - self.t0, "sena": sena, "prob": prob, "top": list(top[:3])}

    def responder(self, respuesta: str) -> bool:
        """'correct' | 'wrong' | 'skipped' para la palabra pendiente. False si no había ninguna."""
        if respuesta not in RESPUESTAS:
            raise ValueError(respuesta)
        with self._lock:
            if self._pend is None or self.cerrada:
                return False
            self._cerrar_pendiente(respuesta)
            return True

    def falto(self, t: float | None = None) -> None:
        """«Faltó una seña»: la persona señó algo y no salió subtítulo."""
        with self._lock:
            if self.cerrada:
                return
            ahora = (time.perf_counter() if t is None else t) - self.t0
            self._escribir({"t": ahora, "sena": "", "prob": 0.0, "top": []}, "missed_sign")

    @property
    def pendiente(self) -> bool:
        return self._pend is not None

    # ---------- internos ----------
    def _cerrar_pendiente(self, respuesta: str) -> None:
        if self._pend is not None:
            self._escribir(self._pend, respuesta)
            self._pend = None

    def _escribir(self, p: dict, respuesta: str) -> None:
        en = p["sena"]
        es = lengua.etiqueta(self.cfg, en, "es") if en else ""
        top3 = "|".join(f"{s}:{pr:.2f}" for s, pr in p["top"])
        fila = {"time_s": f"{p['t']:.2f}", "word": en, "word_es": es, "prob": f"{p['prob']:.2f}",
                "top3": top3, "answer": respuesta}
        self.filas.append(fila)
        with open(self.ruta, "a", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=COLUMNAS).writerow(fila)

    # ---------- cierre ----------
    def cerrar(self) -> dict:
        """Termina la prueba y devuelve el resumen."""
        with self._lock:
            if not self.cerrada:
                self._cerrar_pendiente("no_answer")
                self.cerrada = True
        return self.resumen()

    def resumen(self) -> dict:
        resp = Counter(f["answer"] for f in self.filas)
        ok, mal = resp["correct"], resp["wrong"]
        mal_palabras = Counter(f["word"] for f in self.filas if f["answer"] == "wrong")
        confundidas = []
        for palabra, n in mal_palabras.most_common(3):
            # con qué otra seña competía (la 2.ª del top-3 de esas filas)
            rivales = Counter(f["top3"].split("|")[1].split(":")[0] for f in self.filas
                              if f["word"] == palabra and f["answer"] == "wrong" and "|" in f["top3"])
            rival = rivales.most_common(1)[0][0] if rivales else ""
            confundidas.append((palabra, n, rival))
        return {"mostradas": sum(resp[k] for k in ("correct", "wrong", "skipped", "no_answer")),
                "correctas": ok, "incorrectas": mal, "omitidas": resp["skipped"],
                "sin_respuesta": resp["no_answer"], "faltaron": resp["missed_sign"],
                "precision": (ok / (ok + mal)) if (ok + mal) else None,
                "confundidas": confundidas, "csv": self.ruta}


def texto_resumen(res: dict, cfg: dict, idioma: str, tr) -> str:
    """Resumen legible (para la ventana al terminar). `tr` = función de textos de i18n."""
    prec = "—" if res["precision"] is None else f"{100 * res['precision']:.0f} %"
    if res["confundidas"]:
        partes = []
        for palabra, n, rival in res["confundidas"]:
            nombre = lengua.etiqueta(cfg, palabra, idioma)
            otra = f" → {lengua.etiqueta(cfg, rival, idioma)}" if rival else ""
            partes.append(f"{nombre}{otra} ({n}×)")
        conf = "; ".join(partes)
    else:
        conf = tr("t.none")
    return tr("t.summary", mostradas=res["mostradas"], correctas=res["correctas"],
              incorrectas=res["incorrectas"], omitidas=res["omitidas"],
              sin_respuesta=res["sin_respuesta"], faltaron=res["faltaron"], precision=prec,
              confundidas=conf, csv=res["csv"])
