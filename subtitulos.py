"""Subtítulos en vivo (Fase 4): gestor de palabras reconocidas + dibujo del subtítulo.

GestorSubtitulos recibe cada reconocimiento (seña, prob, t_inicio, t_fin), aplica el umbral y el
anti-repetición, mantiene la línea de texto en vivo y un registro completo de eventos para la Fase 5
(.srt): `eventos()` -> [(t_inicio, t_fin, seña, prob)].
"""
from __future__ import annotations

import frases
import lengua

try:
    from PIL import Image, ImageDraw, ImageFont
    HAY_PILLOW = True
except ImportError:  # sin Pillow: texto simple de OpenCV (sin tildes)
    HAY_PILLOW = False

import cv2
import numpy as np

PALABRAS_MAX = 6        # palabras que se muestran a la vez
BORRAR_TRAS = 6.0       # s sin palabras nuevas -> se borra la línea
ANTI_REPETIR = 1.5      # s: misma seña otra vez se ignora (salvo descanso claro entre medio)
DESCANSO_S = 0.4        # s sin manos que cuentan como descanso claro
UMBRAL_DEF = 0.55
BORRAR_FRASE = 8.0      # s que se queda en pantalla una frase formada (más larga: se lee más lento)
SIN_PALABRAS_S = 4.5    # sin palabras nuevas tanto tiempo = fin de frase aunque las manos sigan a la vista
SEPARADOR = " · "
FUENTES = [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]


class GestorSubtitulos:
    def __init__(self, cfg: dict, umbral: float | None = None, idioma: str | None = None,
                 formador: "frases.FormadorFrases | None" = None) -> None:
        self.cfg = cfg
        self.umbral = float(umbral if umbral is not None else cfg.get("umbral", UMBRAL_DEF))
        self.idioma = idioma or cfg.get("idioma_subtitulos", "es")  # 'es' | 'en' | 'ambos'
        self._palabras: list[tuple[str, float]] = []  # (seña, t_agregada)
        self._eventos: list[tuple[float, float, str, float]] = []
        self._sin_manos_desde: float | None = None
        self._descanso = True
        self._ult: tuple[str, float] | None = None  # última aceptada (seña, t_fin)
        self.candidato: tuple[str, float] | None = None  # último top-1 aunque no pase el umbral
        self.rechazados = 0
        # «Formar frases»: sin `formador` se usa el de glosas si el config trae "frases" (un LLM puede ocupar su lugar)
        if formador is None and cfg.get("frases"):
            formador = frases.FormadorPorGlosas(cfg["frases"])
        self.formador = formador
        self.formar = formador is not None          # interruptor (la app lo cambia en vivo)
        self._pend: list[str] = []                  # palabras desde la última pausa
        self._frases: list[tuple[float, str, list[str]]] = []  # (t, frase, palabras originales)

    # ---------- entrada ----------
    def actualizar_manos(self, hay_mano: bool, t: float) -> None:
        """Llamar en cada cuadro: detecta un descanso claro (manos fuera de la imagen)."""
        if hay_mano:
            self._sin_manos_desde = None
        else:
            if self._sin_manos_desde is None:
                self._sin_manos_desde = t
            if t - self._sin_manos_desde >= DESCANSO_S:
                self._descanso = True
        self._cerrar_frase(t)

    def _cerrar_frase(self, t: float) -> None:
        """Tras una pausa (manos fuera ≥2.5 s, o sin palabras nuevas ≥4.5 s) intenta convertir las palabras en frase."""
        if not self._pend:
            return
        pausa = self._sin_manos_desde is not None and t - self._sin_manos_desde >= frases.PAUSA_FRASE
        pausa = pausa or (bool(self._palabras) and t - self._palabras[-1][1] >= SIN_PALABRAS_S)
        if not pausa:
            return
        pend, self._pend = self._pend, []
        if not (self.formar and self.formador) or len(pend) < frases.MIN_PALABRAS:
            return
        try:
            f = self.formador.formar(pend, self.idioma)
        except Exception:  # un formador externo (LLM) nunca debe romper los subtítulos
            f = None
        if f:
            del self._palabras[-min(len(pend), len(self._palabras)):]
            self._frases.append((t, f, pend))

    def agregar(self, sena: str, prob: float, t_ini: float, t_fin: float) -> bool:
        """Registra un reconocimiento. True si pasó a los subtítulos."""
        self.candidato = (sena, prob)
        if prob < self.umbral:
            self.rechazados += 1
            return False
        if (self._ult and self._ult[0] == sena and t_ini - self._ult[1] < ANTI_REPETIR
                and not self._descanso):
            return False
        self._ult = (sena, t_fin)
        self._descanso = False
        self._palabras.append((sena, t_fin))
        self._pend.append(sena)
        del self._palabras[:-PALABRAS_MAX]
        self._eventos.append((t_ini, t_fin, sena, prob))
        return True

    # ---------- salida ----------
    def texto(self, t: float) -> str:
        """Línea de subtítulo a mostrar en el instante t ('' si ya se borró)."""
        if self._palabras and t - self._palabras[-1][1] > BORRAR_TRAS:
            self._palabras.clear()
        self._frases = [f for f in self._frases if t - f[0] <= BORRAR_FRASE]
        if not self._frases:
            return SEPARADOR.join(lengua.etiqueta(self.cfg, s, self.idioma) for s, _ in self._palabras)
        # frases y palabras sueltas en orden de tiempo (palabra tras palabra: « · »; si no, espacio)
        items = sorted([(tt, True, f) for tt, f, _ in self._frases]
                       + [(tt, False, lengua.etiqueta(self.cfg, s, self.idioma)) for s, tt in self._palabras],
                       key=lambda x: x[0])
        out, previo_palabra = "", False
        for _tt, es_frase, txt in items:
            out += (SEPARADOR if previo_palabra and not es_frase else " ") + txt if out else txt
            previo_palabra = not es_frase
        return out

    def texto_pequeno(self, t: float) -> str:
        """Palabras originales de la(s) frase(s) en pantalla, en pequeño: 'HOLA · MI · PROYECTO' ('' si no hay)."""
        idioma = "es" if self.idioma == "ambos" else self.idioma
        return "  |  ".join(SEPARADOR.join(lengua.etiqueta(self.cfg, g, idioma).upper() for g in glosas)
                            for tt, _f, glosas in self._frases if t - tt <= BORRAR_FRASE)

    def eventos(self) -> list[tuple[float, float, str, float]]:
        return list(self._eventos)

    def reiniciar(self) -> None:
        self._palabras.clear()
        self._pend.clear()
        self._frases.clear()
        self._eventos.clear()
        self._ult = self.candidato = None
        self.rechazados = 0


# ---------- dibujo ----------
_cache_fuentes: dict[int, "ImageFont.FreeTypeFont"] = {}


def _fuente(tam: int):
    if tam not in _cache_fuentes:
        f = None
        for ruta in FUENTES:
            try:
                f = ImageFont.truetype(ruta, tam)
                break
            except OSError:
                continue
        _cache_fuentes[tam] = f or ImageFont.load_default()
    return _cache_fuentes[tam]


def _partir(draw, texto: str, fuente, ancho_max: int) -> list[str]:
    """Parte el texto en líneas que quepan en `ancho_max` (máx. 3; si sobra, se recorta el inicio)."""
    lineas, actual = [], ""
    for pal in texto.split(" "):
        prueba = f"{actual} {pal}".strip()
        if actual and draw.textlength(prueba, font=fuente) > ancho_max:
            lineas.append(actual)
            actual = pal
        else:
            actual = prueba
    if actual:
        lineas.append(actual)
    if len(lineas) > 3:
        lineas = ["…" + lineas[-3]] + lineas[-2:]
    return lineas


# divisor de la altura para el tamaño de letra (mediano = el aspecto de siempre)
TAMANOS = {"pequeno": 22, "mediano": 16, "grande": 12}
AMARILLO = (255, 230, 0)
FUENTE_SIMBOLOS = r"C:\Windows\Fonts\seguisym.ttf"


def dibujar_subtitulo(img_bgr: np.ndarray, texto: str, candidato: str | None = None,
                      tam: str | None = None, pos: str = "abajo", contraste: bool = False,
                      pequeno: str | None = None) -> np.ndarray:
    """Dibuja `texto` en una banda (abajo o arriba) y, opcional, un texto gris pequeño `candidato`
    en la esquina contraria. tam: 'pequeno'|'mediano'|'grande' (None = mediano, el aspecto de siempre).
    contraste=True: texto amarillo sobre banda negra opaca. `pequeno`: línea chica bajo el texto (palabras
    originales de una frase formada). Modifica y devuelve la imagen."""
    h, w = img_bgr.shape[:2]
    arriba = pos == "arriba"
    div = TAMANOS.get(tam or "mediano", 16)
    color_txt, alfa = ((*AMARILLO, 255), 255) if contraste else ((255, 255, 255, 255), 150)
    if not HAY_PILLOW:  # respaldo sin tildes
        if texto:
            capture_texto = texto.encode("ascii", "ignore").decode() or "?"
            esc = 0.9 * 16 / div
            y = 40 if arriba else h - 20
            if contraste:
                cv2.rectangle(img_bgr, (0, max(0, y - 36)), (w, min(h, y + 14)), (0, 0, 0), -1)
            cv2.putText(img_bgr, capture_texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, esc,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img_bgr, capture_texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, esc,
                        (0, 230, 255) if contraste else (255, 255, 255), 2, cv2.LINE_AA)
            if pequeno:
                cv2.putText(img_bgr, pequeno.encode("ascii", "ignore").decode(), (10, y + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        if candidato:
            cy = h - 8 if arriba else 20
            cv2.putText(img_bgr, candidato.encode("ascii", "ignore").decode(), (8, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        return img_bgr
    if texto:
        tam_px = max(14, h // div)
        fuente = _fuente(tam_px)
        tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        lineas = _partir(tmp, texto, fuente, int(w * 0.92))
        alto_l = int(tam_px * 1.25)
        tam_p = max(11, int(tam_px * 0.5))
        alto_p = int(tam_p * 1.5) if pequeno else 0
        alto = min(h, alto_l * len(lineas) + tam_px // 2 + alto_p)
        y0 = 0 if arriba else h - alto
        zona = Image.fromarray(cv2.cvtColor(img_bgr[y0:y0 + alto], cv2.COLOR_BGR2RGB)).convert("RGBA")
        capa = Image.new("RGBA", zona.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(capa)
        d.rectangle([0, 0, w, alto], fill=(0, 0, 0, alfa))
        for i, lin in enumerate(lineas):
            x = (w - d.textlength(lin, font=fuente)) / 2
            d.text((x, tam_px // 4 + i * alto_l), lin, font=fuente, fill=color_txt,
                   stroke_width=max(2, tam_px // 12), stroke_fill=(0, 0, 0, 255))
        if pequeno:
            fp = _fuente(tam_p)
            pq = pequeno if d.textlength(pequeno, font=fp) <= w * 0.96 else pequeno[:60] + "…"
            d.text(((w - d.textlength(pq, font=fp)) / 2, tam_px // 4 + len(lineas) * alto_l - 2), pq, font=fp,
                   fill=(215, 215, 215, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))
        zona = Image.alpha_composite(zona, capa).convert("RGB")
        img_bgr[y0:y0 + alto] = cv2.cvtColor(np.asarray(zona), cv2.COLOR_RGB2BGR)
    if candidato:
        tam_px = max(14, h // 22)
        fuente = _fuente(tam_px)
        tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        ancho = min(int(tmp.textlength(candidato, font=fuente)) + 12, w)
        alto = min(int(tam_px * 1.5), h)
        y0 = h - alto if arriba else 0
        zona = Image.fromarray(cv2.cvtColor(img_bgr[y0:y0 + alto, 0:ancho], cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(zona)
        d.text((6, 2), candidato, font=fuente, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        img_bgr[y0:y0 + alto, 0:ancho] = cv2.cvtColor(np.asarray(zona), cv2.COLOR_RGB2BGR)
    return img_bgr


def dibujar_aviso(img_bgr: np.ndarray, texto: str, y_frac: float = 0.1) -> np.ndarray:
    """Franja con un aviso centrado (p. ej. la pregunta del modo prueba). Usa una fuente con símbolos ✓ ✗ ↷."""
    if not texto:
        return img_bgr
    h, w = img_bgr.shape[:2]
    if not HAY_PILLOW:
        cv2.putText(img_bgr, texto.encode("ascii", "ignore").decode(), (10, int(h * y_frac) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 2, cv2.LINE_AA)
        return img_bgr
    tam = max(14, h // 24)
    try:
        fuente = ImageFont.truetype(FUENTE_SIMBOLOS, tam)
    except OSError:
        fuente = _fuente(tam)
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    tw = int(tmp.textlength(texto, font=fuente))
    ancho, alto = min(w, tw + 28), int(tam * 1.7)
    x0, y0 = (w - ancho) // 2, max(0, min(h - alto, int(h * y_frac)))
    zona = Image.fromarray(cv2.cvtColor(img_bgr[y0:y0 + alto, x0:x0 + ancho], cv2.COLOR_BGR2RGB)).convert("RGBA")
    capa = Image.new("RGBA", zona.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    d.rectangle([0, 0, ancho, alto], fill=(20, 20, 20, 215))
    d.text((14, tam * 0.3), texto, font=fuente, fill=(*AMARILLO, 255))
    zona = Image.alpha_composite(zona, capa).convert("RGB")
    img_bgr[y0:y0 + alto, x0:x0 + ancho] = cv2.cvtColor(np.asarray(zona), cv2.COLOR_RGB2BGR)
    return img_bgr
