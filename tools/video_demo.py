"""Video de demostración SIN cámara: señas reales de Kaggle -> Segmentador -> Reconocedor -> subtítulos.

Dibuja los landmarks como figura de palitos (vista espejo, como la app) y quema el subtítulo
abajo con subtitulos.dibujar_subtitulo. Así quien no sabe ASL ve que el sistema funciona.
Uso:  .venv\\Scripts\\python.exe tools\\video_demo.py [--senas hello thankyou yes please water]
      [--idioma es|en|ambos] [--salida salidas\\demo_subtitulos.mp4] [--seed 7]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import reconocedor  # noqa: E402,F401  (importa ai_edge_litert ANTES que pandas)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import landmarks as lm  # noqa: E402
import lengua  # noqa: E402
import segmentador  # noqa: E402
import subtitulos  # noqa: E402

FPS = 30.0
DESCANSO = 20
W, H = 960, 720
CREDITO = "Datos: PopSign/DPAN+Georgia Tech (CC BY 4.0) · Modelo: 1.er lugar Kaggle ISLR (MIT)"

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19),
                    (19, 20)]
POSE_CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
             (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
FUENTE = r"C:\Windows\Fonts\segoeui.ttf"


def candidatas(sena: str, df: pd.DataFrame, cache: dict, rng, rec, umbral: float, n_max: int = 10):
    """Elige una muestra real: >=20 cuadros, manos en la mayoría, y bien clasificada en aislado."""
    rutas = [RAIZ / "datos_kaggle" / p for p in df[df.sign == sena].path]
    rutas = [p for p in rutas if p.is_file()]
    rng.shuffle(rutas)
    buenas = []
    for p in rutas:
        a = cache.setdefault(p, lm.parquet_a_array(p))
        if len(a) < 20:
            continue
        manos = np.mean([lm.hay_mano(f) for f in a])
        if manos >= 0.7:
            buenas.append((p, a))
        if len(buenas) >= n_max:
            break
    if not buenas:  # relajar: lo mejor que haya
        todas = sorted(((np.mean([lm.hay_mano(f) for f in cache.setdefault(p, lm.parquet_a_array(p))]) *
                         min(len(cache[p]), 30), p) for p in rutas[:40]), reverse=True)
        buenas = [(p, cache[p]) for _, p in todas[:n_max]]
    mejor = None
    for p, a in buenas[:n_max]:
        top = rec.predecir(a)
        if top[0][0] == sena and top[0][1] >= umbral:
            return p, a, top[0][1], True
        prob = next((pr for s, pr in top if s == sena), 0.0)
        if mejor is None or prob > mejor[2]:
            mejor = (p, a, prob)
    return mejor[0], mejor[1], mejor[2], False


def construir(muestras: list[np.ndarray]):
    """Flujo con 20 cuadros de reposo al inicio y tras cada seña. -> (flujo, [(ini, fin)] por seña)"""
    def reposo(ref):
        f = np.repeat(ref[None], DESCANSO, axis=0).copy()
        f[:, lm.LHAND] = np.nan
        f[:, lm.RHAND] = np.nan
        return f
    partes, rangos, pos = [reposo(muestras[0][0])], [], DESCANSO
    for m in muestras:
        partes.append(m)
        rangos.append((pos, pos + len(m)))
        pos += len(m)
        partes.append(reposo(m[-1]))
        pos += DESCANSO
    return np.concatenate(partes).astype(np.float32), rangos


def pt(f, i):
    x, y = f[i, 0], f[i, 1]
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return int((1 - x) * W), int(y * H)  # espejo horizontal (vista selfie)


def dibujar_figura(img, f):
    def lineas(sl, conn, color, grosor):
        for a, b in conn:
            pa, pb = pt(f, sl.start + a), pt(f, sl.start + b)
            if pa and pb:
                cv2.line(img, pa, pb, color, grosor, cv2.LINE_AA)

    def puntos(sl, color, r, paso=1, n=None):
        for i in range(0, n or (sl.stop - sl.start), paso):
            p = pt(f, sl.start + i)
            if p:
                cv2.circle(img, p, r, color, -1, cv2.LINE_AA)
    for k in range(len(FACE_OVAL)):  # óvalo de la cara
        pa, pb = pt(f, FACE_OVAL[k]), pt(f, FACE_OVAL[(k + 1) % len(FACE_OVAL)])
        if pa and pb:
            cv2.line(img, pa, pb, (140, 120, 90), 1, cv2.LINE_AA)
    puntos(lm.FACE, (110, 100, 80), 1, paso=6)
    lineas(lm.POSE, POSE_CONN, (200, 190, 160), 3)
    puntos(lm.POSE, (230, 220, 190), 4, n=25)
    for sl, col in ((lm.LHAND, (80, 200, 255)), (lm.RHAND, (120, 255, 150))):
        lineas(sl, HAND_CONNECTIONS, col, 3)
        puntos(sl, (255, 255, 255), 3)


def texto(img, s, xy, tam, color=(255, 255, 255)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    from PIL import ImageFont
    ImageDraw.Draw(pil).text(xy, s, font=ImageFont.truetype(FUENTE, tam), fill=color[::-1],
                             stroke_width=1, stroke_fill=(0, 0, 0))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--senas", nargs="+", default=["hello", "thankyou", "yes", "please", "water"])
    ap.add_argument("--idioma", choices=["es", "en", "ambos"], default="ambos")
    ap.add_argument("--salida", default=str(RAIZ / "salidas" / "demo_subtitulos.mp4"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    cfg = lengua.cargar_config()
    umbral = cfg.get("umbral", subtitulos.UMBRAL_DEF)
    rec = reconocedor.Reconocedor(cfg)
    rng = np.random.default_rng(a.seed)
    df = pd.read_csv(RAIZ / "datos_kaggle" / "train.csv")
    cache: dict = {}

    elegidas = []
    for s in a.senas:
        p, arr, prob, ok = candidatas(s, df, cache, rng, rec, umbral)
        elegidas.append((s, p, arr, prob, ok))
        print(f"Muestra para {s}: {p.name} ({len(arr)} cuadros), aislada {prob:.2f}"
              f"{'' if ok else '  [AVISO: no se clasificó bien en aislado; se usa la mejor]'}")
    flujo, rangos = construir([e[2] for e in elegidas])

    salida = Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(salida), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        print("No se pudo abrir el escritor de video")
        return 1

    seg = segmentador.Segmentador()
    ges = subtitulos.GestorSubtitulos(cfg, umbral=umbral, idioma=a.idioma)
    resultados = []  # (seña_reconocida, prob, t0, t1, lat_corte, lat_modelo)
    visibles = []    # índices de cuadros con subtítulo
    frames_png = {}

    def atender(segs, t_ahora):
        for arr, t0, t1 in segs:
            c = time.perf_counter()
            top = rec.predecir(arr)
            li = time.perf_counter() - c
            ges.agregar(top[0][0], top[0][1], t0, t1)
            resultados.append((top[0][0], top[0][1], t0, t1, t_ahora - t1, li))

    for i, f in enumerate(flujo):
        t = i / FPS
        ges.actualizar_manos(lm.hay_mano(f), t)
        atender(seg.empujar(f, t), t)
        img = np.full((H, W, 3), (28, 24, 22), np.uint8)
        dibujar_figura(img, f)
        for (s, _, _, _, _), (r0, r1) in zip(elegidas, rangos):
            if r0 <= i < r1:
                texto(img, f"Seña real (Kaggle): {lengua.etiqueta(cfg, s, a.idioma)}", (12, 8), 26,
                      (255, 220, 120))
        if seg.capturando:
            cv2.circle(img, (W - 40, 40), 14, (0, 0, 230), -1, cv2.LINE_AA)
            texto(img, "capturando", (W - 170, 62), 18, (200, 200, 255))
        txt = ges.texto(t)
        subtitulos.dibujar_subtitulo(img, txt)
        if txt:
            visibles.append(i)
            frames_png[i] = img.copy()
        texto(img, CREDITO, (10, H - 22), 14, (150, 150, 150)) if not txt else None
        if txt:  # el crédito va arriba de la banda del subtítulo para no taparse
            texto(img, CREDITO, (10, H - 120), 14, (170, 170, 170))
            frames_png[i] = img.copy()
        vw.write(img)
    atender(seg.terminar(), len(flujo) / FPS)
    vw.release()

    # hoja de contacto: 2 filas x 3 columnas
    png = salida.with_name(salida.stem + "_hoja.png")
    if visibles:
        idx = [visibles[int(round(k))] for k in np.linspace(0, len(visibles) - 1, 6)]
        mini = [cv2.resize(frames_png[i], (480, 360), interpolation=cv2.INTER_AREA) for i in idx]
        hoja = np.vstack([np.hstack(mini[0:3]), np.hstack(mini[3:6])])
        cv2.imwrite(str(png), hoja)

    # resumen
    palabras = [e[2] for e in ges.eventos()]
    esperado = [e[0] for e in elegidas]
    print("\n=== RESUMEN ===")
    print("Esperado :", " · ".join(esperado))
    print("Producido:", " · ".join(palabras) if palabras else "(nada)")
    print("Idioma:", a.idioma, "| umbral:", umbral, "| segmentos:", len(resultados),
          "| rechazados por umbral:", ges.rechazados)
    for s, p, t0, t1, lc, li in [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in resultados]:
        print(f"  segmento {t0:5.2f}-{t1:5.2f} s -> {lengua.etiqueta(cfg, s, a.idioma)} ({s}) "
              f"prob {p:.2f} | latencia corte {1000 * lc:.0f} ms + modelo {1000 * li:.0f} ms")
    ok = palabras == esperado
    print("COINCIDE EXACTO" if ok else "NO coincide exacto con lo esperado")
    print("Video:", salida)
    print("Hoja :", png if visibles else "(sin subtítulos visibles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
