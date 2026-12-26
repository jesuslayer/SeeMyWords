"""Prueba de la Fase 4 SIN cámara: flujos "en vivo" simulados con secuencias reales de Kaggle.

Une 3 señas de demo al azar con descansos (12 cuadros) y las pasa cuadro a cuadro por
Segmentador -> Reconocedor -> GestorSubtitulos. Dos variantes de descanso:
  A) manos fuera de la imagen (NaN)    B) manos visibles pero quietas (último cuadro repetido).
Uso:  .venv\\Scripts\\python.exe tools\\prueba_fase4.py [--flujos 30] [--semilla 1]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import reconocedor  # noqa: E402,F401  (importa ai_edge_litert ANTES que pandas)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import landmarks  # noqa: E402
import lengua  # noqa: E402
import segmentador  # noqa: E402
import subtitulos  # noqa: E402

FPS = 30.0
DESCANSO = 12
SALIDA_PNG = Path(tempfile.gettempdir()) / "seemywords_prueba" / "subtitulo_prueba.png"


def descanso(ref: np.ndarray, quieto: bool) -> np.ndarray:
    """12 cuadros de reposo: manos NaN (A) o el cuadro `ref` repetido (B)."""
    f = np.repeat(ref[None], DESCANSO, axis=0).copy()
    if not quieto:
        f[:, landmarks.LHAND] = np.nan
        f[:, landmarks.RHAND] = np.nan
    return f


def construir(muestras: list[np.ndarray], quieto: bool) -> np.ndarray:
    partes = [descanso(muestras[0][0], quieto=False)]
    for i, m in enumerate(muestras):
        partes.append(m)
        partes.append(descanso(m[-1], quieto))
    return np.concatenate(partes).astype(np.float32)


def correr(flujo: np.ndarray, rec, solo, umbral: float, cfg: dict, kw: dict | None = None):
    """-> (n_segmentos, palabras, rechazados, latencias_seg, latencias_infer)"""
    seg = segmentador.Segmentador(**(kw or {}))
    gestor = subtitulos.GestorSubtitulos(cfg, umbral=umbral)
    n, lat_seg, lat_inf = 0, [], []

    def atender(segs, t_ahora):
        nonlocal n
        for arr, t0, t1 in segs:
            n += 1
            lat_seg.append(t_ahora - t1)
            c = time.perf_counter()
            top = rec.predecir(arr, solo=solo)
            lat_inf.append(time.perf_counter() - c)
            if top:  # con la ampliación, «_nada» puede devolver lista vacía (sin palabra)
                gestor.agregar(top[0][0], top[0][1], t0, t1)

    for i, f in enumerate(flujo):
        t = i / FPS
        gestor.actualizar_manos(landmarks.hay_mano(f), t)
        atender(seg.empujar(f, t), t)
    atender(seg.terminar(), len(flujo) / FPS)
    return n, [e[2] for e in gestor.eventos()], gestor.rechazados, lat_seg, lat_inf


def lcs(a: list[str], b: list[str]) -> int:
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            d[i + 1][j + 1] = d[i][j] + 1 if a[i] == b[j] else max(d[i][j + 1], d[i + 1][j])
    return d[-1][-1]


def render_png(cfg: dict) -> None:
    img = np.full((480, 640, 3), (70, 90, 60), np.uint8)
    cv2.circle(img, (320, 200), 90, (150, 170, 190), -1)  # fondo con algo de contenido
    ges = subtitulos.GestorSubtitulos(cfg, umbral=0.5, idioma="es")
    for k, (s, t) in enumerate((("yes", 0), ("bye", 2), ("mom", 4))):
        ges.agregar(s, 0.9, t, t + 1)
    texto = ges.texto(5.0)
    assert texto == "Sí · Adiós · Mamá", texto
    subtitulos.dibujar_subtitulo(img, texto, candidato="Candidato: Mamá 41 %")
    SALIDA_PNG.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(SALIDA_PNG), img)
    print("Imagen de subtítulo guardada:", SALIDA_PNG)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--flujos", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=1)
    args = ap.parse_args()
    cfg = lengua.cargar_config()
    rec = reconocedor.Reconocedor(cfg)
    print("Ampliación PopSign:", "ACTIVA (" + str(len(rec.amp_clases) - 2) + " palabras nuevas)"
          if rec.ampliacion_activa else "no hay config/asl/ampliacion.onnx (solo el modelo de 250 señas)")
    rng = np.random.default_rng(args.semilla)
    df = pd.read_csv(RAIZ / "datos_kaggle" / "train.csv")
    demo = list(cfg["signs"])
    df = df[df.sign.isin(demo)]
    disponibles = {s: [RAIZ / "datos_kaggle" / p for p in g.path if (RAIZ / "datos_kaggle" / p).is_file()]
                   for s, g in df.groupby("sign")}
    cache: dict[Path, np.ndarray] = {}
    elegidas = [[(s, disponibles[s][int(rng.integers(len(disponibles[s])))])
                 for s in rng.choice(demo, 3)] for _ in range(args.flujos)]
    for fl in elegidas:
        for _, p in fl:
            if p not in cache:
                cache[p] = landmarks.parquet_a_array(p)

    def largo(p: Path) -> np.ndarray:
        if p not in cache:
            cache[p] = landmarks.parquet_a_array(p)
        return cache[p]

    def elegir_largas() -> list[list[tuple[str, Path]]]:
        """Mismos flujos pero solo con secuencias de 15+ cuadros (las muy cortas de Kaggle son raras)."""
        res = []
        for _ in range(args.flujos):
            fl = []
            for s in rng.choice(demo, 3):
                while True:
                    p = disponibles[s][int(rng.integers(len(disponibles[s])))]
                    if len(largo(p)) >= 15:
                        break
                fl.append((s, p))
            res.append(fl)
        return res

    ok_total = True
    for conjunto, flujos in (("secuencias al azar (incluye cortísimas)", elegidas),
                             ("solo secuencias de 15+ cuadros", elegir_largas())):
        for nombre, quieto in (("A: descanso sin manos", False), ("B: manos visibles y quietas", True)):
            modos = [("250 señas", None, True), ("solo las 10 de demo", set(demo), True)]
            if rec.ampliacion_activa:  # con ampliación presente: 250 señas comparadas con y sin ella
                modos = [("250 señas + ampliación (46 nuevas)", None, True), ("250 señas SIN ampliación", None, False),
                         ("solo las 10 de demo", set(demo), True)]
            for modo, solo, con_amp in modos:
                amp_guardada = rec._amp
                if not con_amp:
                    rec._amp = None
                n_seg = pal_ok = exactos = rech = 0
                lat_s, lat_i = [], []
                for fl in flujos:
                    esperado = [s for s, _ in fl]
                    flujo = construir([largo(p) for _, p in fl], quieto)
                    n, pal, r, ls, li = correr(flujo, rec, solo, cfg["umbral"], cfg)
                    n_seg += n
                    rech += r
                    pal_ok += lcs(esperado, pal)
                    exactos += pal == esperado
                    lat_s += ls
                    lat_i += li
                total = 3 * len(flujos)
                print(f"\n== {conjunto} | Variante {nombre} | {modo} | umbral {cfg['umbral']}")
                print(f"  Segmentos encontrados: {n_seg} (esperados {total})")
                print(f"  Palabras correctas y en orden: {pal_ok}/{total} = {100 * pal_ok / total:.1f} %"
                      f" | flujos exactos: {exactos}/{len(flujos)}")
                print(f"  Rechazados por umbral: {rech}")
                print(f"  Latencia tras fin de seña: corte {1000 * np.mean(lat_s):.0f} ms"
                      f" + modelo {1000 * np.mean(lat_i):.0f} ms")
                rec._amp = amp_guardada
                if nombre.startswith("A") and solo is None and con_amp:
                    ok_total &= n_seg > 0.8 * total
    render_png(cfg)
    print("\nPRUEBA FASE 4 OK" if ok_total else "\nPRUEBA FASE 4: REVISAR")
    return 0 if ok_total else 1


if __name__ == "__main__":
    sys.exit(main())
