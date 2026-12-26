"""Prueba SIN cámara del vocabulario personal «Mi frase» (train.py + onnx_propio + frases + donar).

1. Datos sintéticos en una carpeta TEMPORAL (no toca data_mi_frase/ ni config/asl_mi_frase/modelo.onnx):
   8 señas reales de Kaggle renombradas a las 8 clases + «_nada» (reposo).
2. train.py (subproceso) con --datos/--salida -> acierto de validación >= 0.8.
3. Flujo simulado de la frase de 5 señas (y la de 3) por Segmentador -> Reconocedor(onnx_propio)
   -> GestorSubtitulos + frases -> la frase debe aparecer.
4. Casos del comparador de frases, subtítulo pequeño, y el .zip de donación (sin video, cara recortada).
Uso:  .venv\\Scripts\\python.exe tools\\prueba_mi_frase.py [--epocas 150]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import reconocedor  # noqa: E402,F401  (ai_edge_litert ANTES que cualquier otra cosa)

import io  # noqa: E402

import numpy as np  # noqa: E402

import donar  # noqa: E402
import features  # noqa: E402
import frases  # noqa: E402
import landmarks  # noqa: E402
import lengua  # noqa: E402
import segmentador  # noqa: E402
import subtitulos  # noqa: E402

TMP = Path(tempfile.gettempdir()) / "seemywords_prueba" / "mi_frase_sint"
FPS = 30.0
# clase de «Mi frase» <- seña real de Kaggle (todas distintas)
ORIGEN = {"hello": "hello", "my": "thankyou", "project": "yes", "sign": "no", "caption": "please",
          "need": "bye", "help": "happy", "share": "water"}
RESERVA = 8          # clips por clase que NO se usan para entrenar (sirven para el flujo)
F1 = ["hello", "my", "project", "sign", "caption"]
F2 = ["need", "help", "share"]
S1 = "Hola, este es mi proyecto: subtítulos para la lengua de señas."
S2 = "Necesito ayuda, y lo compartiré libremente."


def ok(cond: bool, msg: str) -> None:
    print(("  OK   " if cond else "  FALLA ") + msg)
    if not cond:
        raise AssertionError(msg)


def con_manos(a: np.ndarray) -> float:
    return float(np.mean([landmarks.hay_mano(f) for f in a]))


# ---------- datos ----------
def preparar_datos(rng: np.random.Generator):
    if TMP.exists():
        shutil.rmtree(TMP)
    datos = TMP / "datos"
    reserva: dict[str, list[np.ndarray]] = {}
    for clase, origen in ORIGEN.items():
        fs = sorted((RAIZ / "data" / origen).glob("kaggle_*.npy"))
        fs = [f for f in fs if con_manos(np.load(f)) >= 0.4]
        fs = [fs[i] for i in rng.permutation(len(fs))][:60]
        (datos / clase).mkdir(parents=True)
        for f in fs[RESERVA:]:
            shutil.copy(f, datos / clase / f.name)
        reserva[clase] = [np.load(f) for f in fs[:RESERVA]]
    # «_nada»: reposo = manos fuera (NaN) o manos quietas, con la pose/cara de clips reales
    todos = sorted((RAIZ / "data" / "hello").glob("kaggle_*.npy")) + sorted((RAIZ / "data" / "water").glob("kaggle_*.npy"))
    (datos / "_nada").mkdir()
    nada_res = []
    for i in range(50 + RESERVA):
        base = np.load(todos[int(rng.integers(len(todos)))])
        k = int(rng.integers(len(base)))
        a = np.repeat(base[k][None], 30, axis=0).copy()
        a += rng.normal(0, 0.002, a.shape).astype(np.float32)
        if i % 2 == 0:
            a[:, landmarks.LHAND] = np.nan
            a[:, landmarks.RHAND] = np.nan
        if i < 50:
            np.save(datos / "_nada" / f"sint_{i:03d}.npy", a)
        else:
            nada_res.append(a)
    reserva["_nada"] = nada_res
    return datos, reserva


# ---------- flujo simulado ----------
def descanso(ref: np.ndarray, n: int) -> np.ndarray:
    f = np.repeat(ref[None], n, axis=0).copy()
    f[:, landmarks.LHAND] = np.nan
    f[:, landmarks.RHAND] = np.nan
    return f


def flujo(frases_clips: list[list[np.ndarray]], pausa_frase: int = 100, pausa_pal: int = 12) -> np.ndarray:
    """[[clips de la frase 1], [clips de la frase 2]] -> flujo continuo con descansos."""
    partes = [descanso(frases_clips[0][0][0], 15)]
    for fr in frases_clips:
        for clip in fr:
            partes += [clip, descanso(clip[-1], pausa_pal)]
        partes.append(descanso(fr[-1][-1], pausa_frase))
    return np.concatenate(partes).astype(np.float32)


def correr(fl: np.ndarray, rec, cfg: dict, formar: bool = True, umbral: float = 0.6):
    """-> (textos vistos en orden, texto pequeño visto, palabras aceptadas)"""
    seg = segmentador.Segmentador()
    ges = subtitulos.GestorSubtitulos(cfg, umbral=umbral, idioma="es")
    ges.formar = formar
    vistos, pequenos = [], []

    def atender(segs):
        for arr, t0, t1 in segs:
            top = rec.predecir(arr)
            if top:
                ges.agregar(top[0][0], top[0][1], t0, t1)

    for i, f in enumerate(fl):
        t = i / FPS
        ges.actualizar_manos(landmarks.hay_mano(f), t)
        atender(seg.empujar(f, t))
        tx = ges.texto(t)
        if tx and (not vistos or vistos[-1] != tx):
            vistos.append(tx)
        pq = ges.texto_pequeno(t)
        if pq and pq not in pequenos:
            pequenos.append(pq)
    atender(seg.terminar())
    return vistos, pequenos, [e[2] for e in ges.eventos()]


def lcs(a, b) -> int:
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            d[i + 1][j + 1] = d[i][j] + 1 if a[i] == b[j] else max(d[i][j + 1], d[i + 1][j])
    return d[-1][-1]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--flujos", type=int, default=12)
    args = ap.parse_args()
    rng = np.random.default_rng(3)
    cfg = lengua.cargar_config("asl_mi_frase")
    modelo_real = cfg["dir"] / "modelo.onnx"
    antes = modelo_real.stat().st_mtime if modelo_real.exists() else None

    print("== 1. Datos sintéticos (carpeta temporal)")
    datos, reserva = preparar_datos(rng)
    n = {c: len(list((datos / c).glob("*.npy"))) for c in cfg["clases"]}
    print("  muestras:", n)
    ok(all(v >= 25 for v in n.values()), "al menos 25 muestras por clase")

    print("== 2. Entrenamiento (subproceso: train.py)")
    salida = TMP / "modelo"
    r = subprocess.run([sys.executable, str(RAIZ / "train.py"), "--lengua", "asl_mi_frase",
                        "--datos", str(datos), "--salida", str(salida), "--epocas", str(args.epocas)]
                       + (["--cpu"] if os.environ.get("SENAS_CPU") else []),   # SENAS_CPU=1: comprobar la ruta CPU
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(RAIZ))
    print("\n".join("  | " + ln for ln in r.stdout.splitlines()[-32:]))
    ok(r.returncode == 0, f"train.py terminó bien (código {r.returncode}) {r.stderr[-300:]}")
    met = json.loads((salida / "metrics.json").read_text(encoding="utf-8"))
    ok(met["val_acc"] >= 0.8, f"acierto de validación {100 * met['val_acc']:.1f} % >= 80 %")
    ok((salida / "modelo.onnx").is_file(), "modelo.onnx creado en la carpeta temporal")
    ok((modelo_real.stat().st_mtime if modelo_real.exists() else None) == antes,
       "config/asl_mi_frase/modelo.onnx no se tocó")
    # poco material: debe negarse
    pobre = TMP / "pobre"
    for c in cfg["clases"]:
        (pobre / c).mkdir(parents=True, exist_ok=True)
        for f in list((datos / c).glob("*.npy"))[:5]:
            shutil.copy(f, pobre / c / f.name)
    r2 = subprocess.run([sys.executable, str(RAIZ / "train.py"), "--datos", str(pobre), "--salida", str(TMP / "x"),
                         "--lengua", "asl_mi_frase"], capture_output=True, text=True, encoding="utf-8",
                        errors="replace", cwd=str(RAIZ))
    ok(r2.returncode == 2 and "AVISO" in r2.stdout and not (TMP / "x").exists(), "con <10 muestras no entrena y avisa")

    print("== 3. Reconocedor onnx_propio sobre clips reservados")
    cfg["modelo"]["archivo"] = str(salida / "modelo.onnx")      # ruta absoluta: usa el modelo temporal
    rec = reconocedor.Reconocedor(cfg)
    bien = tot = 0
    buenos: dict[str, list[np.ndarray]] = {c: [] for c in cfg["signs"]}
    nada_ok = 0
    for c, clips in reserva.items():
        for a in clips:
            top = rec.predecir(a)
            if c == "_nada":
                nada_ok += (top == [])
                continue
            tot += 1
            if top and top[0][0] == c:
                bien += 1
                buenos[c].append(a)
    print(f"  señas reservadas: {bien}/{tot} = {100 * bien / tot:.1f} % | «nada» bien rechazadas: {nada_ok}/{len(reserva['_nada'])}")
    ok(bien / tot >= 0.7, "clips reservados >= 70 % (modelo no los vio)")
    ok(all(buenos[c] for c in cfg["signs"]), "hay al menos un clip bien reconocido por seña")

    print("== 4. Flujo simulado de la frase")
    # a) con clips que el modelo reconoce bien (prueba de la tubería)
    def pasa(clip: np.ndarray, c: str) -> bool:   # ¿también lo corta bien el Segmentador?
        return correr(flujo([[clip]]), rec, cfg, formar=False)[2] == [c]
    util = {}
    for g in F1 + F2:
        util[g] = next((a for a in buenos[g] if pasa(a, g)), None)
        ok(util[g] is not None, f"hay un clip de «{g}» que el Segmentador y el modelo aceptan")
    clips1 = [util[g] for g in F1]
    clips2 = [util[g] for g in F2]
    vistos, pequenos, pal = correr(flujo([clips1, clips2]), rec, cfg)
    print("  palabras aceptadas:", pal)
    print("  texto visto:", vistos)
    print("  texto pequeño:", pequenos)
    ok(pal == F1 + F2, "las 8 palabras salen en orden")
    ok(any(S1 in v for v in vistos), "aparece la frase 1")
    ok(any(S2 in v for v in vistos), "aparece la frase 2")
    ok(any(p.startswith("HOLA · MI · PROYECTO") for p in pequenos), "palabras originales en pequeño")
    vistos_off, _, _ = correr(flujo([clips1, clips2]), rec, cfg, formar=False)
    ok(not any(S1 in v for v in vistos_off), "con «Formar frases» apagado se quedan las palabras")
    # b) clips al azar de la reserva (cuenta honesta)
    f1_ok = f2_ok = pal_ok = pal_tot = 0
    for _ in range(args.flujos):
        cl1 = [reserva[g][int(rng.integers(RESERVA))] for g in F1]
        cl2 = [reserva[g][int(rng.integers(RESERVA))] for g in F2]
        v, _p, pal = correr(flujo([cl1, cl2]), rec, cfg)
        f1_ok += any(S1 in x for x in v)
        f2_ok += any(S2 in x for x in v)
        pal_ok += lcs(F1 + F2, pal)
        pal_tot += 8
    print(f"  al azar ({args.flujos} flujos): frase 1 formada {f1_ok}/{args.flujos}, frase 2 {f2_ok}/{args.flujos},"
          f" palabras correctas en orden {pal_ok}/{pal_tot} = {100 * pal_ok / pal_tot:.1f} %")
    # (los clips de Kaggle sin segmentar bien y el 83 % del modelo bajan esto: es una cuenta honesta, no un examen)
    ok(f1_ok + f2_ok >= max(2, args.flujos // 4), "con clips al azar (sin escoger) todavía se forman frases")

    print("== 5. Comparador de frases")
    fm = frases.FormadorPorGlosas(cfg["frases"])
    pruebas = [
        (F1, S1, "exacta de 5"),
        (["hello", "my", "project", "caption"], S1, "falta 1 palabra (sign)"),
        (["hello", "project", "sign", "caption"], S1, "falta 1 palabra (my)"),
        (["hello", "my", "project", "sign", "caption", "help"], S1, "sobra 1 palabra al final"),
        (["hello", "need", "my", "project", "sign", "caption"], S1, "sobra 1 palabra en medio"),
        (F2, S2, "exacta de 3"),
        (["need", "share"], S2, "falta 1 palabra (help)"),
        (["need", "help"], "Necesito ayuda.", "frase corta"),
        (["my", "project", "sign", "caption"], "Este es mi proyecto: subtítulos para la lengua de señas.", "prefiere la exacta corta"),
        (["hello", "my", "share", "need", "sign"], None, "sin parecido: no hay frase"),
        (["hello", "caption"], None, "dos palabras sueltas: no hay frase"),
        (["hello", "my", "caption", "sign", "project"], None, "orden equivocado"),
        (["hello", "my", "project", "share", "caption"], None, "una sustituida (falta+sobra) no se admite"),
        (["hello", "my", "project", "sign", "caption", "help", "need"], None, "sobran 2"),
    ]
    for pal, esperado, nombre in pruebas:
        got = fm.formar(pal, "es")
        ok(got == esperado, f"{nombre}: {pal} -> {got!r}")
    ok(fm.formar(F1, "en") == "Hi, this is my project: captions for sign language.", "versión en inglés")
    ok(" / " in fm.formar(F2, "ambos"), "ambos idiomas")

    print("== 6. Gestor: pausa, fallback y subtítulo pequeño")
    g = subtitulos.GestorSubtitulos(cfg, umbral=0.5, idioma="es")
    t = 0.0
    for w in ("hello", "my", "project"):
        g.agregar(w, 0.9, t, t + 0.5)
        t += 1.0
    g.actualizar_manos(False, t)
    g.actualizar_manos(False, t + 2.0)
    ok(g.texto(t + 2.0) == "Hola · Mi · Proyecto", "con pausa de 2 s todavía son palabras")
    g.actualizar_manos(False, t + 2.6)
    ok(g.texto(t + 2.6) == "Hola, este es mi proyecto." and g.texto_pequeno(t + 2.6) == "HOLA · MI · PROYECTO",
       "a los 2.5 s se forma la frase y quedan las palabras pequeñas")
    ok(g.texto(t + 2.6 + 8.5) == "", "la frase se borra sola")
    g2 = subtitulos.GestorSubtitulos(cfg, umbral=0.5)
    g2.agregar("sign", 0.9, 4, 5)
    g2.actualizar_manos(False, 5)
    g2.actualizar_manos(False, 8)
    ok(g2.texto(8.0) == "Lengua de señas", "una sola palabra no forma frase")
    g3 = subtitulos.GestorSubtitulos(cfg, umbral=0.5)   # manos visibles (apoyadas): sale por «sin palabras nuevas»
    g3.agregar("need", 0.9, 0, 1)
    g3.agregar("help", 0.9, 1, 2)
    for tt in np.arange(2, 7.0, 0.5):
        g3.actualizar_manos(True, float(tt))
    ok(g3.texto(6.5) == "Necesito ayuda.", "fallback sin manos fuera de la imagen")
    g4 = subtitulos.GestorSubtitulos(cfg, umbral=0.5)
    g4.agregar("hello", 0.9, 0, 1)
    g4.agregar("share", 0.9, 1, 2)
    g4.actualizar_manos(False, 2.0)
    g4.actualizar_manos(False, 5.0)
    ok(g4.texto(5.0) == "Hola · Compartir" and g4.texto_pequeno(5.0) == "", "sin coincidencia se dejan las palabras")
    img = np.zeros((480, 640, 3), np.uint8)
    subtitulos.dibujar_subtitulo(img, S1, pequeno="HOLA · MI · PROYECTO · LENGUA DE SEÑAS · SUBTÍTULOS")
    ok(img[-90:].any(), "el subtítulo con línea pequeña se dibuja")

    print("== 7. Donación (zip)")
    don = TMP / "donar"
    carp = don / "data_mi_frase"
    ejemplo = np.load(sorted((RAIZ / "data" / "hello").glob("kaggle_*.npy"))[0])
    ok(np.isfinite(ejemplo[:, landmarks.FACE, 0]).sum() > 0, "el clip de ejemplo trae cara")
    for c in ("hello", "_nada"):
        (carp / c).mkdir(parents=True)
        for i in range(3):
            np.save(carp / c / f"yo_2026_{i}.npy", ejemplo)
        np.save(carp / c / "kaggle_ajeno.npy", ejemplo)          # no es mío: no debe ir
        (carp / c / "video.mp4").write_bytes(b"x" * 10)           # nunca debe ir
    z1 = donar.exportar(cfg, carp, don / "salidas", "asl_mi_frase", sin_cara=True)
    with zipfile.ZipFile(z1) as z:
        nombres = z.namelist()
        meta = json.loads(z.read("metadata.json"))
        a = np.load(io.BytesIO(z.read("hello/yo_2026_0.npy")))
    print("  contenido:", nombres)
    ok(all(n.endswith(".npy") or n in ("metadata.json", "README_DONACION.txt") for n in nombres), "solo .npy + metadata + README")
    ok(not any(n.endswith((".mp4", ".avi", ".png", ".jpg")) or "kaggle" in n for n in nombres), "sin video ni imágenes ni archivos ajenos")
    ok(meta["total"] == 6 and meta["muestras_por_clase"]["hello"] == 3, "conteos en metadata.json")
    ok(meta["licencia"] == "CC BY 4.0" and meta["consentimiento"] is False and "nivel" in meta and "mano_dominante" in meta,
       "campos de la persona que dona")
    cara = a[:, landmarks.FACE, 0]
    conservados = np.isfinite(cara).any(axis=0)
    ok(set(np.where(conservados)[0]) <= set(features.CARA_ANCLAS) and conservados.sum() >= 6,
       f"de la cara solo quedan las referencias ({int(conservados.sum())} puntos)")
    ok(np.array_equal(a[:, landmarks.LHAND], ejemplo[:, landmarks.LHAND], equal_nan=True), "manos intactas")
    z2 = donar.exportar(cfg, carp, don / "salidas", "asl_mi_frase", sin_cara=False)
    with zipfile.ZipFile(z2) as z:
        b = np.load(io.BytesIO(z.read("hello/yo_2026_0.npy")))
    ok(np.isfinite(b[:, landmarks.FACE, 0]).sum() > np.isfinite(a[:, landmarks.FACE, 0]).sum(), "con la opción apagada la cara se conserva")
    try:
        donar.exportar(cfg, don / "vacio", don / "salidas", "x")
        ok(False, "sin grabaciones debe fallar")
    except ValueError:
        ok(True, "sin grabaciones propias no crea zip")

    print("\nPRUEBA MI FRASE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
