"""Entrena el modelo de AMPLIACIÓN: 46 palabras nuevas de PopSign + «_otra» + «_nada».

El modelo ganador de Kaggle (250 señas, tflite) no se toca. Este modelo pequeño (misma Red de train.py)
solo decide si el tramo es una de las palabras NUEVAS; el Reconocedor combina los dos (ver reconocedor.py).
Clases: <palabras nuevas> + «_otra» (las 250 conocidas: PopSign + data/*/kaggle_*.npy) + «_nada»
(reposo / manos quietas / segmentos fantasma, cortados de los mismos videos).

Uso:   .venv\\Scripts\\python.exe train_ampliacion.py            (reentrenar cuando haya más datos)
       opciones: --epocas, --paciencia, --semilla, --sin-cache, --salida <carpeta>,
                 --cpu (no usar la GPU), --grande (red más grande), --reservar-arbitro (aparta ~30 % de los train
                 de palabras nuevas y 1/4 de las conocidas para entrenar el árbitro: train_arbitro.py)
Lee (solo lectura):  datos_popsign/{train,test}/<seña>/*.npy  (T,543,3), data/<seña>/kaggle_*.npy
Escribe:  config/asl/ampliacion.onnx, config/asl/ampliacion_metrics.json, cache_ampliacion.pkl

Cada video de PopSign se recorta como lo hace la app en vivo: se pasa por el Segmentador real (con descanso
sin manos antes y después) y se toma el segmento principal (el más largo); si no sale ninguno, los
cuadros con manos ±4. Luego remuestrear a 30 cuadros y features.py.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import features
import landmarks as lm
import segmentador
import train

RAIZ = Path(__file__).resolve().parent
POPSIGN = RAIZ / "datos_popsign"
CACHE = RAIZ / "cache_ampliacion.pkl"
SALIDA_DEF = RAIZ / "config" / "asl"
MAPA_KAGGLE = RAIZ / "modelos_externos" / "kaggle_1er_lugar" / "sign_to_prediction_index_map.json"
OTRA, NADA = "_otra", "_nada"
FPS = 30.0
PAD = 14            # cuadros de descanso (sin manos) antes y después del video
MARGEN_MANOS = 4    # respaldo: cuadros con manos ± este margen
MIN_TRAIN_CLASE = 10
AVISO_OTRA = 500    # menos muestras «_otra» que esto -> aviso
VERSION_CACHE = 2
GUARDAR_CADA = 600  # videos nuevos recortados entre guardados parciales de la caché


def conocidas() -> set[str]:
    return set(json.loads(MAPA_KAGGLE.read_text(encoding="utf-8")))


def _h(texto: str, mod: int) -> int:
    return int(hashlib.md5(texto.encode()).hexdigest(), 16) % mod


def _sin_manos(f: np.ndarray) -> np.ndarray:
    g = f.copy()
    g[lm.LHAND] = np.nan
    g[lm.RHAND] = np.nan
    return g


# ---------- recorte como en vivo ----------
def segmentar(seq: np.ndarray, **kw) -> list[tuple[np.ndarray, int, int]]:
    """Pasa el video por el Segmentador real (con descanso sin manos antes y después).
    -> [(frames (T,543,3), ini, fin)] con índices del video original (fin inclusive)."""
    flujo = np.concatenate([np.repeat(_sin_manos(seq[0])[None], PAD, 0), seq,
                            np.repeat(_sin_manos(seq[-1])[None], PAD, 0)]).astype(np.float32)
    seg = segmentador.Segmentador(**kw)
    res = []
    for i, f in enumerate(flujo):
        res += seg.empujar(f, i / FPS)
    res += seg.terminar()
    return [(a, int(round(t0 * FPS)) - PAD, int(round(t1 * FPS)) - PAD) for a, t0, t1 in res]


def procesar_video(seq: np.ndarray, rng: np.random.Generator) -> dict:
    """-> {"main": (T,543,3)|None, "nada": [(L,543,3)...], "tipo_main": "seg"|"manos"|None}
    main = tramo activo como lo vería la app; nada = ventanas de reposo, manos quietas y segmentos fantasma."""
    seq = np.asarray(seq, np.float32)
    n = len(seq)
    con_mano = np.array([lm.hay_mano(f) for f in seq])
    out = {"main": None, "nada": [], "tipo_main": None}
    if n < 5 or con_mano.sum() < 3:
        return out
    segs = segmentar(seq)
    if segs:
        main = max(segs, key=lambda s: len(s[0]))
        out["main"], out["tipo_main"] = main[0], "seg"
        otros = [s for s in segs if s is not main]
        activo = np.zeros(n, bool)
        for _, a, b in segs:
            activo[max(0, a - 3):min(n, b + 4)] = True
        # segmentos fantasma (cortos frente al principal): la app los vería igual
        for a, _, _ in otros:
            if len(a) < 0.5 * len(main[0]):
                out["nada"].append(a)
    else:
        idx = np.where(con_mano)[0]
        a, b = max(0, idx[0] - MARGEN_MANOS), min(n, idx[-1] + MARGEN_MANOS + 1)
        out["main"], out["tipo_main"] = seq[a:b], "manos"
        activo = np.zeros(n, bool)
        activo[a:b] = True
    # reposo: tramos largos fuera de lo activo
    libre = ~activo
    tramos, i = [], 0
    while i < n:
        if libre[i]:
            j = i
            while j < n and libre[j]:
                j += 1
            if j - i >= segmentador.MIN_FRAMES:
                tramos.append((i, j))
            i = j
        else:
            i += 1
    rng.shuffle(tramos)
    for a, b in tramos[:1]:
        largo = int(rng.integers(segmentador.MIN_FRAMES, min(b - a, 45) + 1))
        ini = int(rng.integers(a, b - largo + 1))
        out["nada"].append(seq[ini:ini + largo])
    # manos quietas visibles (descansando sobre la mesa / al terminar): cuadro del principal repetido
    if rng.random() < 0.35:
        m = out["main"]
        f = m[int(rng.integers(0, 5))] if rng.random() < 0.5 else m[-1 - int(rng.integers(0, 5))]
        largo = int(rng.integers(segmentador.MIN_FRAMES, 41))
        quieto = np.repeat(f[None], largo, 0) + rng.normal(0, 0.002, (largo, 543, 3)).astype(np.float32)
        out["nada"].append(quieto.astype(np.float32))
    return out


def _norm30(seq: np.ndarray) -> np.ndarray:
    return features.normalizar(lm.remuestrear(seq, features.LARGO))


# ---------- carga (con caché de lo ya recortado: solo (30,61,2)) ----------
def firma_recorte() -> str:
    """Huella del código que decide el recorte (segmentador, normalización, parámetros): si cambia, la caché no sirve."""
    partes = [inspect.getsource(segmentar), inspect.getsource(procesar_video), inspect.getsource(_norm30),
              inspect.getsource(segmentador), inspect.getsource(features), str(PAD), str(MARGEN_MANOS)]
    return hashlib.md5("\n".join(partes).encode()).hexdigest()


class Cache:
    """Caché por archivo: clave (ruta relativa, tamaño, mtime) -> recorte. Incremental: solo se recortan los videos
    nuevos o cambiados; las entradas de archivos que ya no existen o cambiaron se podan al guardar; se guarda cada
    GUARDAR_CADA videos nuevos (de forma atómica) y se invalida entera si cambia el código del recorte (`firma_recorte`)."""

    def __init__(self, usar: bool = True) -> None:
        self.d: dict = {}
        self.usar = usar
        self.sucio = False
        self.nuevos = 0
        self.vistas: set = set()
        self.firma = firma_recorte()
        if usar and CACHE.is_file():
            try:
                c = pickle.loads(CACHE.read_bytes())
                # una caché vieja sin firma se acepta (se creó con este mismo código) y se marca desde ahora
                if c.get("v") == VERSION_CACHE and c.get("firma", self.firma) == self.firma:
                    self.d = c["d"]
                    self.sucio = "firma" not in c
                else:
                    print("  (caché de recortes antigua o de otro código: se recorta todo de nuevo)")
            except Exception:
                self.d = {}

    def guardar(self, podar: bool = False) -> None:
        if not self.usar:
            return
        if podar:
            viejas = [k for k in self.d if k not in self.vistas]
            for k in viejas:
                del self.d[k]
            self.sucio = self.sucio or bool(viejas)
        if self.sucio:
            tmp = CACHE.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps({"v": VERSION_CACHE, "firma": self.firma, "d": self.d}))
            os.replace(tmp, CACHE)
            self.sucio = False

    def video(self, ruta: Path) -> dict | None:
        """-> {"main": (30,61,2), "largo": T, "tipo": str, "nada": [(30,61,2)...]} o None si no sirve."""
        st = ruta.stat()
        clave = (str(ruta.relative_to(RAIZ)), st.st_size, int(st.st_mtime))
        self.vistas.add(clave)
        if clave in self.d:
            return self.d[clave]
        try:
            a = np.load(ruta)
            if a.ndim != 3 or a.shape[1:] != (lm.N_PUNTOS, 3):
                raise ValueError(f"forma {a.shape}")
        except Exception as exc:  # incompleto o raro (puede estar escribiéndose ahora): se salta sin guardar
            print(f"  aviso: se omite {ruta.name}: {exc}")
            return None
        rng = np.random.default_rng(_h(ruta.name, 2**31))
        p = procesar_video(a, rng)
        r = None
        if p["main"] is not None:
            r = {"main": _norm30(p["main"]), "largo": len(p["main"]), "tipo": p["tipo_main"],
                 "nada": [_norm30(x) for x in p["nada"]]}
        self.d[clave] = r
        self.sucio = True
        self.nuevos += 1
        if self.nuevos % GUARDAR_CADA == 0:
            self.guardar()
        return r


def listar(split: str) -> dict[str, list[Path]]:
    base = POPSIGN / split
    # (el descargador escribe «x.tmp.npy» y luego renombra: los temporales no cuentan)
    return {d.name: sorted(f for f in d.glob("*.npy") if ".tmp" not in f.name)
            for d in sorted(base.iterdir()) if d.is_dir()} if base.is_dir() else {}


def kaggle_npy() -> list[tuple[str, Path]]:
    """Muestras (30,543,3) de las 10 señas de demo: [(seña, ruta)]."""
    res = []
    for d in sorted((RAIZ / "data").iterdir()):
        if d.is_dir():
            res += [(d.name, f) for f in sorted(d.glob("kaggle_*.npy"))]
    return res


def reservada_kaggle(ruta: Path) -> bool:
    """Una de cada 5 muestras de Kaggle (por hash del nombre) se reserva para evaluar; no se entrena con ella."""
    return _h(ruta.name, 5) == 0


def reservada_popsign_conocida(ruta: Path) -> bool:
    return _h(ruta.name, 4) == 0


def rol_nueva(ruta: Path, reservar_arbitro: bool) -> str:
    """Video de train de una palabra NUEVA: «ext» (entrena la ampliación) o «arb» (≈30 %, para el árbitro)."""
    return "arb" if reservar_arbitro and _h(ruta.name + "#arb", 10) < 3 else "ext"


def rol_conocida(ruta: Path, es_test: bool, reservar_arbitro: bool) -> str:
    """Video PopSign de una seña conocida: «eval» (test, o 1/4 de train, solo para evaluar), «arb» (otro 1/4, árbitro) o «ext»."""
    if es_test or _h(ruta.name, 4) == 0:
        return "eval"
    return "arb" if reservar_arbitro and _h(ruta.name, 4) == 1 else "ext"


def rol_kaggle(ruta: Path, reservar_arbitro: bool) -> str:
    if reservada_kaggle(ruta):
        return "eval"
    return "arb" if reservar_arbitro and _h(ruta.name, 5) == 1 else "ext"


def cargar_todo(cache: Cache, reservar_arbitro: bool = False) -> dict:
    """Reúne todo lo necesario. Claves: nuevas, X_tr/y_tr (entrenamiento, con `clases`), test_*, otra_reservada..."""
    known = conocidas()
    tr, te = listar("train"), listar("test")
    nuevas = sorted(w for w, f in tr.items() if w not in known and len(f) >= MIN_TRAIN_CLASE)
    clases = nuevas + [OTRA, NADA]
    ci = {c: i for i, c in enumerate(clases)}
    D = {"clases": clases, "nuevas": nuevas, "tr": {"X": [], "y": [], "src": []},
         "te": {"X": [], "y": [], "src": []},
         "nada_te": [], "otra_res": []}   # otra_res: muestras conocidas reservadas -> (X, etiqueta conocida, origen)
    cont_tipo = {"seg": 0, "manos": 0, "sin_datos": 0}
    t0 = time.time()
    for w in nuevas:
        for f in tr[w]:
            if rol_nueva(f, reservar_arbitro) == "arb":
                continue  # reservado para el árbitro: la ampliación no lo ve
            r = cache.video(f)
            if r is None:
                cont_tipo["sin_datos"] += 1
                continue
            cont_tipo[r["tipo"]] += 1
            D["tr"]["X"].append(r["main"]); D["tr"]["y"].append(ci[w]); D["tr"]["src"].append(f"popsign/{w}")
            for x in r["nada"]:
                D["tr"]["X"].append(x); D["tr"]["y"].append(ci[NADA]); D["tr"]["src"].append("nada")
        for f in te.get(w, []):
            r = cache.video(f)
            if r is None:
                continue
            D["te"]["X"].append(r["main"]); D["te"]["y"].append(ci[w]); D["te"]["src"].append(str(f))
            for x in r["nada"]:
                D["nada_te"].append(x)
    # _otra: PopSign de las 250 conocidas (si ya se extrajeron) y Kaggle de las 10 de demo
    n_otra_pop = 0
    for w, fs in list(tr.items()) + list(te.items()):
        if w in known:
            for f in fs:
                es_test = f.parent.parent.name == "test"
                rol = rol_conocida(f, es_test, reservar_arbitro)
                if rol == "arb":
                    continue
                res = rol == "eval"
                r = cache.video(f)
                if r is None:
                    continue
                if res:
                    D["otra_res"].append((r["main"], w, "popsign", f))
                else:
                    D["tr"]["X"].append(r["main"]); D["tr"]["y"].append(ci[OTRA]); D["tr"]["src"].append("popsign_conocida")
                    n_otra_pop += 1
    n_otra_kag = 0
    for w, f in kaggle_npy():
        a = np.load(f)
        if a.ndim != 3 or a.shape[1:] != (lm.N_PUNTOS, 3):
            continue
        rol = rol_kaggle(f, reservar_arbitro)
        if rol == "arb":
            continue
        x = _norm30(a)
        if rol == "eval":
            D["otra_res"].append((x, w, "kaggle", f))
        else:
            D["tr"]["X"].append(x); D["tr"]["y"].append(ci[OTRA]); D["tr"]["src"].append("kaggle")
            n_otra_kag += 1
    cache.guardar(podar=True)
    D["info"] = {"recortes": cont_tipo, "otra_popsign": n_otra_pop, "otra_kaggle": n_otra_kag,
                 "conocidas_distintas": len({s for s in [w for w, fs in list(tr.items()) + list(te.items())
                                                         if w in known and fs]} | {w for w, _ in kaggle_npy()}),
                 "segundos_carga": round(time.time() - t0, 1)}
    return D


# ---------- pesos de muestreo ----------
def pesos_muestreo(y: np.ndarray, clases: list[str], masa_otra: float = 3.0, masa_nada: float = 2.0) -> np.ndarray:
    """Cada palabra nueva pesa 1 en total; «_otra» pesa `masa_otra` y «_nada» `masa_nada` (pueden ser mayores)."""
    masa = {c: 1.0 for c in clases}
    masa[OTRA], masa[NADA] = masa_otra, masa_nada
    cuenta = np.bincount(y, minlength=len(clases)).astype(np.float64)
    w = np.array([masa[clases[c]] / max(cuenta[c], 1) for c in y])
    return w


def reparto_validacion(y: np.ndarray, frac: float, semilla: int):
    rng = np.random.default_rng(semilla)
    return train.dividir(y, frac, rng)


# ---------- evaluación simple (el combinado con el ganador está en tools/evaluar_ampliacion.py) ----------
def softmax(l: np.ndarray) -> np.ndarray:
    e = np.exp(l - l.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def informe(red, D: dict) -> dict:
    clases, nuevas = D["clases"], D["nuevas"]
    ci = {c: i for i, c in enumerate(clases)}
    xt = train.construir_x(D["te"]["X"], range(len(D["te"]["X"])))
    yt = np.array(D["te"]["y"])
    p = softmax(train.predecir(red, xt))
    pred = p.argmax(1)
    res: dict = {"test_nuevas": len(yt)}
    por_clase, conf = {}, {}
    for c in nuevas:
        m = yt == ci[c]
        if m.any():
            por_clase[c] = float((pred[m] == ci[c]).mean())
            for q in pred[m]:
                if q != ci[c]:
                    conf[(c, clases[q])] = conf.get((c, clases[q]), 0) + 1
    res["test_acc_nuevas_top1"] = float((pred == yt).mean())
    res["test_acc_nuevas_media_por_clase"] = float(np.mean(list(por_clase.values())))
    res["test_acc_por_clase"] = {c: round(v, 4) for c, v in por_clase.items()}
    res["test_a_otra"] = int((pred == ci[OTRA]).sum())
    res["test_a_nada"] = int((pred == ci[NADA]).sum())
    res["confusiones_top"] = [[a, b, n] for (a, b), n in sorted(conf.items(), key=lambda kv: -kv[1])[:12]]
    pn = po = None
    # «_nada» de test (ventanas cortadas de los videos de test)
    if D["nada_te"]:
        xn = train.construir_x(D["nada_te"], range(len(D["nada_te"])))
        pn = softmax(train.predecir(red, xn))
        res["test_nada_n"] = len(xn)
        res["test_nada_recall"] = float((pn.argmax(1) == ci[NADA]).mean())
        res["test_nada_como_palabra_nueva"] = float(np.isin(pn.argmax(1), [ci[c] for c in nuevas]).mean())
    # «_otra» reservada (Kaggle y PopSign conocidas no usadas para entrenar)
    if D["otra_res"]:
        xo = train.construir_x([r[0] for r in D["otra_res"]], range(len(D["otra_res"])))
        po = softmax(train.predecir(red, xo))
        res["otra_reservada_n"] = len(xo)
        res["otra_recall"] = float((po.argmax(1) == ci[OTRA]).mean())
        res["otra_como_palabra_nueva"] = float(np.isin(po.argmax(1), [ci[c] for c in nuevas]).mean())
    # precisión de «_otra»: de lo que el modelo llama «_otra» en (test nuevas + test nada + otra reservada), cuánto lo es
    pred_otra = int((pred == ci[OTRA]).sum()) + (int((pn.argmax(1) == ci[OTRA]).sum()) if pn is not None else 0)
    ver_otra = int((po.argmax(1) == ci[OTRA]).sum()) if po is not None else 0
    res["otra_precision"] = (ver_otra / (ver_otra + pred_otra)) if (ver_otra + pred_otra) else None
    return res


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Entrenar el modelo de ampliación (46 palabras PopSign)")
    ap.add_argument("--epocas", type=int, default=120)
    ap.add_argument("--paciencia", type=int, default=25)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--por-epoca", type=int, default=2400)
    ap.add_argument("--cpu", action="store_true", help="no usar la GPU aunque haya")
    ap.add_argument("--grande", action="store_true", help="red más grande (GRU 192 de 2 capas)")
    ap.add_argument("--reservar-arbitro", action="store_true",
                    help="aparta videos que la ampliación no verá, para entrenar el árbitro (train_arbitro.py)")
    ap.add_argument("--sin-cache", action="store_true", help="recortar de nuevo todos los videos")
    ap.add_argument("--salida", help="carpeta de salida (por defecto config/asl/)")
    args = ap.parse_args(argv)
    salida = Path(args.salida) if args.salida else SALIDA_DEF

    cache = Cache(not args.sin_cache)
    D = cargar_todo(cache, args.reservar_arbitro)
    clases = D["clases"]
    y = np.array(D["tr"]["y"], np.int64)
    cuenta = {c: int((y == i).sum()) for i, c in enumerate(clases)}
    print(f"Clases: {len(clases)} ({len(D['nuevas'])} palabras nuevas + {OTRA} + {NADA})")
    print("Muestras de entrenamiento:", ", ".join(f"{c}={n}" for c, n in cuenta.items()))
    print(f"Recortes: {D['info']['recortes']} | _otra: PopSign conocidas={D['info']['otra_popsign']}, "
          f"Kaggle demo={D['info']['otra_kaggle']} | señas conocidas distintas en _otra: {D['info']['conocidas_distintas']}"
          f" | reservadas para evaluar: {len(D['otra_res'])} | test nuevas: {len(D['te']['X'])},"
          f" test nada: {len(D['nada_te'])}")
    if cuenta[OTRA] < AVISO_OTRA or D["info"]["conocidas_distintas"] < 100:
        print(f"AVISO: solo {cuenta[OTRA]} muestras «{OTRA}» de {D['info']['conocidas_distintas']} señas conocidas distintas "
              f"(conviene >={AVISO_OTRA} y muchas señas). La extracción de las 250 conocidas de PopSign sigue; cuando termine, "
              "vuelve a ejecutar:  .venv\\Scripts\\python.exe train_ampliacion.py")
    pocas = [c for c in D["nuevas"] if cuenta[c] < MIN_TRAIN_CLASE]
    if pocas:
        print("AVISO: pocas muestras en", pocas)

    i_tr, i_va = reparto_validacion(y, 0.12, args.semilla)
    pesos = pesos_muestreo(y[i_tr], clases)
    # el reparto de validación también reparte «_otra»/«_nada» (selección de época por acierto medio por clase)
    X = D["tr"]["X"]
    dev = train.elegir_dispositivo(args.cpu)
    print(f"Dispositivo: {dev.type}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
          + (" | red grande" if args.grande else "") + (" | reservando videos para el árbitro" if args.reservar_arbitro else ""))
    t_ent = time.time()
    red, xv, yv, _, _, mejor_ep = train.entrenar(X, y, clases, args.epocas, args.paciencia, args.semilla,
                                                 indices=(i_tr, i_va), pesos=pesos, por_epoca=args.por_epoca,
                                                 macro=True, log=5, dispositivo=dev, grande=args.grande)
    t_ent = time.time() - t_ent
    res = informe(red, D)
    ci = {c: i for i, c in enumerate(clases)}
    pv = train.predecir(red, xv).argmax(1)
    res["val_interna_acc"] = float((pv == yv).mean())
    print(f"\nValidación interna (train): {100 * res['val_interna_acc']:.1f} %")
    print(f"TEST PopSign (nuevas, {res['test_nuevas']} videos): top-1 {100 * res['test_acc_nuevas_top1']:.1f} %"
          f" | media por clase {100 * res['test_acc_nuevas_media_por_clase']:.1f} %")
    print("Acierto por clase en test:")
    for c, v in sorted(res["test_acc_por_clase"].items(), key=lambda kv: kv[1]):
        print(f"  {c:<9} {100 * v:5.1f} %")
    print("Confusiones principales (real -> predicho, veces):",
          "; ".join(f"{a}->{b} x{n}" for a, b, n in res["confusiones_top"][:10]))
    print(f"Palabras nuevas de test mandadas a _otra: {res['test_a_otra']}, a _nada: {res['test_a_nada']}")
    if "test_nada_recall" in res:
        print(f"_nada (test, {res['test_nada_n']} ventanas): reconocida {100 * res['test_nada_recall']:.1f} %,"
              f" confundida con palabra nueva {100 * res['test_nada_como_palabra_nueva']:.1f} %")
    if "otra_recall" in res:
        print(f"_otra reservada ({res['otra_reservada_n']} muestras): recall {100 * res['otra_recall']:.1f} %,"
              f" como palabra nueva {100 * res['otra_como_palabra_nueva']:.1f} %, precisión _otra"
              f" {100 * (res['otra_precision'] or 0):.1f} %")

    dif = train.exportar_onnx(red, salida / "ampliacion.onnx", clases, xv)
    print(f"ONNX guardado: {salida / 'ampliacion.onnx'} (diferencia máx. con PyTorch: {dif:.2e})")
    metr = {"fecha": datetime.now().isoformat(timespec="seconds"), "clases": clases, "nuevas": D["nuevas"],
            "muestras_entrenamiento": cuenta, "otra_info": D["info"], "mejor_epoca": mejor_ep, "semilla": args.semilla,
            "pesos": {"masa_otra": 3.0, "masa_nada": 2.0, "por_epoca": args.por_epoca},
            "dif_onnx_torch": dif, "resultados": res,
            "entrenamiento": {"dispositivo": dev.type, "grande": bool(args.grande), "reservar_arbitro": bool(args.reservar_arbitro),
                              "segundos": round(t_ent, 1), "segundos_por_epoca": round(train.entrenar.ultimo_tiempo_epoca, 3),
                              },
            "features": {"n": features.N_FEATURES, "puntos": features.N_PUNTOS, "largo": features.LARGO},
            "nota": "Complemento del modelo de Kaggle; solo decide palabras NUEVAS. Datos: PopSign 2.1 (CC BY 4.0)."}
    (salida / "ampliacion_metrics.json").write_text(json.dumps(metr, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Métricas: {salida / 'ampliacion_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
