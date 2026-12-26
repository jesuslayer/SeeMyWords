"""Simulated use of the personal layer on real clips (lab data, read only), and its calibration.

Steps: 1) crop each clip like the live app and cache one vector per clip and model in salidas/ (the first
run of a model takes several minutes); 2) enrol K clips of a few words of one signer and test the others.

  python tools/evaluar_personal.py              report: current model and (if its files exist) the previous one
  python tools/evaluar_personal.py --calibrar   after shipping a new model: write its thresholds to
                                                config/asl/personal.json (one command, then commit the file)
  python tools/evaluar_personal.py --actualizar also extract clips downloaded since the cache was made

Thresholds are chosen on the AJUSTE signers only. The report uses other signers.
Note: a model that was trained on these words and signers scores them better than signs it never saw, so
the numbers for words the model knows are optimistic.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import personal  # noqa: E402  (imports ai_edge_litert before anything else)

import numpy as np  # noqa: E402

import landmarks as lm  # noqa: E402
import rendimiento  # noqa: E402
import segmentador  # noqa: E402

LAB = RAIZ.parent / "senas-subtitulos" / "datos_popsign"
SALIDAS = RAIZ / "salidas"
ASL = RAIZ / "config" / "asl"
AJUSTE = ["63a1", "675f", "1f91", "2f35"]     # train signers used to choose the method and the thresholds
APARTE = ["3a6e", "51f5", "163a", "fc15"]     # train signers never used for choosing
POR_FIRMANTE = 420
# how the vector of the unified model is built (chosen on AJUSTE signers, words the model never saw)
PARTES = [["/blocks.1/Mul_4_output_0", "media"], ["/blocks.3/Mul_1_output_0", "media"]]
# targets of --calibrar: share of signs that are NOT enrolled but get taken by an enrolled word
# (what the previous layer did with its thresholds, measured on the same signers)
DANO_5, DANO_20 = 0.015, 0.025
# Added to the calibrated thresholds: a model scores words it was trained on differently from the words
# a user invents. Measured with a model trained without 45 words: those needed this much more.
MARGEN_NUNCA_VISTAS_5, MARGEN_NUNCA_VISTAS_20 = 0.025, 0.030
TOMA_FALSA = 0.01     # good takes flagged as odd
DUDOSA_FALSA = 0.005  # good words marked «dudosa»


def config(nombre: str = "config") -> dict:
    """A config of the ASL folder by file name («config» = current, «config_anterior» = previous)."""
    cfg = json.loads((ASL / f"{nombre}.json").read_text(encoding="utf-8"))
    cfg["dir"] = ASL
    cfg["clases"] = list(cfg["signs"]) + [cfg["idle_class"]]
    return cfg


def conocidas() -> set[str]:
    """The 250 words of the Kaggle model (to report them apart from the words added later)."""
    f = RAIZ / "modelos_externos" / "kaggle_1er_lugar" / "sign_to_prediction_index_map.json"
    return {w.lower() for w in json.loads(f.read_text(encoding="utf-8"))} if f.is_file() else set()


# ---------- clip list ----------
def listar() -> list[tuple[str, str, str, Path]]:
    """-> [(split, signer, word, path)]. All test clips; a sample of clips per train signer."""
    out = []
    for d in sorted((LAB / "test").iterdir()):
        out += [("test", f.name.split("-")[0], d.name, f) for f in sorted(d.glob("*.npy")) if ".tmp" not in f.name]
    kn = conocidas()
    por = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in sorted((LAB / "train").iterdir()):
        for f in sorted(d.glob("*.npy")):
            s = f.name.split("-")[0]
            if ".tmp" not in f.name and s in AJUSTE + APARTE:
                por[s][d.name].append(f)
    for s, palabras in sorted(por.items()):
        for conocida in (False, True):  # half words added later, half words of the first list
            grupo = sorted((w for w in palabras if (w in kn) == conocida),
                           key=lambda w: (-min(len(palabras[w]), 8), w))
            n = 0
            for w in grupo:
                if n >= POR_FIRMANTE // 2:
                    break
                for f in palabras[w][:8]:
                    out.append(("train", s, w, f))
                    n += 1
    return out


# ---------- extraction ----------
_W: dict = {}


def _iniciar(nombre: str) -> None:
    import reconocedor
    cfg = config(nombre)
    rendimiento.velocidad_completa()
    _W.update(ex=personal.Perfil(cfg).extractor(), rec=reconocedor.Reconocedor(cfg))


def recortar(a: np.ndarray) -> np.ndarray | None:
    """Longest segment the live Segmentador would cut (hands-free rest added before and after)."""
    quieto = [a[0].copy(), a[-1].copy()]
    for q in quieto:
        q[lm.LHAND] = np.nan
        q[lm.RHAND] = np.nan
    seg = segmentador.Segmentador()
    res = []
    for i, f in enumerate([quieto[0]] * 14 + list(a) + [quieto[1]] * 14):
        res += seg.empujar(f, i / 30)
    res += seg.terminar()
    if res:
        return max(res, key=lambda s: len(s[0]))[0]
    idx = np.where([lm.hay_mano(f) for f in a])[0]
    return a[max(0, idx[0] - 4): idx[-1] + 5] if len(idx) >= 3 else None


def _uno(tarea: tuple[str, bool]):
    """-> (path, (vector, top word, no-sign vector or None)) or (path, None)."""
    ruta, con_nada = tarea
    try:
        a = np.load(ruta, allow_pickle=False).astype(np.float32)
        seq = recortar(a)
        if seq is None:
            return ruta, None
        ex = _W["ex"]
        top = _W["rec"].predecir(seq)
        nada = None
        if con_nada:
            import train_ampliacion as ta
            ventanas = ta.procesar_video(a, np.random.default_rng(ta._h(Path(ruta).name, 2**31)))["nada"]
            if ventanas:
                nada = ex.vector(ventanas[0]).astype(np.float16)
        return ruta, (ex.vector(seq).astype(np.float16), top[0][0].lower() if top else "", nada)
    except Exception as exc:  # incomplete or odd file: skip it
        print(f"  skipped {Path(ruta).name}: {exc}")
        return ruta, None


def vectores(nombre: str = "config", procesos: int = 2, actualizar: bool = False):
    """-> (meta [(split, signer, word)], dict of arrays). Cached on disk, one file per model.
    Once a cache exists, clips that appeared later are ignored unless actualizar=True."""
    mid = personal.Perfil(config(nombre)).id()
    if mid is None:
        raise FileNotFoundError(f"model of «{nombre}.json» is missing or does not match its sha256")
    cache_f = SALIDAS / f"personal_{hashlib.sha1(mid.encode()).hexdigest()[:12]}.npz"
    lista = listar()
    clave = {str(f): f"{sp}/{w}/{f.name}" for sp, _, w, f in lista}
    cache: dict = {}
    sin: set = set()   # clips with no usable segment (not retried)
    if cache_f.is_file():
        with np.load(cache_f, allow_pickle=False) as z:
            emb, top, sin = z["emb"], z["top"], set(z["sin"].tolist())
            nada = dict(zip(z["clave_nada"].tolist(), z["nada"]))
            cache = {k: (emb[i], str(top[i]), nada.get(k)) for i, k in enumerate(z["clave"].tolist())}
    faltan = [(r, i % 6 == 0) for i, (r, k) in enumerate(clave.items()) if k not in cache and k not in sin]
    if faltan and (actualizar or not cache):
        print(f"extracting {len(faltan)} clips for «{nombre}» with {procesos} processes...", flush=True)
        with mp.Pool(procesos, initializer=_iniciar, initargs=(nombre,)) as pool:
            for n, (ruta, v) in enumerate(pool.imap_unordered(_uno, faltan, chunksize=4), 1):
                if v is None:
                    sin.add(clave[ruta])
                else:
                    cache[clave[ruta]] = v
                if n % 1000 == 0:
                    print(f"  {n}/{len(faltan)}", flush=True)
        ks = sorted(cache)
        kn = [k for k in ks if cache[k][2] is not None]
        SALIDAS.mkdir(exist_ok=True)
        tmp = cache_f.with_name("tmp_" + cache_f.name)
        np.savez(tmp, clave=np.array(ks), sin=np.array(sorted(sin), dtype=str),
                 emb=np.stack([cache[k][0] for k in ks]), top=np.array([cache[k][1] for k in ks]),
                 clave_nada=np.array(kn, dtype=str),
                 nada=np.stack([cache[k][2] for k in kn]) if kn else np.zeros(0))
        tmp.replace(cache_f)
    meta, ks = [], []
    for sp, s, w, f in lista:
        if clave[str(f)] in cache:
            meta.append((sp, s, w))
            ks.append(clave[str(f)])
    D = {"clave": np.array(ks), "emb": np.stack([cache[k][0] for k in ks]).astype(np.float32),
         "top": np.array([cache[k][1] for k in ks])}
    D["nada"] = [(m[0], m[1], cache[k][2].astype(np.float32)) for m, k in zip(meta, ks) if cache[k][2] is not None]
    return meta, D


# ---------- simulated use ----------
def simular(meta, D, firmantes, split, K: int, M: int, ajustes: dict, rondas: int = 12,
            semilla: int = 1) -> collections.Counter:
    """Enrol K clips of M words of one signer; test that signer's other clips with personal.elegir."""
    rng = np.random.default_rng(semilla)
    kn = conocidas()
    c = collections.Counter()
    for s in firmantes:
        idx = [i for i, m in enumerate(meta) if m[0] == split and m[1] == s]
        por = collections.defaultdict(list)
        for i in idx:
            por[meta[i][2]].append(i)
        elegibles = sorted(w for w, v in por.items() if len(v) >= K + 1)
        if not elegibles:
            continue
        quietos = [v for sp, f, v in D["nada"] if sp == split and f == s]
        for _ in range(rondas):
            palabras = list(rng.choice(elegibles, min(M, len(elegibles)), replace=False))
            grupos, positivos = [], []
            for k, w in enumerate(palabras):
                v = rng.permutation(por[w])
                grupos.append(D["emb"][v[:K]])
                positivos += [(int(i), k) for i in v[K:]]
            negativos = [i for i in idx if meta[i][2] not in palabras]
            negativos = rng.choice(negativos, min(150, len(negativos)), replace=False)
            corte = personal.umbral(len(palabras), ajustes)

            def decidir(x):
                return personal.elegir(personal.similitudes(x, grupos), corte, ajustes["margen"])

            for i, k in positivos:
                r = decidir(D["emb"][i])
                g = "kn" if meta[i][2] in kn else "new"
                mal = D["top"][i] != meta[i][2]
                ok = r is not None and r[0] == k
                c["pos"] += 1
                c["ok"] += ok
                c["pos_" + g] += 1
                c["ok_" + g] += ok
                c["mal"] += mal
                c["ok_mal"] += ok and mal
                c["otra"] += r is not None and r[0] != k
            for i in negativos:
                robado = decidir(D["emb"][i]) is not None
                c["neg"] += 1
                c["robo"] += robado
                c["robo_bien"] += robado and D["top"][i] == meta[i][2]
            for v in quietos:
                c["quieto"] += 1
                c["robo_quieto"] += decidir(v) is not None
    return c


def pct(c, a: str, b: str) -> str:
    return f"{100 * c[a] / c[b]:5.1f}% ({c[a]}/{c[b]})" if c[b] else "   -  (0)"


def tabla(meta, D, aj, nombre, firmantes, split, tamanos) -> None:
    print(f"\n=== {nombre}: {', '.join(firmantes)}")
    for K, M in tamanos:
        c = simular(meta, D, firmantes, split, K, M, aj)
        print(f"K={K} examples, up to {M} words")
        print(f"  recall: all {pct(c, 'ok', 'pos')} | added words {pct(c, 'ok_new', 'pos_new')}"
              f" | first 250 {pct(c, 'ok_kn', 'pos_kn')}")
        print(f"  recall where the general model was wrong {pct(c, 'ok_mal', 'mal')} | answered another"
              f" enrolled word {pct(c, 'otra', 'pos')}")
        print(f"  damage (non-enrolled sign taken): {pct(c, 'robo', 'neg')} | taken AND general was right"
              f" {pct(c, 'robo_bien', 'neg')} | word on a no-sign window {pct(c, 'robo_quieto', 'quieto')}")


def _tomas(meta, D, firmantes):
    """-> (best-sibling similarity of good takes, of a take of another word, sorted best-sibling values per word)."""
    rng = np.random.default_rng(3)
    por = collections.defaultdict(list)
    for i, (sp, s, w) in enumerate(meta):
        if sp == "train" and s in firmantes:
            por[(s, w)].append(i)
    claves = [k for k, v in por.items() if len(v) >= 5]
    buenas, malas, grupos = [], [], []
    for _ in range(3000):
        s, w = claves[rng.integers(len(claves))]
        v = D["emb"][rng.permutation(por[(s, w)])[:5]]
        sim = v @ v.T
        np.fill_diagonal(sim, -np.inf)
        buenas += sim.max(1).tolist()
        grupos.append(np.sort(sim.max(1)))
        otros = [k for k in claves if k[0] == s and k[1] != w]
        malo = D["emb"][rng.choice(por[otros[rng.integers(len(otros))]])]
        malas.append(float((v[:4] @ malo).max()))
    return np.array(buenas), np.array(malas), np.array(grupos)


def tomas(meta, D, aj) -> None:
    buenas, malas, grupos = _tomas(meta, D, APARTE)
    print(f"\nOdd-take check (5 takes, held-out signers): good take flagged {100 * (buenas < aj['umbral_toma']).mean():.1f}%,"
          f" take of another word caught {100 * (malas < aj['umbral_toma']).mean():.1f}%;"
          f" good word marked «dudosa» {100 * (grupos[:, 2] < aj['corte_dudosa']).mean():.1f}%")


def calibrar(meta, D) -> dict:
    """Thresholds of the current model, from the AJUSTE signers."""
    aj = dict(personal.POR_DEFECTO)
    for nombre, M, dano, extra in (("umbral_pocas", 5, DANO_5, MARGEN_NUNCA_VISTAS_5),
                                   ("umbral_muchas", 20, DANO_20, MARGEN_NUNCA_VISTAS_20)):
        lo, hi = 0.0, 1.0
        for _ in range(12):  # smallest threshold that keeps the damage under the target
            u = (lo + hi) / 2
            a = {**aj, "umbral_pocas": u, "umbral_muchas": u}
            c = collections.Counter()
            for K in (3, 5):
                c += simular(meta, D, AJUSTE, "train", K, M, a, rondas=6)
            lo, hi = (lo, u) if c["robo"] <= dano * c["neg"] else (u, hi)
        aj[nombre] = round(min(hi + extra, 0.99), 3)
    aj["umbral_muchas"] = max(aj["umbral_muchas"], aj["umbral_pocas"])
    buenas, _, grupos = _tomas(meta, D, AJUSTE)
    aj["umbral_toma"] = round(float(np.quantile(buenas, TOMA_FALSA)), 3)
    # «dudosa» = fewer than 3 of 5 takes have a sibling, so the 3rd smallest of the 5 values decides
    aj["corte_dudosa"] = round(float(np.quantile(grupos[:, 2], DUDOSA_FALSA)), 3)
    return aj


def latencia(nombre: str, n_palabras: int = 20, n: int = 30) -> None:
    """Time of CapaPersonal.predecir on real segments with n_palabras enrolled (temporary folder)."""
    segs = []
    for r in sorted((LAB / "test").glob("*/*.npy"))[::7]:
        if ".tmp" not in r.name:
            s = recortar(np.load(r, allow_pickle=False).astype(np.float32))
            if s is not None:
                segs.append(s)
        if len(segs) >= n_palabras + n:
            break
    with tempfile.TemporaryDirectory() as d:
        capa = personal.CapaPersonal(d, config(nombre))
        for k in range(n_palabras):
            capa.agregar(f"word {k}", [segs[k]])
        capa.predecir(segs[n_palabras])  # warm-up
        ms = []
        for s in segs[n_palabras:]:
            t = time.perf_counter()
            capa.predecir(s)
            ms.append((time.perf_counter() - t) * 1000)
    print(f"Latency of predecir ({n_palabras} words, {len(ms)} segments, median length"
          f" {int(np.median([len(s) for s in segs]))} frames): median {np.median(ms):.0f} ms,"
          f" p95 {np.percentile(ms, 95):.0f} ms, max {max(ms):.0f} ms")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate and calibrate the personal layer")
    ap.add_argument("--calibrar", action="store_true", help="write the thresholds of the current model")
    ap.add_argument("--actualizar", action="store_true", help="extract clips added since the cache was made")
    ap.add_argument("--procesos", type=int, default=2)
    args = ap.parse_args(argv)
    rendimiento.velocidad_completa()
    if not LAB.is_dir():
        print(f"Lab data not found: {LAB}")
        return 1
    procesos = max(1, min(args.procesos, 3))

    if args.calibrar:
        cfg = config()
        m = cfg.get("modelo") or {}
        if m.get("tipo") != "unificado":
            print("Only the «unificado» model type is calibrated.")
            return 1
        ruta = ASL / m["personal"]
        d = json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else {}
        d.setdefault("partes", PARTES)
        d["modelo_sha256"] = m["sha256"]
        ruta.write_text(json.dumps(d, indent=1), encoding="utf-8")  # «partes» must exist before extracting
        meta, D = vectores("config", procesos, args.actualizar)
        d.update(calibrar(meta, D))
        ruta.write_text(json.dumps(d, indent=1), encoding="utf-8")
        print(f"Written {ruta}:\n{json.dumps(d, indent=1)}")
        return 0

    datos = {}
    for nombre in ("config", "config_anterior"):
        if (ASL / f"{nombre}.json").is_file():
            try:
                datos[nombre] = vectores(nombre, procesos, args.actualizar)
            except FileNotFoundError as exc:
                print(exc)
    comunes = set.intersection(*(set(D["clave"].tolist()) for _, D in datos.values()))
    for nombre, (meta, D) in datos.items():
        sel = np.array([k in comunes for k in D["clave"].tolist()])
        meta = [m for m, ok in zip(meta, sel) if ok]
        D = {**D, **{k: D[k][sel] for k in ("clave", "emb", "top")}}
        aj = personal.Perfil(config(nombre)).ajustes
        print(f"\n################ {nombre}.json | {len(meta)} clips | {aj}")
        tabla(meta, D, aj, "HELD-OUT train signers", APARTE, "train", [(3, 5), (5, 5), (3, 20), (5, 20)])
        test = sorted({m[1] for m in meta if m[0] == "test"})
        tabla(meta, D, aj, "TEST signers (few clips per word: small sample)", test, "test", [(3, 5), (5, 5)])
        tomas(meta, D, aj)
        latencia(nombre)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
