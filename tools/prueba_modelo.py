"""Tests of the unified model in the app (no camera). Run after shipping a new model:

  python tools/prueba_modelo.py

Checks that the app prepares a sign exactly like training did (needs the lab folder; skipped without it),
that a damaged or missing model file gives the friendly error, and that the configs are consistent.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
LAB = RAIZ.parent / "senas-subtitulos"
sys.path.insert(0, str(RAIZ))

import reconocedor  # noqa: E402  (imports ai_edge_litert first)

import numpy as np  # noqa: E402

import lengua  # noqa: E402
import personal  # noqa: E402
import unificado  # noqa: E402

fallos: list[str] = []


def ver(ok, nombre: str) -> None:
    print(("ok   " if ok else "FAIL ") + nombre)
    if not ok:
        fallos.append(nombre)


def clips(n: int = 40) -> list[np.ndarray]:
    fs = sorted((LAB / "datos_popsign" / "test").glob("*/*.npy"))
    return [np.load(f, allow_pickle=False).astype(np.float32) for f in fs[::max(1, len(fs) // n)][:n]
            if ".tmp" not in f.name]


def falsa(semilla: int, largo: int = 40) -> np.ndarray:
    a = np.random.default_rng(semilla).random((largo, 543, 3)).astype(np.float32)
    a[::7, 468:489] = np.nan
    return a


def igual_que_entrenamiento(cfg: dict, rec) -> None:
    if not (LAB / "train_unificado.py").is_file():
        print("skipped: comparison with the training code (no lab folder)")
        return
    sys.path.append(str(LAB))
    import train_unificado as tu  # needs torch: only in this test

    reales = clips()
    seqs = reales + [falsa(1, 8), falsa(2, 96), falsa(3, 97), falsa(4, 250)]
    ver(unificado.IDX == tu.IDX and unificado.MAXLEN == tu.MAXLEN, "same points and longest length as training")
    with tempfile.TemporaryDirectory() as d:
        shutil.copyfile(cfg["dir"] / cfg["modelo"]["archivo"], Path(d) / "unificado.onnx")
        datos = json.loads((cfg["dir"] / cfg["modelo"]["datos"]).read_text(encoding="utf-8"))
        regla = {**datos, "threshold": cfg["umbral"], "margin": 0.0}
        (Path(d) / "regla.json").write_text(json.dumps(regla), encoding="utf-8")
        U = tu.Unified(Path(d))
        peor, entradas, decisiones = 0.0, True, True
        for s in seqs:
            x = tu.fit_length(tu.pick(s)).astype(np.float16).astype(np.float32)[None]
            entradas &= np.array_equal(unificado.preparar(s), x, equal_nan=True)
            lg = U.ses.run(None, {"points": x, "mask": np.ones(x.shape[:2], np.float32)})[0][0]
            peor = max(peor, float(np.abs(lg - rec._modelo.logits(s)).max()))
            top, mostrada = U(s)
            sale = rec.predecir(s)
            decisiones &= (sale[0][0] if sale else None) == top
            decisiones &= (sale[0][0] if sale and sale[0][1] >= cfg["umbral"] else None) == mostrada
        ver(entradas, f"same model input as training ({len(reales)} real clips and 4 odd ones)")
        ver(peor == 0.0, f"same logits as the training code (largest difference {peor:g})")
        ver(decisiones, "same top word and same shown word as the training rule")


def main() -> int:
    cfg = lengua.cargar_config("asl")
    m = cfg["modelo"]
    ver(m["tipo"] == "unificado" and m["version"] == "2026-12-25", "current config uses the unified model")
    ver(reconocedor.archivos_faltantes(cfg) == [], "model files are present")
    rec = reconocedor.Reconocedor(cfg)
    palabras = [c for c in rec.nombres.values() if c != "_nada"]
    etiquetas = lengua._etiquetas(cfg)
    ver(len(palabras) == 295 and all(etiquetas.get(w, {}).get("en") and etiquetas[w].get("es") for w in palabras),
        "295 words, all with an English and a Spanish label")
    ver("tv" not in {w.lower() for w in palabras} and "TV" not in etiquetas, "«TV» is not in this model")
    ver(set(cfg["signs"]) <= set(palabras), "the 10 demo signs are in the model")
    ver(0.30 <= cfg["umbral"] <= 0.90, "the subtitle threshold fits the slider")
    perso = json.loads((cfg["dir"] / m["personal"]).read_text(encoding="utf-8"))
    ver(perso["modelo_sha256"] == m["sha256"], "personal thresholds belong to this model (else: --calibrar)")

    ex = personal.Perfil(cfg).extractor()
    s = falsa(6)
    sin_cara = s.copy()
    sin_cara[:, 100:460] = np.nan  # none of the 8 kept points is in this range except two, restored below
    for i in (152, 263, 291):
        sin_cara[:, i] = s[:, i]
    v = ex.vector(s)
    ver(abs(float(np.linalg.norm(v)) - 1) < 1e-5 and np.allclose(v, ex.vector(sin_cara), atol=1e-6),
        "personal layer: unit vector, same with a stripped face")
    ver(np.array_equal(ex._m.correr(s)[0], rec._modelo.logits(s)), "extra outputs leave the logits identical")

    top = rec.predecir(falsa(5))
    ver(len(top) <= 5 and all(0 < p <= 1 and w != "_nada" for w, p in top), "output shape")
    solo = rec.predecir(falsa(5), solo=set(cfg["signs"]))
    ver(all(w in cfg["signs"] for w, _ in solo), "«only 10 signs» stays inside the 10")
    nada = list(rec.nombres.values()).index("_nada")
    real = rec._correr
    rec._correr = lambda s: np.where(np.arange(len(rec.nombres)) == nada, 20.0, 0.0)
    ver(rec.predecir(falsa(5)) == [], "«_nada» on top gives no word")
    rec._correr = real

    with tempfile.TemporaryDirectory() as d:
        tmp = {**cfg, "dir": Path(d)}
        for nombre in (m["datos"], m["archivo"]):
            shutil.copyfile(cfg["dir"] / nombre, Path(d) / nombre)

        def amable() -> bool:
            try:
                reconocedor.Reconocedor(tmp)
            except reconocedor.ModeloNoEncontrado:
                return True
            return False

        crudo = bytearray((Path(d) / m["archivo"]).read_bytes())
        crudo[len(crudo) // 2] ^= 1
        (Path(d) / m["archivo"]).write_bytes(bytes(crudo))
        ver(amable(), "damaged model file: friendly error")
        (Path(d) / m["archivo"]).unlink()
        ver(amable() and reconocedor.archivos_faltantes(tmp) == [Path(d) / m["archivo"]],
            "missing model file: friendly error")

    anterior = cfg["dir"] / "config_anterior.json"
    if anterior.is_file():
        viejo = json.loads(anterior.read_text(encoding="utf-8"))
        viejo.update(dir=cfg["dir"], clases=list(viejo["signs"]) + [viejo["idle_class"]])
        if reconocedor.archivos_faltantes(viejo):
            print("skipped: previous configuration (its Kaggle files are not here)")
        else:
            v = reconocedor.Reconocedor(viejo)
            ver(v.tipo == "tflite_kaggle" and v.ampliacion_activa and v.arbitro_activo,
                "previous configuration still loads")

    igual_que_entrenamiento(cfg, rec)
    print(f"\n{'all passed' if not fallos else f'{len(fallos)} FAILED'}")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
