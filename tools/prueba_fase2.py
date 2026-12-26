"""Pruebas de la Fase 2 (sin cámara, sin red): python tools\\prueba_fase2.py"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import landmarks as L  # noqa: E402
import lengua  # noqa: E402
import record_dataset as R  # noqa: E402


def prueba_config() -> None:
    cfg = lengua.cargar_config()
    assert cfg["clases"][-1] == "_nada" and len(cfg["clases"]) == 11 and cfg["dir"].is_dir()
    print("config OK:", cfg["clases"])


def prueba_results_to_array() -> None:
    a = L.results_to_array(L.resultados_falsos(con_manos=False, n_cara=478))
    assert a.shape == (543, 3) and a.dtype == np.float32
    assert np.isfinite(a[L.FACE]).all() and np.isfinite(a[L.POSE]).all()
    assert np.isnan(a[L.LHAND]).all() and np.isnan(a[L.RHAND]).all()   # mano ausente -> NaN
    b = L.results_to_array(L.resultados_falsos(con_manos=True, n_cara=478))
    assert np.isfinite(b).all()
    assert np.isclose(b[467, 0], 0.5 + 467e-3)          # solo 468 puntos de cara
    assert np.isclose(b[468, 0], 0.2) and np.isclose(b[522, 0], 0.7)   # orden: cara, izq, pose, der
    print("results_to_array OK")


def parquet_sintetico(ruta: Path, t: int = 23) -> np.ndarray:
    """Parquet con formato Kaggle (filas barajadas, manos NaN en algunos cuadros). Devuelve lo esperado."""
    rng = np.random.default_rng(0)
    esperado = rng.random((t, 543, 3)).astype(np.float32)
    esperado[3:6, L.LHAND] = np.nan
    esperado[:, L.RHAND] = np.nan
    esperado[10:14, L.FACE] = np.nan
    filas = []
    tipos = [("face", L.FACE), ("left_hand", L.LHAND), ("pose", L.POSE), ("right_hand", L.RHAND)]
    for f in range(t):
        for tipo, sl in tipos:
            for i in range(sl.stop - sl.start):
                x, y, z = esperado[f, sl.start + i]
                filas.append((f * 2 + 5, f"{f * 2 + 5}-{tipo}-{i}", tipo, i, x, y, z))   # frames no consecutivos
    df = pd.DataFrame(filas, columns=["frame", "row_id", "type", "landmark_index", "x", "y", "z"])
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)   # filas en desorden
    df.to_parquet(ruta)
    return esperado


def prueba_parquet(tmp: Path) -> None:
    ruta = tmp / "seq.parquet"
    esp = parquet_sintetico(ruta, 23)
    arr = L.parquet_a_array(ruta)
    assert arr.shape == (23, 543, 3) and arr.dtype == np.float32
    assert np.allclose(arr, esp, equal_nan=True)
    out = L.remuestrear(arr, 30)
    assert out.shape == (30, 543, 3) and out.dtype == np.float32
    assert np.allclose(out[0], esp[0], equal_nan=True)       # extremos conservados
    assert np.allclose(out[-1], esp[-1], equal_nan=True)
    assert np.isnan(out[:, L.RHAND]).all()                   # nunca hubo mano derecha
    assert np.isfinite(out[:, L.POSE]).all()
    # interpolación lineal en un punto intermedio entre cuadros sin NaN
    i = 15
    pos = i * 22 / 29
    k, w = int(np.floor(pos)), pos - int(np.floor(pos))
    assert np.allclose(out[i, L.POSE], esp[k, L.POSE] * (1 - w) + esp[k + 1, L.POSE] * w, atol=1e-5)
    # vecino NaN -> valor del cuadro más cercano (no NaN si el otro es válido)
    seq = np.zeros((2, 543, 3), np.float32)
    seq[0, 0] = np.nan
    seq[1, 0] = [1, 2, 3]
    r = L.remuestrear(seq, 5)
    assert np.isnan(r[:2, 0]).all() and np.allclose(r[2:, 0], [1, 2, 3])   # gana el cuadro más cercano
    assert np.isfinite(r[:, 1:]).all()
    # T == 1 se repite
    uno = L.remuestrear(esp[:1], 30)
    assert uno.shape == (30, 543, 3) and np.allclose(uno[17], esp[0], equal_nan=True)
    print("parquet_a_array + remuestrear OK")


def correr(g: R.Grabador, falso, t0: float, max_t: float = 20.0):
    t, vistos, guardados = t0, [], []
    while t < t0 + max_t and not (g.estado == R.REPOSO):
        info = g.actualizar(falso, t)
        if not vistos or vistos[-1] != info["estado"]:
            vistos.append(info["estado"])
        if info["guardado"]:
            guardados.append(info["guardado"])
        t += 0.04
    return vistos, guardados, t


def prueba_grabador(tmp: Path) -> None:
    cfg = lengua.cargar_config()
    g = R.Grabador(cfg, tmp / "d", cuenta_atras=0.3)
    assert g.estado == R.REPOSO and not g.iniciar("no_existe", 0.0)
    assert g.iniciar("yes", 0.0) and not g.iniciar("no", 0.0)   # ocupado: ignora
    vistos, guardados, t = correr(g, L.resultados_falsos(True), 0.0)
    assert vistos == [R.CUENTA, R.GRABANDO, R.GUARDADO, R.REPOSO], vistos
    assert len(guardados) == 1 and guardados[0].name.startswith("yo_")
    assert np.load(guardados[0]).shape == (30, 543, 3)
    # sin manos en una seña: se rechaza y no se guarda
    g.iniciar("yes", t)
    _, guardados, t = correr(g, L.resultados_falsos(False), t)
    assert guardados == [] and len(list((tmp / "d" / "yes").glob("yo_*.npy"))) == 1
    # la clase "nada" sí se acepta sin manos
    g.iniciar("_nada", t)
    _, guardados, t = correr(g, L.resultados_falsos(False), t)
    assert len(guardados) == 1
    # modo continuo: varios clips seguidos hasta detener()
    g.iniciar("_nada", t, continuo=True)
    falso, n = L.resultados_falsos(False), 0
    while n < 3 and t < 100:
        info = g.actualizar(falso, t)
        n += info["guardado"] is not None
        t += 0.04
    g.detener()
    assert n == 3 and g.estado == R.REPOSO
    c = g.conteos()
    assert c["yes"]["yo"] == 1 and c["_nada"]["yo"] >= 4 and c["yes"]["kaggle"] == 0
    print("Grabador OK:", c["yes"], c["_nada"])


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="prueba_fase2_"))
    try:
        prueba_config()
        prueba_results_to_array()
        prueba_parquet(tmp)
        prueba_grabador(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PRUEBA FASE 2 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
