"""Entrena el modelo PROPIO de un vocabulario pequeño (p. ej. «Mi frase») con tus grabaciones.

Uso:  .venv\\Scripts\\python.exe train.py --lengua asl_mi_frase
      (opcional) --datos <carpeta> --salida <carpeta>  para no tocar los archivos del proyecto.

Lee <datos>/<clase>/*.npy (30,543,3), extrae características (features.py), aumenta los datos,
entrena una red pequeña (Linear + Conv1D + GRU bidireccional) en CPU con parada temprana,
exporta a ONNX (config/<lengua>/modelo.onnx), comprueba que onnxruntime = PyTorch y escribe metrics.json.
Todo local, sin red.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

import features
import landmarks
import lengua

RAIZ = Path(__file__).resolve().parent
MIN_MUESTRAS = 10


# ---------- datos ----------
def cargar_datos(carpeta: Path, clases: list[str]):
    """-> (lista de (30,61,2) normalizados, etiquetas np.int, rutas, conteo por clase)."""
    X, y, rutas = [], [], []
    for i, c in enumerate(clases):
        for f in sorted((carpeta / c).glob("*.npy")) if (carpeta / c).is_dir() else []:
            try:
                a = np.load(f)
                if a.ndim != 3 or a.shape[1:] != (landmarks.N_PUNTOS, 3):
                    raise ValueError(f"forma {a.shape}")
                if a.shape[0] != features.LARGO:
                    a = landmarks.remuestrear(a, features.LARGO)
            except Exception as exc:  # archivo raro: se avisa y se sigue
                print(f"  aviso: se omite {f.name}: {exc}")
                continue
            X.append(features.normalizar(a))
            y.append(i)
            rutas.append(f)
    return X, np.array(y, np.int64), rutas


def dividir(y: np.ndarray, frac: float, rng: np.random.Generator):
    """Reparto estratificado por clase (cada archivo es una muestra): -> (idx_train, idx_val)."""
    tr, va = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_val = max(1, int(round(frac * len(idx)))) if len(idx) > 1 else 0
        va += list(idx[:n_val])
        tr += list(idx[n_val:])
    return np.array(tr), np.array(va)


# ---------- aumento de datos (sobre puntos ya normalizados) ----------
def _interp(pts: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Interpola en el tiempo en las posiciones `pos`; si un vecino es NaN usa el más cercano."""
    t = pts.shape[0]
    i0 = np.clip(np.floor(pos).astype(int), 0, t - 1)
    i1 = np.minimum(i0 + 1, t - 1)
    w = (pos - i0).astype(np.float32)[:, None, None]
    a, b = pts[i0], pts[i1]
    out = a * (1 - w) + b * w
    return np.where(np.isnan(a) | np.isnan(b), np.where(w < 0.5, a, b), out).astype(np.float32)


def aumentar(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pequeña rotación/escala/desplazamiento, deformación del tiempo, cuadros perdidos y ruido."""
    t = pts.shape[0]
    p = pts.copy()
    # deformación del tiempo (velocidad variable) + recorte de 0-3 cuadros por lado
    if rng.random() < 0.8:
        a, b = rng.integers(0, 4), rng.integers(0, 4)
        vel = np.clip(1 + 0.35 * np.convolve(rng.standard_normal(t + 4), np.ones(5) / 5, "valid")[:t - 1] * 2.2,
                      0.4, 2.0)
        pos = np.concatenate([[0], np.cumsum(vel)])
        pos = a + pos / pos[-1] * (t - 1 - a - b)
        p = _interp(p, pos)
    # rotación, escala y desplazamiento de todo el cuerpo
    if rng.random() < 0.8:
        ang = np.deg2rad(rng.normal(0, 6))
        c, s = np.cos(ang), np.sin(ang)
        rot = np.array([[c, -s], [s, c]], np.float32)
        p = (p @ rot.T) * rng.uniform(0.9, 1.1) + rng.normal(0, 0.06, 2).astype(np.float32)
    # las manos pueden estar un poco más arriba/abajo/lejos
    if rng.random() < 0.6:
        p[:, :42] = p[:, :42] * rng.uniform(0.92, 1.08) + rng.normal(0, 0.06, 2).astype(np.float32)
    # cuadros perdidos (una mano deja de detectarse un momento)
    if rng.random() < 0.5:
        for sl in (slice(0, 21), slice(21, 42)):
            caidos = rng.random(t) < 0.08
            p[caidos, sl] = np.nan
    p = p + rng.normal(0, 0.008, p.shape).astype(np.float32)
    return p


def construir_x(pts_lista, idx, rng=None) -> np.ndarray:
    return np.stack([features.a_features(aumentar(pts_lista[i], rng) if rng is not None else pts_lista[i])
                     for i in idx]).astype(np.float32)


# ---------- modelo ----------
TAM_GRANDE = {"ancho": 192, "oculto": 192, "capas": 2}   # --grande: GRU más ancho y de 2 capas


class Red(nn.Module):
    def __init__(self, d: int, n_clases: int, ancho: int = 96, oculto: int = 96, capas: int = 1) -> None:
        super().__init__()
        self.entrada = nn.Sequential(nn.Linear(d, ancho), nn.LayerNorm(ancho), nn.GELU(), nn.Dropout(0.2))
        self.conv = nn.Conv1d(ancho, ancho, 5, padding=2)
        self.gru = nn.GRU(ancho, oculto, num_layers=capas, batch_first=True, bidirectional=True,
                          dropout=0.2 if capas > 1 else 0.0)
        self.salida = nn.Sequential(nn.Dropout(0.3), nn.Linear(oculto * 4, n_clases))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.entrada(x)
        h = h + torch.nn.functional.gelu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        o, _ = self.gru(h)
        return self.salida(torch.cat([o.mean(1), o.amax(1)], dim=1))


def elegir_dispositivo(forzar_cpu: bool = False) -> torch.device:
    """cuda si hay GPU (y no se fuerza --cpu), si no cpu."""
    return torch.device("cuda" if (torch.cuda.is_available() and not forzar_cpu) else "cpu")


def predecir(red: nn.Module, x: np.ndarray) -> np.ndarray:
    """Logits (numpy) de `x`; usa el dispositivo donde esté la red (lotes de 512 para no llenar la GPU)."""
    red.eval()
    dev = next(red.parameters()).device
    with torch.no_grad():
        salida = [red(torch.from_numpy(x[k:k + 512]).to(dev)).float().cpu().numpy() for k in range(0, len(x), 512)]
    return np.concatenate(salida) if salida else np.zeros((0, 0), np.float32)


def matriz_confusion(y: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros((n, n), int)
    for a, b in zip(y, pred):
        m[a, b] += 1
    return m


def imprimir_resultados(m: np.ndarray, clases: list[str]) -> list[float | None]:
    accs = []
    print("\nAcierto por clase (validación):")
    for i, c in enumerate(clases):
        tot = m[i].sum()
        acc = m[i, i] / tot if tot else None
        accs.append(acc)
        print(f"  {c:<10} {m[i, i]:>3}/{tot:<3} " + ("" if acc is None else f"{100 * acc:5.1f} %"))
    ancho = max(len(c) for c in clases) + 1
    print("\nMatriz de confusión (filas = real, columnas = predicho):")
    print(" " * ancho + " ".join(f"{c[:5]:>5}" for c in clases))
    for i, c in enumerate(clases):
        print(f"{c:<{ancho}}" + " ".join(f"{v:>5}" for v in m[i]))
    return accs


# ---------- entrenamiento ----------
def entrenar(X, y, clases, epocas: int, paciencia: int, semilla: int, frac_val: float = 0.2,
             indices: tuple | None = None, pesos: np.ndarray | None = None,
             por_epoca: int | None = None, macro: bool = False, log: int = 10,
             dispositivo: torch.device | str = "cpu", grande: bool = False, lote: int = 32):
    """Entrena la Red. Opcionales (los usa train_ampliacion.py; por defecto = comportamiento de siempre):
    indices=(i_tr, i_va) reparto ya hecho; pesos=probabilidad relativa de cada muestra de i_tr (sorteo con
    reemplazo, `por_epoca` muestras por época); macro=True elige la mejor época por acierto medio por clase.
    dispositivo="cuda" entrena en la GPU (el aumento de datos sigue en la CPU); grande=True usa TAM_GRANDE.
    Devuelve la red en `dispositivo` (para exportar usa exportar_onnx, que trabaja sobre una copia en CPU)."""
    rng = np.random.default_rng(semilla)
    torch.manual_seed(semilla)
    torch.set_num_threads(4)
    i_tr, i_va = indices if indices is not None else dividir(y, frac_val, rng)
    i_tr, i_va = np.asarray(i_tr), np.asarray(i_va)
    if pesos is not None:
        pesos = np.asarray(pesos, np.float64)
        pesos = pesos / pesos.sum()
    xv, yv = construir_x(X, i_va), y[i_va]
    dev = torch.device(dispositivo)
    red = Red(features.N_FEATURES, len(clases), **(TAM_GRANDE if grande else {})).to(dev)
    opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)
    perdida = nn.CrossEntropyLoss(label_smoothing=0.05)
    mejor = (-1.0, 1e9)
    mejor_estado, mejor_ep, sin_mejora = None, 0, 0
    t0 = time.time()
    t_ep: list[float] = []

    def preparar():
        """Sorteo de la época + aumento de datos (CPU). Usa siempre el mismo `rng` en orden: mismo resultado con o sin hilo."""
        orden = rng.permutation(i_tr) if pesos is None else rng.choice(i_tr, size=por_epoca or len(i_tr), p=pesos)
        return torch.from_numpy(construir_x(X, orden, rng)), torch.from_numpy(y[orden]), orden

    ex = pre = None
    if dev.type == "cuda":
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(1)
        pre = ex.submit(preparar)
    for ep in range(1, epocas + 1):
        te0 = time.time()
        red.train()
        if pre is None:
            xt, yt, orden = preparar()
        else:   # GPU: el aumento de la época siguiente se prepara en un hilo mientras la GPU entrena esta
            xt, yt, orden = (pre.result() if pre is not None else None)
            pre = ex.submit(preparar)
        xt, yt = xt.to(dev), yt.to(dev)
        for k in range(0, len(orden), lote):
            opt.zero_grad()
            perdida(red(xt[k:k + lote]), yt[k:k + lote]).backward()
            opt.step()
        sched.step()
        lv = predecir(red, xv)
        acc = float((lv.argmax(1) == yv).mean())
        if macro:
            acc = float(np.mean([(lv[yv == c].argmax(1) == c).mean() for c in np.unique(yv)]))
        loss = float(perdida(torch.from_numpy(lv), torch.from_numpy(yv)))
        if (acc, -loss) > (mejor[0], -mejor[1]):
            mejor, mejor_ep, sin_mejora = (acc, loss), ep, 0
            mejor_estado = {k: v.clone() for k, v in red.state_dict().items()}
        else:
            sin_mejora += 1
        t_ep.append(time.time() - te0)
        if ep % log == 0 or ep == 1:
            print(f"  época {ep:>3}  val acierto {100 * acc:5.1f} %  pérdida {loss:.3f}  "
                  f"({time.time() - t0:.0f} s, {t_ep[-1]:.2f} s/época, {dev.type})")
        if sin_mejora >= paciencia:
            print(f"  parada temprana en la época {ep} (mejor: {mejor_ep})")
            break
    if ex is not None:
        ex.shutdown(wait=False, cancel_futures=True)
    red.load_state_dict(mejor_estado)
    print(f"  dispositivo {dev.type}{' (grande)' if grande else ''}: {np.mean(t_ep):.2f} s por época de media "
          f"({len(t_ep)} épocas, {time.time() - t0:.0f} s)")
    entrenar.ultimo_tiempo_epoca = float(np.mean(t_ep))
    return red, xv, yv, i_tr, i_va, mejor_ep


def exportar_onnx(red: nn.Module, ruta: Path, clases: list[str], xv: np.ndarray) -> float:
    """Exporta con batch dinámico, guarda las clases dentro del archivo y compara con onnxruntime."""
    import onnx
    import onnxruntime as ort
    red = copy.deepcopy(red).cpu()   # la exportación siempre sale de una copia en CPU
    red.eval()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ejemplo = torch.from_numpy(xv[:1])
    torch.onnx.export(red, ejemplo, str(ruta), input_names=["entrada"], output_names=["logits"],
                      dynamic_axes={"entrada": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    m = onnx.load(str(ruta))
    meta = m.metadata_props.add()
    meta.key, meta.value = "clases", json.dumps(clases, ensure_ascii=False)
    onnx.save(m, str(ruta))
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    maxdif = 0.0
    for lote in (xv, xv[:1], xv[:3]):  # varios tamaños de batch
        esperado = predecir(red, lote)
        obtenido = sesion.run(None, {"entrada": lote})[0]
        maxdif = max(maxdif, float(np.abs(esperado - obtenido).max()))
        np.testing.assert_allclose(obtenido, esperado, atol=1e-4)
    return maxdif


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Entrenar el modelo propio de un vocabulario")
    ap.add_argument("--lengua", default="asl_mi_frase", help="carpeta dentro de config/")
    ap.add_argument("--datos", help="carpeta con <clase>/*.npy (por defecto la «carpeta_datos» del config)")
    ap.add_argument("--salida", help="dónde escribir modelo.onnx y metrics.json (por defecto config/<lengua>/)")
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--paciencia", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="no usar la GPU aunque haya")
    ap.add_argument("--grande", action="store_true", help="modelo más grande (GRU 192 de 2 capas)")
    ap.add_argument("--forzar", action="store_true", help="entrenar aunque alguna clase tenga <10 muestras")
    args = ap.parse_args(argv)

    cfg = lengua.cargar_config(args.lengua)
    clases = cfg["clases"]
    datos = Path(args.datos) if args.datos else RAIZ / cfg.get("carpeta_datos", "data")
    salida = Path(args.salida) if args.salida else cfg["dir"]
    archivo = Path(cfg.get("modelo", {}).get("archivo", "modelo.onnx")).name
    print(f"Vocabulario: {args.lengua} | datos: {datos} | salida: {salida / archivo}")

    X, y, _rutas = cargar_datos(datos, clases)
    cuenta = {c: int((y == i).sum()) for i, c in enumerate(clases)}
    print("Muestras por clase:", ", ".join(f"{c}={n}" for c, n in cuenta.items()))
    pocas = [c for c, n in cuenta.items() if n < MIN_MUESTRAS]
    if pocas:
        print(f"AVISO: menos de {MIN_MUESTRAS} muestras en: {', '.join(pocas)}. Graba más (unas 25 por seña).")
        if not args.forzar:
            print("No se entrena. (Con --forzar se entrena igual, pero no será fiable.)")
            return 2

    dev = elegir_dispositivo(args.cpu)
    print(f"Dispositivo: {dev.type}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    red, xv, yv, i_tr, i_va, mejor_ep = entrenar(X, y, clases, args.epocas, args.paciencia, args.semilla,
                                                 dispositivo=dev, grande=args.grande)
    pred = predecir(red, xv).argmax(1)
    val_acc = float((pred == yv).mean())
    m = matriz_confusion(yv, pred, len(clases))
    accs = imprimir_resultados(m, clases)
    print(f"\nAcierto total en validación: {100 * val_acc:.1f} % ({int((pred == yv).sum())}/{len(yv)})")

    dif = exportar_onnx(red, salida / archivo, clases, xv)
    print(f"ONNX guardado: {salida / archivo} (diferencia máx. con PyTorch: {dif:.2e})")
    metricas = {
        "fecha": datetime.now().isoformat(timespec="seconds"), "lengua": args.lengua, "clases": clases,
        "muestras_por_clase": cuenta, "entrenamiento": int(len(i_tr)), "validacion": int(len(i_va)),
        "val_acc": round(val_acc, 4),
        "val_acc_por_clase": {c: (None if a is None else round(float(a), 4)) for c, a in zip(clases, accs)},
        "matriz_confusion": m.tolist(), "mejor_epoca": mejor_ep, "semilla": args.semilla,
        "features": {"n": features.N_FEATURES, "puntos": features.N_PUNTOS, "largo": features.LARGO},
        "torch": torch.__version__,
        "nota": "Modelo personal: reconoce tu forma de señar. Demo, no un traductor general.",
    }
    (salida / "metrics.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Métricas: {salida / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
