"""Descarga señas seleccionadas de PopSign 2.1 (ASL, Georgia Tech + DPAN, CC BY 4.0), extrae los landmarks
de MediaPipe Holistic en local y BORRA cada video. Solo se conservan los landmarks.

Uso (desde la carpeta del proyecto):
  .venv\\Scripts\\python.exe tools\\descargar_popsign.py --senas help,work --por-sena 20 --eval-por-sena 5
  .venv\\Scripts\\python.exe tools\\descargar_popsign.py --lista mis_senas.txt --por-sena 60

Salida:  datos_popsign/<split>/<sena>/<archivo>.npy   float32 (T,543,3), largo variable, NaN = falta
         datos_popsign/descargas.csv   (sign, split, file, frames, hands_ratio, status, dl_s, ext_s, mb)
         split = "train" (--por-sena) y "test" (--eval-por-sena, aparte para evaluar).
Retoma solo: si el .npy ya existe se salta. Imprime "PROGRESO i/n".

Seguridad: solo https a signdata.cc.gatech.edu (las redirecciones a otro host se rechazan); solo nombres
.mp4 (nombre simple, sin '/', '\\\\' ni '..'); Content-Type video/* o application/octet-stream; máx. 60 MB;
cada video va a datos_popsign/_videos_tmp/, se abre con OpenCV (>=5 cuadros) y se borra enseguida
(también si falla). Nada de lo descargado se ejecuta.

SINONIMOS: varias señas de PopSign son la misma palabra en inglés; al guardar se unen en una sola etiqueta
(p. ej. mommy -> mom). EXCLUIR: señas que no se usan (artículos, verbos auxiliares, sonidos, palabras
sensibles); el script las rechaza salvo con --incluir-excluidas.
"""
from __future__ import annotations

import argparse
import csv
import http.client
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

HOST = "signdata.cc.gatech.edu"
BASE = f"https://{HOST}/data/popsign_v2_1/game"
SEMILLA = 7
MAX_BYTES = 60 * 1024 * 1024
MIN_CUADROS_VALIDOS = 5
INTENTOS = 4
LADO_MAX = 640  # los videos de teléfono se reducen a 640 px de lado mayor (como la webcam de la app)
SALIDA_DEF = RAIZ / "datos_popsign"
UA = "landmark-research-downloader/1.0"

# varias señas = una etiqueta (se guarda con el nombre de la derecha)
SINONIMOS = {
    "mommy": "mom", "daddy": "dad", "hi": "hello", "teddybear": "teddy", "sofa": "couch",
    "waterhose": "hose", "trash": "garbage", "slidenoun": "slide", "slideverb": "slide",
    "window": "glasswindow", "gopotty": "potty", "gotto": "haveto", "must": "haveto",
    "wantto": "want", "needneedto": "need", "dont": "dont",  # dont se mantiene
}
EXCLUIR = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "of", "to", "baabaa", "yumyum",
           "peekaboo", "nightnight", "givemefive", "uhoh", "penis", "vagina"}

CITA = ("Starner, T., Forbes, S., So, M., et al. PopSign ASL v1.0: An Isolated American Sign Language Dataset "
        "Collected via Smartphones. NeurIPS 2023 Datasets and Benchmarks.")
ATRIBUCION = (
    "PopSign ASL v2.1 - Georgia Institute of Technology (Contextual Computing Group) and the Deaf Professional "
    "Arts Network (DPAN). Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
    "Source: https://signdata.cc.gatech.edu/view/datasets/popsign_v2_1/index.html\n"
    f"Citation (PopSign v1.0 paper, the one the dataset page lists): {CITA}\n"
    "Changes: only MediaPipe Holistic landmarks were extracted from the videos; the videos were deleted.")

_lock = threading.Lock()


# ---------------------------------------------------------------- red
class _SoloMismoHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        p = urllib.parse.urlparse(newurl)
        if p.scheme != "https" or p.hostname != HOST:
            raise urllib.error.URLError(f"redirección rechazada: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SoloMismoHost)


def _url_ok(url: str) -> None:
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" or p.hostname != HOST:
        raise ValueError(f"URL no permitida: {url}")


def _abrir(url: str, timeout: float = 60):
    _url_ok(url)
    return _opener.open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout)


def _con_reintentos(fn, etiqueta: str):
    """Reintenta 429/5xx y cortes de red (hasta INTENTOS, con espera creciente)."""
    ultimo = None
    for i in range(INTENTOS):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            ultimo = e
            if e.code != 429 and e.code < 500:
                raise
            try:
                espera = float(e.headers.get("Retry-After", ""))
            except (TypeError, ValueError):
                espera = 0
            time.sleep(max(espera, 2 ** i * 1.5))
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as e:
            ultimo = e
            time.sleep(2 ** i * 1.5)
    raise RuntimeError(f"{etiqueta}: {ultimo}")


class _Listado(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nombres: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        for k, v in attrs:
            if k == "href" and v:
                n = nombre_mp4_valido(v)
                if n:
                    self.nombres.append(n)


def nombre_mp4_valido(href: str) -> str | None:
    """Devuelve el nombre simple de un .mp4 (el listado trae 'x.mp4/'), o None si no es seguro."""
    h = href.strip().rstrip("/")
    if not h or ".." in h or "/" in h or "\\" in h or ":" in h or "%" in h or "?" in h or "#" in h:
        return None
    if not re.fullmatch(r"[A-Za-z0-9._\-]+\.mp4", h):
        return None
    return h


def listar(split: str, sena: str) -> list[str]:
    if not re.fullmatch(r"[a-z0-9_]+", sena):
        raise ValueError(f"nombre de seña no válido: {sena!r}")
    url = f"{BASE}/{split}/{sena}/"

    def leer():
        with _abrir(url, 60) as r:
            try:
                return r.read().decode("utf-8", "replace")
            except http.client.IncompleteRead as e:
                # el servidor corta siempre los listados largos por el mismo número de bytes:
                # se usa lo recibido al primer intento (los nombres completos son válidos)
                return e.partial.decode("utf-8", "replace")
    try:
        html = _con_reintentos(leer, f"listado {split}/{sena}")
    except RuntimeError as e:
        # el servidor a veces corta el listado largo: se usa lo recibido (los nombres completos son válidos)
        m = re.search(r"IncompleteRead\((\d+)", str(e))
        parcial = _parcial(url)
        if parcial is None:
            raise
        print(f"AVISO: listado incompleto de {split}/{sena} ({len(parcial)} bytes); se usa lo recibido ({e})")
        html = parcial
    p = _Listado()
    p.feed(html)
    return sorted(set(p.nombres))


def _parcial(url: str) -> str | None:
    for _ in range(INTENTOS):
        try:
            with _abrir(url, 60) as r:
                return r.read().decode("utf-8", "replace")
        except http.client.IncompleteRead as e:
            return e.partial.decode("utf-8", "replace")
        except Exception:
            time.sleep(2)
    return None


# ---------------------------------------------------------------- descarga
def descargar(url: str, destino: Path) -> int:
    """Baja a `destino` (dentro de _videos_tmp). Devuelve bytes. Lanza ValueError si no es válido."""
    def una_vez():
        with _abrir(url, 90) as r:
            ct = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not (ct.startswith("video/") or ct == "application/octet-stream"):
                raise ValueError(f"Content-Type no permitido: {ct}")
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > MAX_BYTES:
                raise ValueError(f"archivo demasiado grande: {cl} bytes")
            total = 0
            with open(destino, "wb") as f:
                while True:
                    trozo = r.read(1 << 16)
                    if not trozo:
                        break
                    total += len(trozo)
                    if total > MAX_BYTES:
                        raise ValueError("archivo demasiado grande (>60 MB)")
                    f.write(trozo)
            if cl and cl.isdigit() and total != int(cl):
                raise http.client.IncompleteRead(b"", int(cl) - total)
            return total
    return _con_reintentos(una_vez, url.rsplit("/", 1)[-1])


# ---------------------------------------------------------------- extracción (proceso aparte)
_holistic = None


def _iniciar_worker(complejidad: int):
    global _holistic
    import capture  # importa mediapipe/cv2 dentro del proceso
    _holistic = capture.create_holistic(complejidad)


def extraer(video: str, salida: str) -> dict:
    """Corre en un proceso trabajador: video -> .npy atómico. SIEMPRE borra el video."""
    t0 = time.perf_counter()
    try:
        import cv2
        import numpy as np
        import capture
        import landmarks
        # Cuadro por cuadro (sin guardar los cuadros en memoria: un video 4K largo ocupaba >10 GB)
        _holistic.reset()  # Holistic sigue el movimiento entre cuadros: reiniciar entre videos
        cap = cv2.VideoCapture(video)
        arr = []
        try:
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if len(arr) >= 900:  # >30 s: no es una seña aislada
                    return {"status": "falla: video demasiado largo", "frames": 0, "hands": 0.0, "ext_s": 0.0}
                h, w = fr.shape[:2]
                m = max(h, w)
                if m > LADO_MAX:
                    e = LADO_MAX / m
                    fr = cv2.resize(fr, (round(w * e), round(h * e)), interpolation=cv2.INTER_AREA)
                arr.append(landmarks.results_to_array(capture.process_frame(_holistic, fr)))  # SIN espejar
        finally:
            cap.release()
        if len(arr) < MIN_CUADROS_VALIDOS:
            return {"status": f"falla: solo {len(arr)} cuadros", "frames": len(arr), "hands": 0.0, "ext_s": 0.0}
        seq = np.stack(arr).astype(np.float32)
        manos = float(np.mean([landmarks.hay_mano(f) for f in seq]))
        out = Path(salida)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, seq)
        os.replace(tmp, out)
        return {"status": "ok", "frames": int(seq.shape[0]), "hands": manos, "ext_s": time.perf_counter() - t0}
    except Exception as e:  # noqa: BLE001
        return {"status": f"falla: {type(e).__name__}: {e}"[:200], "frames": 0, "hands": 0.0, "ext_s": 0.0}
    finally:
        try:
            Path(video).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass


# ---------------------------------------------------------------- programa
def etiqueta(sena: str) -> str:
    return SINONIMOS.get(sena, sena)


def escribir_textos(salida: Path) -> None:
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "LEEME.txt").write_text(
        "Landmarks de MediaPipe Holistic extraidos de PopSign ASL v2.1.\n"
        "Solo se guardan landmarks (arrays .npy); los videos se borraron tras la extraccion.\n\n"
        + ATRIBUCION + "\n\nFormato: float32 (T,543,3) = cara 468, mano izq 21, pose 33, mano der 21; NaN = parte no detectada.\n"
        "Carpetas: train/<sena>/ y test/<sena>/ (test = evaluacion, aparte).\n", encoding="utf-8")
    cred = RAIZ / "data" / "CREDITOS.txt"
    cred.parent.mkdir(exist_ok=True)
    previo = cred.read_text(encoding="utf-8") if cred.exists() else ""
    if "PopSign ASL v2.1" not in previo:
        with open(cred, "a", encoding="utf-8") as f:
            if previo and not previo.endswith("\n"):
                f.write("\n")
            f.write(ATRIBUCION + "\n")
    gi = RAIZ / ".gitignore"
    txt = gi.read_text(encoding="utf-8") if gi.exists() else ""
    if "datos_popsign/" not in txt:
        with open(gi, "a", encoding="utf-8") as f:
            f.write(("" if txt.endswith("\n") or not txt else "\n") + "datos_popsign/\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="PopSign 2.1 -> landmarks (borra los videos)")
    ap.add_argument("--senas", default="", help="lista separada por comas (nombres de PopSign)")
    ap.add_argument("--lista", help="archivo con una seña por línea")
    ap.add_argument("--por-sena", type=int, default=0, help="videos de train por seña")
    ap.add_argument("--eval-por-sena", type=int, default=0, help="videos de test por seña (aparte)")
    ap.add_argument("--hilos", type=int, default=3, help="descargas en paralelo (sé amable)")
    ap.add_argument("--trabajadores", type=int, default=4, help="procesos de extracción")
    ap.add_argument("--salida", default=str(SALIDA_DEF))
    ap.add_argument("--complejidad", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--incluir-excluidas", action="store_true")
    a = ap.parse_args()

    senas: list[str] = [s.strip().lower() for s in a.senas.split(",") if s.strip()]
    if a.lista:
        senas += [l.strip().lower() for l in Path(a.lista).read_text(encoding="utf-8").splitlines()
                  if l.strip() and not l.startswith("#")]
    senas = list(dict.fromkeys(senas))
    if not senas or (a.por_sena <= 0 and a.eval_por_sena <= 0):
        ap.error("indica --senas/--lista y --por-sena y/o --eval-por-sena")
    for s in senas:
        if not re.fullmatch(r"[a-z0-9_]+", s):
            ap.error(f"nombre de seña no válido: {s!r}")
    malas = [s for s in senas if (s in EXCLUIR or etiqueta(s) in EXCLUIR)]
    if malas and not a.incluir_excluidas:
        print("Seña(s) excluida(s), se omiten (usa --incluir-excluidas para forzar): " + ", ".join(malas))
        senas = [s for s in senas if s not in malas]
    if not senas:
        return 1

    salida = Path(a.salida).resolve()
    tmp_dir = salida / "_videos_tmp"
    escribir_textos(salida)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for viejo in tmp_dir.iterdir():  # restos de una corrida interrumpida
        if viejo.is_file():
            viejo.unlink()

    # 1) listados y muestras (semilla fija)
    tareas = []  # (sena_origen, etiqueta, split, nombre)
    for s in senas:
        for split, n in (("train", a.por_sena), ("test", a.eval_por_sena)):
            if n <= 0:
                continue
            try:
                nombres = listar(split, s)
            except Exception as e:  # noqa: BLE001
                print(f"AVISO: no se pudo listar {split}/{s}: {e}")
                continue
            if not nombres:
                print(f"AVISO: {split}/{s} no tiene videos (¿nombre correcto?)")
                continue
            random.Random(SEMILLA).shuffle(nombres)
            for nom in nombres[:n]:
                tareas.append((s, etiqueta(s), split, nom))
            time.sleep(0.3)
    total = len(tareas)
    print(f"{total} videos a procesar de {len(senas)} señas")

    csv_path = salida / "descargas.csv"
    nuevo = not csv_path.exists()
    fcsv = open(csv_path, "a", newline="", encoding="utf-8")
    wcsv = csv.writer(fcsv)
    if nuevo:
        wcsv.writerow(["sign", "split", "file", "frames", "hands_ratio", "status", "dl_s", "ext_s", "mb"])
    resumen: dict[str, list[dict]] = {}
    hecho = [0]

    def registrar(et, split, nom, r):
        with _lock:
            hecho[0] += 1
            wcsv.writerow([et, split, nom, r.get("frames", 0), f"{r.get('hands', 0.0):.3f}", r["status"],
                           f"{r.get('dl_s', 0):.2f}", f"{r.get('ext_s', 0):.2f}", f"{r.get('mb', 0):.2f}"])
            fcsv.flush()
            resumen.setdefault(f"{et}|{split}", []).append(r)
            print(f"PROGRESO {hecho[0]}/{total}  {split}/{et}/{nom}  {r['status']}  frames={r.get('frames', 0)} "
                  f"manos={r.get('hands', 0.0):.2f} dl={r.get('dl_s', 0):.1f}s ext={r.get('ext_s', 0):.1f}s "
                  f"{r.get('mb', 0):.1f}MB", flush=True)

    sem = threading.Semaphore(a.trabajadores + a.hilos)  # limita videos en disco a la vez
    t_ini = time.perf_counter()
    # max_tasks_per_child: recicla cada proceso para que MediaPipe no acumule memoria
    with ProcessPoolExecutor(max_workers=a.trabajadores, max_tasks_per_child=40, initializer=_iniciar_worker,
                             initargs=(a.complejidad,)) as pool:

        def uno(t):
            sena, et, split, nom = t
            destino = salida / split / et / (Path(nom).stem + ".npy")
            if destino.exists():
                registrar(et, split, nom, {"status": "ya_existe", "frames": 0, "hands": 0.0})
                return
            sem.acquire()
            vid = tmp_dir / f"{split}__{sena}__{nom}"
            liberado = False
            try:
                url = f"{BASE}/{split}/{sena}/{nom}"
                t0 = time.perf_counter()
                try:
                    nbytes = descargar(url, vid)
                except Exception as e:  # noqa: BLE001
                    vid.unlink(missing_ok=True)
                    registrar(et, split, nom, {"status": f"falla: descarga: {e}"[:200]})
                    return
                dl = time.perf_counter() - t0
                fut = pool.submit(extraer, str(vid), str(destino))

                def fin(f, et=et, split=split, nom=nom, dl=dl, nbytes=nbytes, vid=vid):
                    try:
                        r = f.result()
                    except Exception as e:  # noqa: BLE001
                        r = {"status": f"falla: proceso: {e}"[:200], "frames": 0, "hands": 0.0}
                    r["dl_s"], r["mb"] = dl, nbytes / 1048576
                    vid.unlink(missing_ok=True)  # por si el proceso murió
                    sem.release()
                    registrar(et, split, nom, r)
                fut.add_done_callback(fin)
                liberado = True
            finally:
                if not liberado:
                    vid.unlink(missing_ok=True)
                    sem.release()

        with ThreadPoolExecutor(max_workers=max(1, a.hilos)) as dl_pool:
            list(dl_pool.map(uno, tareas))
        # al salir del `with` de pool se espera a las extracciones pendientes
    fcsv.close()

    # limpieza final y resumen
    for viejo in tmp_dir.iterdir():
        if viejo.is_file():
            viejo.unlink()
    print(f"\nRESUMEN (tiempo total {time.perf_counter() - t_ini:.0f} s)")
    print(f"{'seña':<16}{'split':<7}{'ok':>4}{'fallo':>6}{'ya':>4}{'frames':>9}{'manos':>8}")
    for clave in sorted(resumen):
        et, split = clave.split("|")
        rs = resumen[clave]
        ok = [r for r in rs if r["status"] == "ok"]
        ya = sum(r["status"] == "ya_existe" for r in rs)
        fa = len(rs) - len(ok) - ya
        mf = sum(r["frames"] for r in ok) / len(ok) if ok else 0
        mh = sum(r["hands"] for r in ok) / len(ok) if ok else 0
        print(f"{et:<16}{split:<7}{len(ok):>4}{fa:>6}{ya:>4}{mf:>9.1f}{mh:>8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
