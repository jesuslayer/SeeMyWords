"""Personal layer: the user's own words, recognised from a few examples with no training step.

Each example is turned into a vector by inner layers of the general model. A new segment is compared
(cosine) with every stored example; the closest word wins only if it is close enough, otherwise the
layer says nothing.

Disk (user folder, see datos.py): <id>/meta.json + ejemplo_*.npy (raw segments (T,543,3)) +
vectores-<model>.npz (cache). The raw examples are the word; the cache belongs to ONE model (its id is
the sha256 of the model file + the feature version) and is rebuilt from the examples when the model
changes. A word is never dropped because of a model change. If its examples no longer agree with each
other under the new model, palabras() marks it "dudosa".

The thresholds also belong to the model: config/<language>/personal.json, written by
tools/evaluar_personal.py --calibrar. Without that section (previous configuration) the defaults below apply.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import threading
import unicodedata
from pathlib import Path

try:  # optional (old TFLite model only); if installed it must load before pandas/pyarrow
    import ai_edge_litert.interpreter  # noqa: F401
except ImportError:
    pass

import numpy as np

import features
import landmarks as lm
import lengua
import unificado

RAIZ = Path(__file__).resolve().parent
VERSION_RASGOS = 1   # raise it when the way a vector is built changes in code
MODELO = RAIZ / "modelos_externos" / "kaggle_1er_lugar" / "model.tflite"

UMBRAL_POCAS = 0.75      # similarity needed with up to 5 words
UMBRAL_MUCHAS = 0.85     # similarity needed with 20 words or more (more words = more chances to be wrong)
MARGEN = 0.02            # best word must beat the second one by this much
UMBRAL_TOMA = 0.55       # a take less similar than this to all the others is flagged as odd
CORTE_DUDOSA = 0.55      # a word is «dudosa» when most takes have no sibling at least this similar
CONF_MIN = 0.6           # lowest confidence of an accepted word (raised to the subtitle threshold of the model)
MAX_PALABRA = 80
_CARA_FUERA = np.setdiff1d(np.arange(lm.FACE.start, lm.FACE.stop), features.CARA)
try:
    from datos import FORMATO  # format of a word folder
except ImportError:
    FORMATO = 1

POR_DEFECTO = {"umbral_pocas": UMBRAL_POCAS, "umbral_muchas": UMBRAL_MUCHAS, "margen": MARGEN,
               "umbral_toma": UMBRAL_TOMA, "corte_dudosa": CORTE_DUDOSA}


def umbral(n_palabras: int, ajustes: dict = POR_DEFECTO) -> float:
    """Acceptance threshold for a given number of active words."""
    f = min(max(math.log(max(n_palabras, 1) / 5) / math.log(4), 0.0), 1.0)
    return ajustes["umbral_pocas"] + f * (ajustes["umbral_muchas"] - ajustes["umbral_pocas"])


def carpeta_defecto() -> Path:
    """The user's folder (datos.py). Read on every call: datos may point it elsewhere."""
    try:
        import datos
        return Path(datos.MIS_SENAS)
    except (ImportError, AttributeError):
        return RAIZ / "mis_senas"


def config_activa() -> dict:
    """Config of the active vocabulary (asl if that one cannot be read)."""
    try:
        return lengua.cargar_config()
    except (OSError, ValueError, KeyError):
        return lengua.cargar_config("asl")


def unir(partes: list[np.ndarray]) -> np.ndarray:
    """Each part to unit length, then side by side, so the result has unit length too."""
    return (np.concatenate([p / (np.linalg.norm(p) + 1e-9) for p in partes])
            / np.sqrt(len(partes))).astype(np.float32)


def agrupar(a: np.ndarray, modo: str) -> np.ndarray:
    """Inner layer (T,D) or (D,) -> one flat vector. «media»: mean over time; «tercios»: mean of each third."""
    if modo == "media":
        return a.mean(0)
    if modo == "tercios":
        return np.concatenate([(t if len(t) else a).mean(0) for t in np.array_split(a, 3)])
    return a.ravel()


class Extractor:
    """Segment (T,543,3) -> unit vector (1152,) from the Kaggle winner model (previous configuration)."""

    def __init__(self, modelo: Path | str = MODELO) -> None:
        from ai_edge_litert.interpreter import Interpreter
        # «preserve all tensors» is what lets us read an inner layer of a .tflite file
        self._it = Interpreter(model_path=str(modelo), experimental_preserve_all_tensors=True, num_threads=2)
        self._correr = self._it.get_signature_runner()
        self._capas = [t["index"] for t in self._it.get_tensor_details()
                       if t["name"].endswith("/Mean") and "/global_average_pooling1d" in t["name"]
                       and "eca" not in t["name"]]
        if not self._capas:
            raise ValueError("the model has no pooled layers to read")

    def vector(self, seq: np.ndarray, con_probs: bool = False):
        self._correr(inputs=np.asarray(seq, np.float32))
        return unir([self._it.get_tensor(i).ravel().copy() for i in self._capas])


class ExtractorUnificado:
    """Segment -> unit vector from inner layers of the unified ONNX model (its logits do not change).

    Only the 8 face points that shared takes keep are used, so a word gives the same vectors whether
    its examples are full or stripped. Measured effect on recognition: none to speak of."""

    def __init__(self, modelo: Path | str, partes: list[list[str]]) -> None:
        self.partes = [(str(capa), str(modo)) for capa, modo in partes]
        self._m = unificado.Modelo(modelo, list(dict.fromkeys(c for c, _ in self.partes)))

    def vector(self, seq: np.ndarray) -> np.ndarray:
        seq = np.array(seq, np.float32)  # a copy: the caller's segment is not changed
        seq[:, _CARA_FUERA] = np.nan
        salidas = dict(zip(self._m.capas, self._m.correr(seq)[1:]))
        return unir([agrupar(salidas[capa], modo) for capa, modo in self.partes])


class Perfil:
    """What the layer needs to know about the general model in use: its id, how to build a vector,
    and its thresholds."""

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = cfg if cfg is not None else config_activa()
        m = cfg.get("modelo") or {}
        if m.get("tipo") not in ("unificado", "tflite_kaggle"):
            cfg = lengua.cargar_config("asl")  # own-model vocabularies have no features for this
            m = cfg["modelo"]
        self.ajustes = dict(POR_DEFECTO)
        self.conf_min = max(CONF_MIN, float(cfg.get("umbral", 0.0)))  # an accepted word passes the subtitle threshold
        self.partes: list = []
        if m["tipo"] == "unificado":
            self.modelo = cfg["dir"] / m["archivo"]
            self.esperado = m.get("sha256")
            try:
                d = json.loads((cfg["dir"] / m["personal"]).read_text(encoding="utf-8"))
                self.partes = d["partes"]
                self.ajustes.update({k: float(d[k]) for k in POR_DEFECTO if k in d})
                if d.get("modelo_sha256") != self.esperado:
                    print("Warning: the personal thresholds were calibrated on another model; "
                          "run tools/evaluar_personal.py --calibrar")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Warning: no personal settings for this model ({exc}); your signs are kept but silent")
        else:
            self.modelo = RAIZ / m.get("archivo", MODELO)
            self.esperado = None
        self._id: str | None = None

    def id(self) -> str | None:
        """sha256 of the model file + how vectors are built; None if the file cannot be used."""
        if self._id is None:
            try:
                sha = unificado.sha256(self.modelo)
            except OSError:
                return None
            if self.esperado and sha != self.esperado or self.esperado and not self.partes:
                return None
            self._id = f"{sha}|{VERSION_RASGOS}|{json.dumps(self.partes)}"
        return self._id

    def extractor(self):
        if self.id() is None:
            raise FileNotFoundError(f"the general model is missing or damaged: {self.modelo}")
        return ExtractorUnificado(self.modelo, self.partes) if self.esperado else Extractor(self.modelo)


# ---------- pure helpers (also used by the evaluation tool) ----------
def limpiar_palabra(palabra: str) -> str:
    """Typed word as it will be shown: no control characters, single spaces, not empty, not huge."""
    t = unicodedata.normalize("NFC", str(palabra))
    t = "".join(" " if c.isspace() else c for c in t if c.isspace() or unicodedata.category(c)[0] != "C")
    return " ".join(t.split())[:MAX_PALABRA].strip() or "?"


def crear_id(palabra: str) -> str:
    """Safe folder name: ASCII letters/digits plus a hash of the word, so any alphabet stays unique."""
    ascii_ = unicodedata.normalize("NFKD", palabra).encode("ascii", "ignore").decode().lower()
    base = re.sub(r"[^a-z0-9]+", "-", ascii_).strip("-")[:32].strip("-") or "palabra"
    h = hashlib.sha1(palabra.casefold().encode("utf-8", "replace")).hexdigest()[:8]
    return f"{base}-{h}"


def similitudes(v: np.ndarray, grupos: list[np.ndarray]) -> np.ndarray:
    """Best cosine similarity of v with the examples of each word."""
    return np.array([float((g @ v).max()) for g in grupos])


def elegir(sims: np.ndarray, umbral_: float, margen: float = MARGEN,
           conf_min: float = CONF_MIN) -> tuple[int, float] | None:
    """-> (word index, confidence conf_min..0.99) or None when unsure."""
    if not len(sims):
        return None
    orden = np.argsort(-sims)
    s = float(sims[orden[0]])
    if not s >= umbral_ or (len(sims) > 1 and s - float(sims[orden[1]]) < margen):
        return None
    conf = conf_min + (0.99 - conf_min) * min((s - umbral_) / max(1.0 - umbral_, 1e-6), 1.0)
    return int(orden[0]), float(conf)


def dudosa(v: np.ndarray, corte: float = CORTE_DUDOSA) -> bool:
    """True when fewer than half of the takes look like another take of the same word."""
    return len(v) >= 2 and sum(consistentes(v, corte)) * 2 < len(v)


def consistentes(v: np.ndarray, corte: float = UMBRAL_TOMA) -> list[bool]:
    """v (n,D) unit vectors -> True per take that looks like at least one other take."""
    n = len(v)
    if n < 2:
        return [True] * n
    s = v @ v.T
    np.fill_diagonal(s, -np.inf)
    return [bool(x >= corte) for x in s.max(axis=1)]


def _valida(seq) -> np.ndarray | None:
    """float32 (T,543,3) with at least one hand, or None."""
    try:
        a = np.asarray(seq, np.float32)
    except (TypeError, ValueError):
        return None
    if a.ndim != 3 or a.shape[1:] != (lm.N_PUNTOS, 3) or not len(a):
        return None
    if not (np.isfinite(a[:, lm.LHAND, 0]).any() or np.isfinite(a[:, lm.RHAND, 0]).any()):
        return None
    return a


def _escribir(ruta: Path, datos: bytes) -> None:
    """Atomic write: temporary file in the same folder, then rename."""
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    os.replace(tmp, ruta)


def _npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


class CapaPersonal:
    def __init__(self, carpeta=None, cfg: dict | None = None) -> None:
        self.carpeta = Path(carpeta) if carpeta else carpeta_defecto()
        self._candado = threading.RLock()   # the UI thread edits, the camera thread predicts
        self._cfg = cfg
        self._perfil: Perfil | None = None
        self._ext = None
        self._palabras: dict[str, dict] = {}
        self._cargar()

    # ---------- loading ----------
    def _modelo(self) -> Perfil:
        if self._perfil is None:
            self._perfil = Perfil(self._cfg)
        return self._perfil

    def _extractor(self):
        if self._ext is None:
            self._ext = self._modelo().extractor()
        return self._ext

    def _cache(self, d: Path) -> Path:
        """One cache file per model, so going back to an older model finds its own vectors."""
        clave = hashlib.sha1(str(self._modelo().id()).encode("utf-8")).hexdigest()[:12]
        return d / f"vectores-{clave}.npz"

    def _propia(self, d: Path) -> bool:
        """True if d is a real folder directly inside carpeta (not a link pointing elsewhere)."""
        try:
            return d.is_dir() and d.resolve() == self.carpeta.resolve() / d.name
        except OSError:
            return False

    def _cargar(self) -> None:
        if not self.carpeta.is_dir():
            return
        for d in sorted(self.carpeta.iterdir()):
            if not self._propia(d):
                continue
            try:
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                p = {"palabra": limpiar_palabra(meta["palabra"]), "activa": bool(meta.get("activa", True)),
                     "meta": meta}
                p["archivos"], p["vec"] = self._vectores(d)
                self._palabras[d.name] = p
            except Exception as exc:  # one broken folder must not hide the others
                print(f"Warning: personal word folder «{d.name}» ignored ({exc})")

    def _vectores(self, d: Path) -> tuple[list[str], np.ndarray]:
        """(example files, their vectors) of one folder, reusing the cache of this model.
        If the model cannot be used now, the files are still listed and there are no vectors."""
        archivos = sorted(f.name for f in d.glob("ejemplo_*.npy"))
        mid = self._modelo().id()
        previos: dict[str, np.ndarray] = {}
        try:
            with np.load(self._cache(d), allow_pickle=False) as z:
                if mid is not None and str(z["modelo"]) == mid:  # never vectors of another model
                    previos = dict(zip(z["nombres"].tolist(), z["vec"].astype(np.float32)))
        except Exception:
            pass
        nombres, vec, nuevos, sin_modelo = [], [], False, mid is None
        for n in archivos:
            v = previos.get(n)
            if v is None:
                try:
                    a = _valida(np.load(d / n, allow_pickle=False))
                    if a is None:
                        raise ValueError("not a segment with hands")
                except Exception as exc:
                    print(f"Warning: example {d.name}/{n} ignored ({exc})")
                    continue
                if not sin_modelo:
                    try:
                        v = self._extractor().vector(a)
                        nuevos = True
                    except Exception as exc:
                        print(f"Warning: your signs cannot be read by the model now ({exc}); they are kept")
                        sin_modelo = True
            nombres.append(n)
            if v is not None:
                vec.append(v)
        if len(vec) != len(nombres):  # all or nothing: names and vectors must stay aligned
            return nombres, np.zeros((0, 0), np.float32)
        m = np.stack(vec) if vec else np.zeros((0, 0), np.float32)
        if nuevos:
            self._guardar_vectores(self._cache(d), nombres, m, mid)
        return nombres, m

    @staticmethod
    def _guardar_vectores(ruta: Path, nombres: list[str], vec: np.ndarray, mid: str) -> None:
        b = io.BytesIO()
        np.savez(b, nombres=np.array(nombres), vec=vec, modelo=np.array(mid))
        try:
            _escribir(ruta, b.getvalue())
        except OSError:
            pass  # only a cache

    def _guardar_meta(self, id: str) -> None:
        p = self._palabras[id]
        meta = {"formato": FORMATO, **p["meta"], "palabra": p["palabra"], "activa": p["activa"]}
        _escribir(self.carpeta / id / "meta.json",
                  json.dumps(meta, ensure_ascii=False, indent=1, default=str).encode("utf-8", "replace"))

    # ---------- public ----------
    def palabras(self) -> list[dict]:
        with self._candado:
            corte = self._modelo().ajustes["corte_dudosa"] if self._palabras else CORTE_DUDOSA
            return sorted(({"id": i, "palabra": p["palabra"], "ejemplos": len(p["archivos"]),
                            "activa": p["activa"], "dudosa": dudosa(p["vec"], corte)}
                           for i, p in self._palabras.items()),
                          key=lambda x: x["palabra"].casefold())

    def agregar(self, palabra: str, seqs: list[np.ndarray], meta: dict | None = None) -> str:
        """Save examples of a word (the same word again adds more). Returns its id."""
        validas = [a for a in map(_valida, seqs) if a is not None]
        if not validas:
            raise ValueError("no usable take (each one must be (T,543,3) with a visible hand)")
        texto = limpiar_palabra(palabra)
        with self._candado:
            vectores = [self._extractor().vector(a) for a in validas]  # before touching the disk
            id = next((i for i, p in self._palabras.items() if p["palabra"].casefold() == texto.casefold()), None)
            if id is None:
                base = id = crear_id(texto)
                n = 2
                while (self.carpeta / id).exists():  # an unreadable folder is never overwritten
                    id, n = f"{base}-{n}", n + 1
                (self.carpeta / id).mkdir(parents=True)
                p = {"palabra": texto, "activa": True, "meta": {}, "archivos": [], "vec": np.zeros((0, 0), np.float32)}
            else:
                p = self._palabras[id]
                (self.carpeta / id).mkdir(parents=True, exist_ok=True)
            d = self.carpeta / id
            usados = [int(m.group(1)) for f in d.glob("ejemplo_*.npy") if (m := re.match(r"ejemplo_(\d+)\.npy$", f.name))]
            n = max(usados, default=0)
            for a, v in zip(validas, vectores):
                n += 1
                nombre = f"ejemplo_{n:04d}.npy"
                _escribir(d / nombre, _npy(a))
                p["archivos"] = p["archivos"] + [nombre]
                completo = len(p["vec"]) == len(p["archivos"]) - 1
                p["vec"] = (np.concatenate([p["vec"].reshape(-1, len(v)), v[None]]) if completo
                            else np.zeros((0, 0), np.float32))
            p["meta"] = {**p["meta"], **(meta or {})}
            self._palabras[id] = p
            self._guardar_meta(id)  # written last: a half-made folder is ignored on load
            if len(p["vec"]) != len(p["archivos"]):  # older examples had no vectors: compute all
                p["archivos"], p["vec"] = self._vectores(d)
            else:
                self._guardar_vectores(self._cache(d), p["archivos"], p["vec"], self._modelo().id())
            return id

    def borrar(self, id: str) -> None:
        """Delete that word's own folder. Unknown ids (or paths) do nothing."""
        with self._candado:
            if id not in self._palabras:
                return
            d = self.carpeta / id
            if self._propia(d):
                for f in d.iterdir():
                    if f.is_file():
                        f.unlink()
                try:
                    d.rmdir()
                except OSError:
                    pass  # something we did not create is inside: leave it
            del self._palabras[id]

    def activar(self, id: str, activa: bool) -> None:
        with self._candado:
            if id in self._palabras:
                self._palabras[id]["activa"] = bool(activa)
                self._guardar_meta(id)

    def consistencia(self, seqs) -> list[bool]:
        """True per take if it agrees with the others; takes without a usable hand are False."""
        validas = [_valida(s) for s in seqs]
        buenas = [i for i, a in enumerate(validas) if a is not None]
        res = [False] * len(validas)
        if buenas:
            with self._candado:
                v = np.stack([self._extractor().vector(validas[i]) for i in buenas])
            for i, ok in zip(buenas, consistentes(v, self._modelo().ajustes["umbral_toma"])):
                res[i] = ok
        return res

    def predecir(self, seq: np.ndarray) -> tuple[str, float] | None:
        with self._candado:
            activas = [p for p in self._palabras.values() if p["activa"] and len(p["vec"])]
            a = _valida(seq) if activas else None
            if a is None:
                return None
            sims = similitudes(self._extractor().vector(a), [p["vec"] for p in activas])
            m = self._modelo()
            r = elegir(sims, umbral(len(activas), m.ajustes), m.ajustes["margen"], m.conf_min)
            return None if r is None else (activas[r[0]]["palabra"], r[1])
