"""Reconocedor de señas sueltas (Fase 4).

Carga el modelo indicado en cfg["modelo"] y devuelve las 5 señas más probables para un tramo
de landmarks (T,543,3) de largo variable (NO se remuestrea: acierta más con el largo original).

IMPORTANTE: `ai_edge_litert` se importa aquí arriba y debe importarse ANTES que pandas/pyarrow
en todo proceso; al revés el modelo se cae ("access violation"). Por eso app.py lo importa primero.

Hilo: crear y usar el Reconocedor solo desde el mismo hilo (el del worker).
Tipos: «unificado» (one ONNX for every word and «_nada», see unificado.py; calibrated temperature; the file is
checked against the sha256 in the config), «tflite_kaggle» (250 señas, largo variable; the previous setup, kept
in config/asl/config_anterior.json) y «onnx_propio» (modelo propio de train.py:
segmento -> remuestrea a 30 cuadros -> features.py -> onnxruntime -> softmax; si gana «_nada» no hay palabra).

Ampliación (opcional): con «ampliacion» {archivo, umbral} en el config y el archivo presente, un segundo modelo
(train_ampliacion.py: palabras NUEVAS + «_otra» + «_nada») corre sobre el mismo tramo. Si su mejor clase es una
palabra nueva con prob >= umbral, esa palabra gana (lista top-k del modelo de ampliación); si no, manda el
modelo ganador como siempre. Sin el archivo, o con «Solo mis 10 señas» / senas_activas, todo igual que antes.
Árbitro (opcional): con «ampliacion»: {"arbitro": "arbitro.json"} (archivo de train_arbitro.py, ver arbitro.py) la decisión
ganador / ampliación / nada la toma ese modelo diminuto en vez de las reglas de combinar_ampliacion; sin el archivo, reglas.
"""
from __future__ import annotations

import json
from pathlib import Path

try:  # optional (old TFLite model only); if installed it must load before pandas/pyarrow
    import ai_edge_litert.interpreter  # noqa: F401
except ImportError:
    pass

import numpy as np

import arbitro
import features
import landmarks
import unificado

RAIZ = Path(__file__).resolve().parent
OTRA, NADA = "_otra", "_nada"
UMBRAL_AMPLIACION = 0.6


def combinar_ampliacion(base: list[tuple[str, float]], p_ext: np.ndarray, clases: list[str], umbral: float,
                        k: int = 5, umbral_nada: float | None = None, ganador_seguro: float | None = None,
                        superar: float = 0.9) -> list[tuple[str, float]]:
    """Regla de combinación (la usa Reconocedor y tools/evaluar_ampliacion.py).
    p_ext = probabilidades (softmax) del modelo de ampliación sobre `clases`; base = top-k del modelo ganador.
    - Mejor clase = palabra nueva con prob >= umbral -> lista de palabras nuevas del modelo de ampliación
      (probabilidades tal cual: no se inflan, así el umbral del subtítulo sigue filtrando por confianza real).
    - Mejor clase = «_nada» con prob >= umbral_nada (si se configura) -> [] (no hay palabra).
    - Guardia (opcional): si el ganador está muy seguro (prob >= ganador_seguro), una palabra nueva solo lo
      reemplaza con prob >= `superar` (evita que una seña conocida bien reconocida se convierta en palabra nueva).
    - Si no, `base` sin cambios."""
    top = int(np.argmax(p_ext))
    if clases[top] == NADA:
        return [] if (umbral_nada is not None and p_ext[top] >= umbral_nada) else base
    if clases[top] == OTRA or p_ext[top] < umbral:
        return base
    if ganador_seguro is not None and base and base[0][1] >= ganador_seguro and p_ext[top] < superar:
        return base
    nuevas = [i for i, c in enumerate(clases) if c not in (OTRA, NADA)]
    orden = sorted(nuevas, key=lambda i: -p_ext[i])[:k]
    return [(clases[i], float(p_ext[i])) for i in orden if p_ext[i] > 0]


class ModeloNoEncontrado(FileNotFoundError):
    """Falta el archivo del modelo; el mensaje está en español y dice dónde debe estar."""


def archivos_faltantes(cfg: dict) -> list[Path]:
    """Archivos del modelo que no existen todavía (vacío = listo)."""
    m = cfg.get("modelo") or {}
    if m.get("tipo") == "unificado":
        rutas = [cfg["dir"] / m["archivo"], cfg["dir"] / m["datos"]]
    elif m.get("tipo") == "onnx_propio":
        rutas = [cfg["dir"] / m["archivo"]]
    else:
        rutas = [RAIZ / m[k] for k in ("archivo", "mapa") if k in m]
    return [r for r in rutas if not r.is_file()]


class Reconocedor:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        m = cfg.get("modelo") or {}
        self.tipo = m.get("tipo", "")
        self.nombres: dict[int, str] = {}
        self._correr = None
        self._amp = None
        self.amp_clases: list[str] = []
        self.amp_umbral = UMBRAL_AMPLIACION
        self.amp_umbral_nada: float | None = None
        self.amp_ganador_seguro: float | None = None
        self.amp_superar = 0.9
        self._arb = None
        self.personal = None  # optional personal.CapaPersonal (the user's own words)
        self._cargar(m)
        act = cfg.get("senas_activas", "todas")
        self.solo: set[str] | None = None if act == "todas" else set(act)
        if self.tipo == "tflite_kaggle":
            self._cargar_ampliacion()

    @property
    def ampliacion_activa(self) -> bool:
        return self._amp is not None

    def _cargar_ampliacion(self) -> None:
        """Carga el modelo de ampliación si el config lo pide y el archivo existe (si no, se ignora en silencio)."""
        a = self.cfg.get("ampliacion")
        if not a:
            return
        ruta = Path(a.get("archivo", "ampliacion.onnx"))
        ruta = ruta if ruta.is_absolute() else self.cfg["dir"] / ruta
        if not ruta.is_file():
            return
        try:
            import onnxruntime as ort  # después de ai_edge_litert (arriba)
            op = ort.SessionOptions()
            op.intra_op_num_threads = 2
            ses = ort.InferenceSession(str(ruta), op, providers=["CPUExecutionProvider"])
            clases = json.loads(ses.get_modelmeta().custom_metadata_map["clases"])
            if OTRA not in clases or NADA not in clases:
                raise ValueError("faltan «_otra»/«_nada» en las clases")
        except Exception as exc:  # modelo dañado o viejo: se sigue sin él
            print(f"Aviso: no se pudo cargar la ampliación ({exc}); se usa solo el modelo de 250 señas.")
            return
        self._amp, self.amp_clases = ses, clases
        self._amp_entrada = ses.get_inputs()[0].name
        self.amp_umbral = float(a.get("umbral", UMBRAL_AMPLIACION))
        self.amp_umbral_nada = a.get("umbral_nada")
        self.amp_ganador_seguro = a.get("ganador_seguro")
        self.amp_superar = float(a.get("superar", 0.9))
        self._cargar_arbitro(a.get("arbitro"), clases)

    def _cargar_arbitro(self, nombre, clases: list[str]) -> None:
        """Árbitro aprendido (opcional): si falta o no encaja con la ampliación se siguen usando las reglas."""
        if not nombre:
            return
        ruta = Path(nombre)
        ruta = ruta if ruta.is_absolute() else self.cfg["dir"] / ruta
        if not ruta.is_file():
            return
        try:
            arb = arbitro.Arbitro.cargar(ruta)
            if arb.clases_ext is not None and arb.clases_ext != clases:
                raise ValueError("se entrenó con otras clases de ampliación")
            self._arb = arb
        except Exception as exc:
            print(f"Aviso: no se pudo cargar el árbitro ({exc}); se usan las reglas.")

    @property
    def arbitro_activo(self) -> bool:
        return self._arb is not None

    def combinar(self, base: list[tuple[str, float]], p_ext: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        return combinar_ampliacion(base, p_ext, self.amp_clases, self.amp_umbral, k, self.amp_umbral_nada,
                                   self.amp_ganador_seguro, self.amp_superar)

    def probs_ampliacion(self, seq: np.ndarray) -> np.ndarray:
        """Probabilidades (softmax) del modelo de ampliación sobre `amp_clases` (requiere ampliacion_activa)."""
        x = features.extraer(seq, features.LARGO)[None]
        lg = np.asarray(self._amp.run(None, {self._amp_entrada: x})[0][0], np.float64)
        e = np.exp(lg - lg.max())
        return e / e.sum()

    def _cargar(self, m: dict) -> None:
        if self.tipo == "unificado":
            self._cargar_unificado(m)
        elif self.tipo == "tflite_kaggle":
            modelo, mapa = RAIZ / m["archivo"], RAIZ / m["mapa"]
            for f in (modelo, mapa):
                if not f.is_file():
                    raise ModeloNoEncontrado(
                        f"Falta el archivo del modelo:\n{f}\n\nDebe estar en la carpeta "
                        f"«{modelo.parent.relative_to(RAIZ)}» del proyecto.")
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as exc:
                raise ModeloNoEncontrado("Este modelo necesita ai-edge-litert (ver requirements.txt).") from exc
            with open(mapa, encoding="utf-8") as fh:
                self.nombres = {int(v): k for k, v in json.load(fh).items()}
            self._correr = Interpreter(model_path=str(modelo)).get_signature_runner()
        elif self.tipo == "onnx_propio":
            modelo = self.cfg["dir"] / m["archivo"]   # (una ruta absoluta también sirve)
            if not modelo.is_file():
                raise ModeloNoEncontrado(
                    "Primero graba tus señas y entrena el modelo de este vocabulario:\n"
                    "1. «Grabar señas» (unas 25 veces cada una, y también «Nada»).\n"
                    f"2. Ejecuta: .venv\\Scripts\\python.exe train.py --lengua {self.cfg['dir'].name}\n\n"
                    f"Todavía falta el archivo:\n{modelo}")
            import onnxruntime as ort  # después de ai_edge_litert (arriba)
            op = ort.SessionOptions()
            op.intra_op_num_threads = 2
            self._ort = ort.InferenceSession(str(modelo), op, providers=["CPUExecutionProvider"])
            self.nombres = dict(enumerate(self.cfg["clases"]))
            guardadas = self._ort.get_modelmeta().custom_metadata_map.get("clases")
            if guardadas and json.loads(guardadas) != self.cfg["clases"]:
                raise ValueError("El modelo se entrenó con otras clases que el config actual; vuelve a entrenar.")
            self._entrada = self._ort.get_inputs()[0].name
            self._largo = int(self.cfg.get("sequence_length", features.LARGO))
            self._correr = self._correr_onnx
        else:
            raise ValueError(f"Tipo de modelo desconocido: «{self.tipo}». "
                             "Existen «unificado», «tflite_kaggle» y «onnx_propio».")

    def _cargar_unificado(self, m: dict) -> None:
        modelo, datos = self.cfg["dir"] / m["archivo"], self.cfg["dir"] / m["datos"]
        for f in (modelo, datos):
            if not f.is_file():
                raise ModeloNoEncontrado(f"Falta el archivo del modelo:\n{f}")
        if unificado.sha256(modelo) != m["sha256"]:
            raise ModeloNoEncontrado(f"El archivo del modelo está dañado o no es la versión esperada. "
                                     f"Vuelve a descargarlo:\n{modelo}")
        try:
            d = json.loads(datos.read_text(encoding="utf-8"))
            self.nombres = dict(enumerate(d["classes"]))
            self.temperatura = float(d["temperature"])
            self._modelo = unificado.Modelo(modelo)
        except Exception as exc:
            raise ModeloNoEncontrado(f"No se pudo cargar el modelo:\n{modelo}\n{exc}") from exc
        self._correr = self._modelo.logits

    def _correr_onnx(self, seq: np.ndarray) -> np.ndarray:
        x = features.extraer(seq, self._largo)[None]
        return self._ort.run(None, {self._entrada: x})[0][0]

    def predecir(self, seq: np.ndarray, solo: set[str] | None = None,
                 k: int = 5) -> list[tuple[str, float]]:
        """Like _predecir_modelos, with the user's own word first when the personal layer is sure."""
        lista = self._predecir_modelos(seq, solo, k)
        if self.personal is None:
            return lista
        try:
            propia = self.personal.predecir(np.asarray(seq, np.float32))
        except Exception as exc:  # the personal layer must never stop the subtitles
            print(f"Warning: personal layer failed ({exc})")
            return lista
        if not propia:
            return lista
        return [propia] + [x for x in lista if x[0].casefold() != propia[0].casefold()][:k - 1]

    def _predecir_modelos(self, seq: np.ndarray, solo: set[str] | None,
                          k: int) -> list[tuple[str, float]]:
        """seq (T,543,3) -> las k mejores [(seña, probabilidad)].
        `solo`: conjunto de señas permitidas (si None se usa cfg["senas_activas"]);
        las probabilidades se renormalizan entre las permitidas."""
        seq = np.asarray(seq, np.float32)
        if self._amp is not None and solo is None and self.solo is None:
            if self._arb is not None:
                base, p_win = self._predecir_base(seq, solo, k, con_probs=True)
                return arbitro.combinar_con_arbitro(self._arb, base, p_win, self.probs_ampliacion(seq),
                                                    self.amp_clases, len(seq), arbitro.ratio_manos(seq), k)
            return self.combinar(self._predecir_base(seq, solo, k), self.probs_ampliacion(seq), k)
        return self._predecir_base(seq, solo, k)

    def _predecir_base(self, seq: np.ndarray, solo: set[str] | None, k: int, con_probs: bool = False):
        if self.tipo == "unificado":
            logits = np.asarray(self._correr(seq), np.float64).ravel() / self.temperatura
        elif self.tipo == "onnx_propio":
            logits = np.asarray(self._correr(seq), np.float64).ravel()
        else:
            logits = np.asarray(self._correr(inputs=seq)["outputs"], np.float64).ravel()
        permitidas = solo if solo is not None else self.solo
        reposo = self.cfg.get("idle_class") if self.tipo in ("onnx_propio", "unificado") else None
        if permitidas:
            mascara = np.array([self.nombres.get(i) in permitidas or self.nombres.get(i) == reposo
                                for i in range(len(logits))])
            if mascara.any():
                logits = np.where(mascara, logits, -np.inf)
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        if reposo is not None:
            if self.nombres[int(np.argmax(p))] == reposo:
                return ([], p) if con_probs else []  # «nada»: no hay palabra
            p = np.where([self.nombres[i] == reposo for i in range(len(p))], 0.0, p)
        orden = np.argsort(-p)[:k]
        lista = [(self.nombres[int(i)], float(p[i])) for i in orden if p[i] > 0]
        return (lista, p) if con_probs else lista
