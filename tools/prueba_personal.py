"""Tests of the personal layer and its hook (no camera, temporary folders only).

Run:  python tools/prueba_personal.py
Includes the update test: words taught with the previous model must still work with the current one.
Uses lab clips (read only) for the recognition checks; without them those checks are skipped.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["SEEMYWORDS_DATA"] = tempfile.mkdtemp(prefix="seemywords_test_")  # never the user's real words
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import personal  # noqa: E402  (imports ai_edge_litert first)

import numpy as np  # noqa: E402

import datos  # noqa: E402
import lengua  # noqa: E402
import reconocedor  # noqa: E402

LAB = RAIZ.parent / "senas-subtitulos" / "datos_popsign" / "train"
fallos: list[str] = []


def ver(ok, nombre: str) -> None:
    print(("ok   " if ok else "FAIL ") + nombre)
    if not ok:
        fallos.append(nombre)


def clips() -> list[list[np.ndarray]]:
    """Two words of one signer, 5 clips each (empty if there is no lab data)."""
    res = []
    for d in sorted(LAB.iterdir()) if LAB.is_dir() else []:
        fs = [f for f in sorted(d.glob("63a1-*.npy")) if ".tmp" not in f.name]
        if len(fs) >= 5:
            res.append([np.load(f, allow_pickle=False) for f in fs[:5]])
        if len(res) == 2:
            break
    return res


def falsa(semilla: int) -> np.ndarray:
    return np.random.default_rng(semilla).random((25, 543, 3)).astype(np.float32)


def config(nombre: str) -> dict:
    cfg = json.loads((RAIZ / "config" / "asl" / f"{nombre}.json").read_text(encoding="utf-8"))
    cfg.update(dir=RAIZ / "config" / "asl", clases=list(cfg["signs"]) + [cfg["idle_class"]])
    return cfg


def huellas(carpeta: Path) -> dict:
    return {f.relative_to(carpeta).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(carpeta.rglob("ejemplo_*.npy"))}


def clips_firmante(firmante: str, n_palabras: int = 5, altas: int = 5) -> dict[str, list[np.ndarray]]:
    """{word: clips} of one signer: words with enough clips to enrol `altas` and test the rest."""
    res = {}
    for d in sorted(LAB.iterdir()) if LAB.is_dir() else []:
        fs = [f for f in sorted(d.glob(f"{firmante}-*.npy")) if ".tmp" not in f.name]
        if len(fs) >= altas + 3:
            res[d.name] = [np.load(f, allow_pickle=False).astype(np.float32) for f in fs[:altas + 6]]
        if len(res) == n_palabras:
            break
    return res


def reconocidas(capa, datos_: dict, altas: int = 5) -> tuple[int, int, int]:
    """-> (held-out clips answered right, answered with another word, total)."""
    bien = mal = total = 0
    for w, cs in datos_.items():
        for c in cs[altas:]:
            r = capa.predecir(c)
            total += 1
            bien += r is not None and r[0] == w
            mal += r is not None and r[0] != w
    return bien, mal, total


def actualizacion(base: Path) -> None:
    """Teach with the previous model, switch to the current one and back again."""
    if not (RAIZ / "config" / "asl" / "config_anterior.json").is_file():
        print("skipped: update test (the previous model is not in this repository)")
        return
    viejo, nuevo = config("config_anterior"), config("config")
    if reconocedor.archivos_faltantes(viejo):
        print("skipped: update test (the previous model's files are not here)")
        return
    totales = collections.Counter()
    for firmante in ("3a6e", "51f5", "163a", "fc15"):  # signers never used to choose anything
        datos_ = clips_firmante(firmante)
        if len(datos_) < 3:
            print("skipped: update test (no lab clips)")
            return
        carpeta = base / f"update_{firmante}"
        capa = personal.CapaPersonal(carpeta, viejo)
        ids = {w: capa.agregar(w, cs[:5]) for w, cs in datos_.items()}
        antes = reconocidas(capa, datos_)
        crudos = huellas(carpeta)
        capa = personal.CapaPersonal(carpeta, nuevo)          # the app was updated
        despues = reconocidas(capa, datos_)
        ver({p["id"] for p in capa.palabras()} == set(ids.values()) and all(p["ejemplos"] == 5 for p in capa.palabras()),
            f"{firmante}: every word and example is still there after the update")
        vuelta = personal.CapaPersonal(carpeta, viejo)        # and rolled back
        ver(reconocidas(vuelta, datos_) == antes, f"{firmante}: going back gives the same results as before")
        ver(huellas(carpeta) == crudos, f"{firmante}: the raw examples were not touched")
        ver(all(len(list((carpeta / i).glob("vectores-*.npz"))) == 2 for i in ids.values()),
            f"{firmante}: one vector cache per model")
        dudosas = sum(p["dudosa"] for p in capa.palabras())
        print(f"     {firmante}: before {antes[0]}/{antes[2]} right, {antes[1]} other word | after "
              f"{despues[0]}/{despues[2]} right, {despues[1]} other word | dudosa {dudosas}")
        for k, v in zip(("a", "am", "d", "dm", "n", "dud"), (antes[0], antes[1], despues[0], despues[1], antes[2], dudosas)):
            totales[k] += v
    n = totales["n"]
    print(f"     TOTAL recall of the user's words: before {100 * totales['a'] / n:.1f}% -> after "
          f"{100 * totales['d'] / n:.1f}% (other word {100 * totales['am'] / n:.1f}% -> {100 * totales['dm'] / n:.1f}%),"
          f" n={n}, dudosa {totales['dud']}")
    ver(totales["d"] >= 0.8 * totales["a"], "after the update the words still work (at least 80 % of before)")


def cambios_de_modelo(base: Path, a: list, b: list) -> None:
    """Model missing or wrong, and foreign caches."""
    nuevo = config("config")
    carpeta = base / "modelos"
    capa = personal.CapaPersonal(carpeta, nuevo)
    uno = capa.agregar("uno", a[:3])
    sims = capa.predecir(a[0])
    roto = copy.deepcopy(nuevo)
    roto["modelo"]["sha256"] = "0" * 64
    sin = personal.CapaPersonal(carpeta, roto)
    ver(sin.palabras() == [{"id": uno, "palabra": "uno", "ejemplos": 3, "activa": True, "dudosa": False}]
        and sin.predecir(a[0]) is None, "model unusable: the word is kept, stale vectors are not used")
    (cache,) = (carpeta / uno).glob("vectores-*.npz")
    with np.load(cache, allow_pickle=False) as z:
        nombres, vec = z["nombres"], z["vec"]
    np.savez(cache, nombres=nombres, vec=-vec, modelo=np.array("another model"))
    np.savez(carpeta / uno / "vectores.npz", nombres=nombres, vec=-vec)  # cache of an older app
    otra = personal.CapaPersonal(carpeta, nuevo)
    with np.load(cache, allow_pickle=False) as z:
        ver(otra.predecir(a[0]) == sims and np.allclose(z["vec"], vec, atol=1e-6),
            "a cache of another model is ignored and rebuilt from the raw examples")

    mezcla = personal.CapaPersonal(base / "mezcla", nuevo)
    varios = [np.load(cs[0], allow_pickle=False) for d in sorted(LAB.iterdir())[::12]
              if (cs := sorted(d.glob("63a1-*.npy")))][:5]  # five different signs
    mezcla.agregar("mezcla", varios)
    mezcla.agregar("clara", a[:5])
    estado = {p["palabra"]: p["dudosa"] for p in mezcla.palabras()}
    ver(estado == {"mezcla": True, "clara": False}, "takes of five different signs are «dudosa», real ones are not")


def main() -> int:
    datos_ = clips()
    real = len(datos_) == 2
    a, b = datos_ if real else ([falsa(i) for i in range(5)], [falsa(i) for i in range(5, 10)])
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        carpeta = base / "mis_senas"
        (base / "centinela.txt").write_text("keep", encoding="utf-8")
        capa = personal.CapaPersonal(carpeta)
        ver(capa.palabras() == [] and capa.predecir(a[0]) is None and capa._ext is None,
            "empty layer: no words, predicts nothing, model not loaded")
        ver(personal.carpeta_defecto() == datos.MIS_SENAS == Path(os.environ["SEEMYWORDS_DATA"]).resolve() / "mis_senas",
            "default folder is the user's folder")

        # odd words become safe, unique folders
        raros = ["../../evil", "..\\..\\evil", "C:\\x", "CON", "", "   ", "ñandú", "手話", "مرحبا", "x" * 5000,
                 "a\x00b", "nul.txt", "\ud800"]
        ids = [capa.agregar(w, [a[0]]) for w in raros]
        dentro = all((carpeta / i).resolve().parent == carpeta.resolve() for i in ids)
        ver(dentro and all(len(i) <= 48 and i.isascii() for i in ids), "ids are short ASCII folders inside carpeta")
        ver(sorted(p.name for p in base.iterdir()) == ["centinela.txt", "mis_senas"], "nothing written outside")
        ver(ids[4] == ids[5], "empty and blank words are the same word")
        ver(any(p["palabra"] == "手話" for p in personal.CapaPersonal(carpeta).palabras()), "Unicode survives reload")
        for i in set(ids):
            capa.borrar(i)
        for malo in ("..", "../centinela.txt", str(base), "", "no-existe"):
            capa.borrar(malo)
        ver((base / "centinela.txt").is_file() and capa.palabras() == [] and not list(carpeta.iterdir()),
            "delete removes only the word's own folder")

        uno = capa.agregar("Mi Palabra", a[:2], {"lengua": "asl"})
        dos = capa.agregar("mi palabra", [a[2]])
        ver(uno == dos and capa.palabras() == [{"id": uno, "palabra": "Mi Palabra", "ejemplos": 3, "activa": True,
                                                   "dudosa": False}],
            "same word again adds examples")
        meta = json.loads((carpeta / uno / "meta.json").read_text(encoding="utf-8"))
        ver(meta["lengua"] == "asl" and meta["palabra"] == "Mi Palabra", "meta saved")
        guardado = np.load(carpeta / uno / "ejemplo_0001.npy", allow_pickle=False)
        ver(np.array_equal(guardado, a[0].astype(np.float32), equal_nan=True), "raw segment saved unchanged")
        ver(not list(carpeta.rglob("*.tmp")), "no temporary files left")
        try:
            capa.agregar("nada", [np.full((10, 543, 3), np.nan), np.zeros((3, 3))])
            ver(False, "takes without hands are rejected")
        except ValueError:
            ver(len(capa.palabras()) == 1, "takes without hands are rejected")

        r = capa.predecir(a[0])
        ver(r is not None and r[0] == "Mi Palabra" and 0.6 <= r[1] <= 1, "an enrolled example is recognised")
        capa.activar(uno, False)
        ver(capa.predecir(a[0]) is None and personal.CapaPersonal(carpeta).palabras()[0]["activa"] is False,
            "inactive word is silent and stays inactive after reload")
        capa.activar(uno, True)

        # one broken folder or file must not break the rest
        otro = capa.agregar("otra", b[:3])
        (carpeta / "roto").mkdir()
        (carpeta / "roto" / "meta.json").write_text("{not json", encoding="utf-8")
        (carpeta / uno / "ejemplo_0099.npy").write_bytes(b"garbage")
        np.save(carpeta / uno / "ejemplo_0098.npy", np.array([{"pickle": 1}], dtype=object), allow_pickle=True)
        for f in (carpeta / uno).glob("vectores-*.npz"):
            f.write_bytes(b"garbage")
        nueva = personal.CapaPersonal(carpeta)
        ver({p["id"]: p["ejemplos"] for p in nueva.palabras()} == {uno: 3, otro: 3},
            "broken folder, bad and pickled files are skipped")

        if real:
            r1, r2 = nueva.predecir(a[1]), nueva.predecir(b[1])
            ver(r1 is not None and r1[0] == "Mi Palabra" and r2 is not None and r2[0] == "otra",
                "two words are told apart")
            ver(nueva.consistencia(a[:4]) == [True] * 4, "consistent takes pass")
            ver(nueva.consistencia(a[:4] + [b[0]]) == [True] * 4 + [False], "the odd take is flagged")
        ver(nueva.consistencia([]) == [] and nueva.consistencia([a[0]]) == [True], "consistency edge cases")

        # hook in Reconocedor
        cfg = lengua.cargar_config("asl")
        rec = reconocedor.Reconocedor(cfg)
        ver(rec.personal is None, "Reconocedor.personal is None by default")
        pruebas = [a[3], b[3], falsa(1)]
        antes = [rec.predecir(s) for s in pruebas]
        ver(antes == [rec._predecir_modelos(s, None, 5) for s in pruebas], "personal None: same output as the models")
        rec.personal = personal.CapaPersonal(base / "vacia")
        ver([rec.predecir(s) for s in pruebas] == antes, "empty layer: identical output")
        rec.personal = nueva
        sale = rec.predecir(a[0])
        ver(sale[0] == nueva.predecir(a[0]) and len(sale) <= 5 and sale[1:] == rec._predecir_modelos(a[0], None, 5)[:4],
            "personal word goes first, usual list follows")

        class Fija:
            def predecir(self, seq):
                return antes[0][0][0].upper(), 0.9

        rec.personal = Fija()
        sale = rec.predecir(a[3])
        ver(sum(x[0].casefold() == sale[0][0].casefold() for x in sale) == 1,
            "a word the model also knows: the user's version first, once")

        class Rota:
            def predecir(self, seq):
                raise RuntimeError("boom")

        rec.personal = Rota()
        ver(rec.predecir(a[3]) == antes[0], "a failing layer does not stop recognition")
        for idioma in (None, "es", "en", "ambos"):
            ver(lengua.etiqueta(cfg, "Mi Ñandú", idioma) == "Mi Ñandú", f"label shown as typed ({idioma})")
        if real:
            r = nueva.predecir(a[1])
            ver(r is not None and r[1] >= cfg["umbral"], "an accepted word passes the default subtitle threshold")
            cambios_de_modelo(base, a, b)
            actualizacion(base)

    if not real:
        print("skipped: recognition checks (no lab clips)")
    print(f"\n{'all passed' if not fallos else f'{len(fallos)} FAILED'}")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
