"""Prueba de la Fase 5 y extras SIN cámara: .srt, video con marcas de tiempo irregulares, archivo de OBS,
i18n, ajustes.json, modo prueba con usuario y apariencia del subtítulo.
Uso:  .venv\\Scripts\\python.exe tools\\prueba_fase5.py
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ajustes  # noqa: E402
import exportar  # noqa: E402
import i18n  # noqa: E402
import lengua  # noqa: E402
import prueba_usuario  # noqa: E402
import subtitulos  # noqa: E402

RE_TIEMPO = re.compile(r"^(\d\d):(\d\d):(\d\d),(\d\d\d)$")


def a_seg(s: str) -> float:
    h, m, sg, ms = map(int, RE_TIEMPO.match(s).groups())
    return h * 3600 + m * 60 + sg + ms / 1000


def leer_srt(texto: str) -> list[tuple[int, float, float, str]]:
    out = []
    for bloque in texto.strip().split("\n\n"):
        lin = bloque.split("\n")
        ini, fin = lin[1].split(" --> ")
        out.append((int(lin[0]), a_seg(ini), a_seg(fin), "\n".join(lin[2:])))
    return out


def prueba_srt(tmp: Path) -> None:
    cfg = lengua.cargar_config()
    assert exportar.tiempo_srt(0) == "00:00:00,000"
    assert exportar.tiempo_srt(3661.5) == "01:01:01,500"
    assert exportar.tiempo_srt(59.9996) == "00:01:00,000"
    # modo palabra por cue (eventos del gestor)
    ev = [(1.0, 1.4, "hello", 0.9), (3.0, 3.9, "yes", 0.8), (3.5, 4.2, "thankyou", 0.7)]
    srt = exportar.eventos_a_srt(ev, cfg, "es", t0=0.5)
    c = leer_srt(srt)
    assert [x[3] for x in c] == ["Hola", "Sí", "Gracias"], c
    assert [x[0] for x in c] == [1, 2, 3]
    assert abs(c[0][1] - 0.5) < 1e-3 and abs(c[0][2] - 1.3) < 1e-3, c[0]   # dur. mínima 0.8
    assert all(RE_TIEMPO.match(t) for t in re.findall(r"\d\d:\d\d:\d\d,\d\d\d", srt))
    assert all(a[1] <= a[2] and a[2] <= b[1] + 1e-9 for a, b in zip(c, c[1:])), "solapes u orden"
    assert "hello" in exportar.eventos_a_srt(ev, cfg, "en").lower()
    # modo línea en pantalla: cada cambio de línea = cue nuevo, termina al cambiar o borrarse
    reg = exportar.RegistroLineas(t0=10.0)
    for t, txt in ((10.0, ""), (11.0, "Hola"), (11.5, "Hola"), (12.0, "Hola · Sí"), (15.0, ""),
                   (16.0, "Gracias")):
        reg.actualizar(t, txt)
    cues = reg.terminar(18.0)
    assert cues == [(1.0, 2.0, "Hola"), (2.0, 5.0, "Hola · Sí"), (6.0, 8.0, "Gracias")], cues
    ruta = tmp / "x.srt"
    exportar.guardar_srt(ruta, exportar.cues_a_srt(cues))
    assert ruta.read_bytes().startswith(b"\xef\xbb\xbf"), "falta BOM"
    c2 = leer_srt(ruta.read_text(encoding="utf-8-sig"))
    assert [(a, b, t) for _, a, b, t in c2] == cues
    # tildes y ñ sobreviven
    exportar.guardar_srt(ruta, exportar.cues_a_srt([(0, 1, "Adiós · Mamá · Año")]))
    assert "Adiós · Mamá · Año" in ruta.read_text(encoding="utf-8-sig")
    print("  .srt OK (dos modos, formato HH:MM:SS,mmm, orden, BOM, tildes)")


def prueba_video(tmp: Path) -> None:
    ses = exportar.Sesion(tmp)
    ses.iniciar(100.0, datetime(2026, 12, 16, 10, 30, 0))
    assert ses.ruta_mp4.name == "sesion_20261216_103000.mp4"
    rng = np.random.default_rng(3)
    # 90 cuadros en 2.95 s con tiempos irregulares (0 .. 2.95)
    ts = np.sort(np.concatenate([[0.0], rng.uniform(0.0, 2.95, 88), [2.95]]))
    for k, t in enumerate(ts):
        img = np.full((240, 320, 3), k * 2 % 256, np.uint8)
        cv2.putText(img, str(k), (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        ses.cuadro(100.0 + float(t), img, "Hola" if 1.0 <= t < 2.0 else "")
    res = ses.detener(100.0 + 2.95)
    assert res and res[0].is_file() and res[1].is_file() and not ses.error, ses.error
    cap = cv2.VideoCapture(str(res[0]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    leidos = 0
    while cap.read()[0]:
        leidos += 1
    cap.release()
    dur = leidos / fps
    print(f"  video: {leidos} cuadros leídos (cabecera {n}), {fps:.1f} fps, duración {dur:.3f} s (esperado 2.95)")
    assert 88 <= leidos <= 91 and abs(fps - 30) < 0.01 and abs(dur - 2.95) < 0.1
    cues = leer_srt(res[1].read_text(encoding="utf-8-sig"))
    assert len(cues) == 1 and cues[0][3] == "Hola" and 0.95 < cues[0][1] < 1.1 and 1.9 < cues[0][2] < 2.1, cues
    # cola llena: nunca bloquea y la duración sigue bien (se omiten cuadros)
    ses2 = exportar.Sesion(tmp / "b")
    ses2.iniciar(0.0, datetime(2026, 12, 16, 10, 31, 0))
    import time
    t0 = time.perf_counter()
    for k in range(400):
        ses2.cuadro(k / 100, np.zeros((480, 640, 3), np.uint8), "")
    assert time.perf_counter() - t0 < 5, "la cámara se bloqueó"
    r2 = ses2.detener(4.0)
    cap = cv2.VideoCapture(str(r2[0]))
    n2 = 0
    while cap.read()[0]:
        n2 += 1
    cap.release()
    print(f"  cola acotada: 400 cuadros enviados en {time.perf_counter() - t0:.2f} s, "
          f"omitidos {ses2.omitidos}, video {n2} cuadros (~{n2 / 30:.2f} s de 4.00)")
    assert abs(n2 / 30 - 4.0) < 0.15
    print("  video OK")


def prueba_obs(tmp: Path) -> None:
    ruta = tmp / "obs_subtitulo.txt"
    w = exportar.EscritorTexto(ruta)
    assert w.escribir("Adiós · Mamá") is True and w.escribir("Adiós · Mamá") is False
    assert ruta.read_bytes() == "Adiós · Mamá".encode("utf-8")
    assert w.escribir("Hola") and ruta.read_text(encoding="utf-8") == "Hola"
    w.limpiar()
    assert ruta.read_text(encoding="utf-8") == "" and not list(tmp.glob("*.tmp"))
    print("  OBS OK (escribe solo si cambia, vacío al borrar, sin .tmp sobrantes)")


def prueba_i18n() -> None:
    es, en = i18n.TEXTOS["es"], i18n.TEXTOS["en"]
    assert set(es) == set(en), (set(es) ^ set(en))
    campo = re.compile(r"\{(\w+)")
    for k in es:
        assert set(campo.findall(es[k])) == set(campo.findall(en[k])), f"placeholders distintos en {k}"
        assert es[k].strip() and en[k].strip()
    # toda clave tr("...") usada en app.py / prueba_usuario.py existe
    usadas = set()
    for f in ("app.py", "prueba_usuario.py"):
        usadas |= set(re.findall(r'\btr\("([\w.]+)"', (RAIZ / f).read_text(encoding="utf-8")))
    faltan = {k for k in usadas if k not in es}
    assert not faltan, faltan
    # claves compuestas (prefijo.clave)
    for pre, claves in (("quality", ajustes.OPCIONES["calidad"]), ("s.lang", ajustes.OPCIONES["idioma_subs"]),
                        ("s.size", ajustes.OPCIONES["tam"]), ("s.pos", ajustes.OPCIONES["pos"]),
                        ("s.pace", ("0", "1", "2")), ("p.n", ("50", "100", "200", "0")),
                        ("show", ("hands", "face", "pose")),
                        ("mask", ("visible", "pixelado", "pixelado (todo)", "oculto (3D)", "oculto (2D)"))):
        for c in claves:
            assert f"{pre}.{c}" in es and f"{pre}.{c}" in en, (pre, c)
    i18n.set_idioma("en")
    assert i18n.tr("start") == "Camera only"
    i18n.set_idioma("es")
    assert i18n.tr("start") == "Solo cámara" and i18n.tr("no_existe") == "no_existe"
    print(f"  i18n OK ({len(es)} claves iguales en es y en; {len(usadas)} usadas en el código)")


def prueba_ajustes(tmp: Path) -> None:
    r = tmp / "ajustes.json"
    assert ajustes.cargar(r) == ajustes.POR_DEFECTO            # falta el archivo
    r.write_text("{ esto no es json", encoding="utf-8")
    assert ajustes.cargar(r) == ajustes.POR_DEFECTO            # corrupto
    r.write_text("[1,2,3]", encoding="utf-8")
    assert ajustes.cargar(r) == ajustes.POR_DEFECTO            # tipo equivocado
    r.write_text(json.dumps({"umbral": "x", "tam": "enorme", "ritmo": 7, "obs": "si", "pos": "arriba"}),
                 encoding="utf-8")
    d = ajustes.cargar(r)
    assert d["umbral"] == 0.55 and d["tam"] == "grande" and d["ritmo"] == 1 and d["obs"] is False
    assert d["pos"] == "arriba"                                # lo válido se conserva
    nuevo = dict(ajustes.POR_DEFECTO, camara="2", calidad="alta", mascara=True, idioma_subs="ambos",
                 idioma_ui="en", umbral=0.7, solo10=True, tam="pequeno", pos="arriba", contraste=True,
                 ritmo=2, obs=True, sub_en_video=False)
    assert ajustes.guardar(nuevo, r) and ajustes.cargar(r) == nuevo
    assert not list(tmp.glob("*.tmp"))
    assert "ajustes.json" in (RAIZ / ".gitignore").read_text()
    print("  ajustes OK (falta, corrupto, valores raros, ida y vuelta)")


def prueba_modo_prueba(tmp: Path) -> None:
    cfg = lengua.cargar_config()
    p = prueba_usuario.PruebaUsuario(cfg, tmp, t0=50.0, ahora=datetime(2026, 12, 16, 11, 0, 0))
    assert p.ruta.name == "prueba_usuario_20261216_110000.csv"
    top = lambda a, b, c: [(a, 0.7), (b, 0.2), (c, 0.05)]  # noqa: E731
    p.nueva_palabra(51.0, "hello", 0.9, top("hello", "bye", "no"))
    assert p.pendiente and p.responder("correct") and not p.pendiente
    p.nueva_palabra(53.0, "yes", 0.6, top("yes", "shoe", "can"))
    p.responder("wrong")
    p.nueva_palabra(55.0, "yes", 0.6, top("yes", "shoe", "can"))
    p.responder("wrong")
    p.nueva_palabra(57.0, "water", 0.8, top("water", "drink", "milk"))
    p.responder("skipped")
    p.falto(58.0)
    p.nueva_palabra(60.0, "bye", 0.7, top("bye", "hello", "no"))   # sin respuesta
    res = p.cerrar()
    assert res["mostradas"] == 5 and res["correctas"] == 1 and res["incorrectas"] == 2
    assert res["omitidas"] == 1 and res["faltaron"] == 1 and res["sin_respuesta"] == 1
    filas = list(csv.DictReader(open(p.ruta, encoding="utf-8-sig")))
    assert list(filas[0].keys()) == prueba_usuario.COLUMNAS
    assert [f["answer"] for f in filas] == ["correct", "wrong", "wrong", "skipped", "missed_sign", "no_answer"]
    assert filas[0]["time_s"] == "1.00" and filas[0]["word_es"] == "Hola" and filas[1]["top3"] == "yes:0.70|shoe:0.20|can:0.05"
    assert abs(res["precision"] - 1 / 3) < 1e-9, res
    assert res["confundidas"][0][:2] == ("yes", 2) and res["confundidas"][0][2] == "shoe"
    # solo texto: el CSV no contiene nada que no sean palabras y números
    assert p.ruta.stat().st_size < 2000
    for idioma in ("es", "en"):
        i18n.set_idioma(idioma)
        txt = prueba_usuario.texto_resumen(res, cfg, idioma, i18n.tr)
        assert str(p.ruta) in txt and "33 %" in txt
    i18n.set_idioma("es")
    print("  modo prueba OK: " + prueba_usuario.texto_resumen(res, cfg, "es", i18n.tr).split("\n")[0:3].__str__())


def prueba_apariencia() -> None:
    base = np.full((480, 640, 3), 90, np.uint8)
    def zona(**kw):
        img = base.copy()
        subtitulos.dibujar_subtitulo(img, "Hola · Gracias", **kw)
        return img
    defecto, med = zona(), zona(tam="mediano")
    assert np.array_equal(defecto, med), "el aspecto por defecto cambió"
    def filas_cambiadas(img):
        return int((img != base).any(axis=(1, 2)).sum())
    ch, md, gr = filas_cambiadas(zona(tam="pequeno")), filas_cambiadas(med), filas_cambiadas(zona(tam="grande"))
    assert ch < md < gr, (ch, md, gr)
    arriba = zona(pos="arriba")
    assert (arriba[:30] != base[:30]).any() and (arriba[-30:] == base[-30:]).all()
    con = zona(contraste=True)
    banda = con[-20:, 5:15]
    assert (banda == 0).all(), "banda negra opaca"
    amarillos = ((con[..., 2] > 220) & (con[..., 1] > 200) & (con[..., 0] < 60)).sum()
    assert amarillos > 100, amarillos
    print(f"  apariencia OK (filas de banda pequeño/mediano/grande = {ch}/{md}/{gr}, amarillo {amarillos} px)")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tmp = Path(tempfile.mkdtemp(prefix="senas_f5_"))
    try:
        prueba_srt(tmp)
        prueba_video(tmp)
        prueba_obs(tmp)
        prueba_i18n()
        prueba_ajustes(tmp)
        prueba_modo_prueba(tmp)
        prueba_apariencia()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PRUEBA FASE 5 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
