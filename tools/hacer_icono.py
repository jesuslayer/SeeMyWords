"""Draws the logo (tema.logo) into icon.ico and docs/logo.png. Run:  python tools/hacer_icono.py"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import tema  # noqa: E402

(RAIZ / "docs").mkdir(exist_ok=True)
tema.logo(256).save(RAIZ / "docs" / "logo.png", optimize=True)
tema.logo(256).save(RAIZ / "icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
print("docs/logo.png and icon.ico written")
