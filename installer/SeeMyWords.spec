# PyInstaller: one folder, no console, no UPX. Run through tools/construir.py.
import os
import subprocess
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                  VarFileInfo, VarStruct, VSVersionInfo)

RAIZ = Path(SPECPATH).parent
AQUI = Path(SPECPATH)
BANCO = os.environ.get("SMW_BANCO") == "1"   # test build with installer/banco.py, never shipped
VERSION = {}
exec((RAIZ / "version.py").read_text(encoding="utf-8"), VERSION)
VERSION = VERSION["VERSION"]
NUMEROS = tuple(int(x) for x in VERSION.split(".")) + (0,)

# config: only what git tracks, plus the model (nothing personal that happens to be in the folder)
config = subprocess.run([os.environ.get("SMW_GIT", "git"), "ls-files", "-z", "config"], cwd=RAIZ, capture_output=True, check=True).stdout
config = [n for n in config.decode("utf-8").split("\0") if n] + ["config/asl/unificado.onnx"]
datas = [(str(RAIZ / n), str(Path(n).parent)) for n in config]

# MediaPipe: only the graphs and models Holistic uses
MODULOS = ("face_detection", "face_landmark", "hand_landmark", "holistic_landmark", "iris_landmark",
           "palm_detection", "pose_detection", "pose_landmark")


def de_holistic(destino):
    p = destino.replace("\\", "/")
    if not p.startswith("mediapipe/"):
        return True
    partes = p.split("/")
    return (len(partes) > 3 and partes[1] == "modules" and partes[2] in MODULOS
            and p.endswith((".tflite", ".binarypb", ".txt")))


datas += collect_data_files("mediapipe", includes=[f"modules/{m}/**" for m in MODULOS])

a = Analysis(
    [str(AQUI / ("banco.py" if BANCO else "arranque.py"))],
    pathex=[str(RAIZ)],
    datas=datas,
    hiddenimports=["version"],
    runtime_hooks=[str(AQUI / "rthook_matplotlib.py")],
    excludes=["matplotlib", "jax", "jaxlib", "scipy", "torch", "pandas", "pyarrow", "kaggle", "onnx",
              "ai_edge_litert", "tensorflow", "sounddevice", "sentencepiece", "IPython", "pytest",
              "onnxruntime.tools", "onnxruntime.transformers", "onnxruntime.quantization",
              "onnxruntime.datasets", "train", "train_ampliacion"],
)
a.datas = [d for d in a.datas if de_holistic(d[0]) and not d[0].replace("\\", "/").startswith("cv2/data/")]

version = VSVersionInfo(
    ffi=FixedFileInfo(filevers=NUMEROS, prodvers=NUMEROS),
    kids=[StringFileInfo([StringTable("040904B0", [
        StringStruct("ProductName", "SeeMyWords"), StringStruct("FileDescription", "SeeMyWords"),
        StringStruct("FileVersion", VERSION), StringStruct("ProductVersion", VERSION),
        StringStruct("CompanyName", "SeeMyWords project"), StringStruct("InternalName", "SeeMyWords"),
        StringStruct("OriginalFilename", "SeeMyWords.exe"),
        StringStruct("LegalCopyright", "Apache License 2.0")])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])])

exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="banco" if BANCO else "SeeMyWords",
          console=BANCO, upx=False, icon=str(RAIZ / "icon.ico"), version=version,
          manifest=str(AQUI / "app.manifest"))
COLLECT(exe, a.binaries, a.datas, name="banco" if BANCO else "SeeMyWords", upx=False)
