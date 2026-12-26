"""Names of the video devices, in the order of OpenCV's CAP_DSHOW index. Never opens a camera.

It asks the DirectShow device enumerator through ctypes (the same list OpenCV walks) and reads only the
property bag: no filter is created, so no camera turns on.
"""
from __future__ import annotations

import ctypes
import hashlib
import sys
import uuid
from typing import NamedTuple


class Camara(NamedTuple):
    indice: int        # for cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    nombre: str        # friendly name, numbered if repeated
    huella: str        # short hash of the device path, "" if it has none
    fisica: bool       # a real device, not a program that pretends to be a camera
    generica: bool = False   # the names could not be read


def _fisica(ruta: str) -> bool:
    # hardware has a path like \\?\usb#...; virtual ones have none, or a software one
    r = ruta.lower()
    return r.startswith("\\\\?\\") and not r.startswith(("\\\\?\\root#", "\\\\?\\swd#"))


def _huella(ruta: str) -> str:
    # the path may hold a serial number: keep only a hash of it
    return hashlib.sha256(ruta.lower().encode("utf-8")).hexdigest()[:12] if ruta else ""


def armar(crudas: list[tuple[str, str]]) -> list[Camara]:
    """(name, device path) pairs in enumeration order -> list with unique names."""
    res: list[Camara] = []
    usados: set[str] = set()
    for i, (nombre, ruta) in enumerate(crudas):
        base = " ".join(str(nombre).split())[:80] or f"Camera {i + 1}"
        unico, n = base, 1
        while unico in usados:
            n += 1
            unico = f"{base} {n}"
        usados.add(unico)
        res.append(Camara(i, unico, _huella(ruta), _fisica(ruta)))
    return res


def genericas() -> list[Camara]:
    return [Camara(i, f"Camera {i + 1}", "", True, True) for i in range(4)]


def listar() -> list[Camara]:
    """The video devices. [] if there are none; "Camera 1".."Camera 4" if Windows cannot say."""
    try:
        return armar(_enumerar())
    except Exception:
        return genericas()


def elegir(lista: list[Camara], indice: str, nombre: str, huella: str) -> tuple[Camara | None, bool]:
    """Which camera to use for the saved settings. The flag says: remember this one from now on."""
    if not lista:
        return None, False
    n = int(indice) if str(indice).isdigit() else 0
    en_indice = next((c for c in lista if c.indice == n), None)
    if lista[0].generica:
        return en_indice or lista[0], False
    fisicas = [c for c in lista if c.fisica]
    if nombre:  # the index moves when devices come and go: look for the same device
        for igual in (lambda c: c.nombre == nombre and c.huella == huella,
                      lambda c: huella != "" and c.huella == huella,
                      lambda c: c.nombre == nombre):
            hallada = next((c for c in lista if igual(c)), None)
            if hallada:
                return hallada, False
        return (fisicas or lista)[0], False  # unplugged: do not forget it
    # settings of 0.2.1, only an index. A virtual camera is swapped for a real one, once.
    if fisicas:
        return (en_indice if en_indice and en_indice.fisica else fisicas[0]), True
    return en_indice or lista[0], False


# ------------------------------------------------------------------ DirectShow through COM
class _GUID(ctypes.Structure):
    _fields_ = [("b", ctypes.c_ubyte * 16)]

    def __init__(self, texto: str) -> None:
        super().__init__((ctypes.c_ubyte * 16)(*uuid.UUID(texto).bytes_le))


class _VARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r", ctypes.c_ushort * 3),
                ("valor", ctypes.c_void_p), ("resto", ctypes.c_void_p)]


def _llamar(objeto: ctypes.c_void_p, metodo: int, tipos: tuple, *args) -> int:
    """Calls method number `metodo` of a COM object; returns the HRESULT without raising."""
    tabla = ctypes.cast(objeto, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *tipos)(tabla[metodo])(objeto, *args)


def _soltar(objeto: ctypes.c_void_p) -> None:
    if objeto:
        _llamar(objeto, 2, ())  # IUnknown::Release


def _leer(bolsa: ctypes.c_void_p, ole: ctypes.OleDLL, clave: str) -> str:
    v = _VARIANT()
    hr = _llamar(bolsa, 3, (ctypes.c_wchar_p, ctypes.POINTER(_VARIANT), ctypes.c_void_p),
                 clave, ctypes.byref(v), None)
    if hr != 0:
        return ""
    try:
        return ctypes.wstring_at(v.valor) if v.vt == 8 and v.valor else ""  # VT_BSTR
    finally:
        ole.VariantClear(ctypes.byref(v))


def _enumerar() -> list[tuple[str, str]]:
    if sys.platform != "win32":
        raise OSError("DirectShow is only in Windows")
    ole32, aut = ctypes.WinDLL("ole32"), ctypes.WinDLL("oleaut32")
    aut.VariantClear.argtypes = [ctypes.c_void_p]
    inicio = ole32.CoInitializeEx(None, 2)  # apartment threaded; fails harmlessly if already set otherwise
    enum_disp, enum = ctypes.c_void_p(), ctypes.c_void_p()
    pguid, ppv = ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
    try:
        ole32.CoCreateInstance.argtypes = [pguid, ctypes.c_void_p, ctypes.c_ulong, pguid, ppv]
        if ole32.CoCreateInstance(_GUID("62BE5D10-60EB-11d0-BD3B-00A0C911CE86"), None, 1,       # SystemDeviceEnum
                                  _GUID("29840822-5B84-11D0-BD3B-00A0C911CE86"),
                                  ctypes.byref(enum_disp)) != 0:
            raise OSError("no device enumerator")
        hr = _llamar(enum_disp, 3, (pguid, ppv, ctypes.c_ulong),  # CreateClassEnumerator
                     ctypes.byref(_GUID("860BB310-5D01-11d0-BD3B-00A0C911CE86")), ctypes.byref(enum), 0)
        if hr == 1 or (hr == 0 and not enum):  # S_FALSE: no video devices
            return []
        if hr != 0:
            raise OSError("cannot list video devices")
        res: list[tuple[str, str]] = []
        iid_bolsa = _GUID("55272A00-42CB-11CE-8135-00AA004BB851")
        while len(res) < 32:
            moniker = ctypes.c_void_p()
            if _llamar(enum, 3, (ctypes.c_ulong, ppv, ctypes.c_void_p), 1, ctypes.byref(moniker), None) != 0:
                break
            bolsa = ctypes.c_void_p()
            nombre = ruta = ""
            try:  # BindToStorage, not BindToObject: the device is not started
                if _llamar(moniker, 9, (ctypes.c_void_p, ctypes.c_void_p, pguid, ppv),
                           None, None, ctypes.byref(iid_bolsa), ctypes.byref(bolsa)) == 0:
                    nombre, ruta = _leer(bolsa, aut, "FriendlyName"), _leer(bolsa, aut, "DevicePath")
            finally:
                _soltar(bolsa)
                _soltar(moniker)
            res.append((nombre, ruta))  # even unreadable: it still takes an index
        return res
    finally:
        _soltar(enum)
        _soltar(enum_disp)
        if inicio in (0, 1):  # S_OK / S_FALSE: ours to undo
            ole32.CoUninitialize()
