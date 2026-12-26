"""Keeps this app at full speed on Windows.

Windows can put a program in "efficiency mode" (EcoQoS) when its window is covered, minimised or was
started in the background. For live subtitles that is a disaster: measured on one laptop, 7.7 frames
per second instead of 30.8, and most signs were missed. This opts out for THIS process only; no system
setting is changed and it ends when the app closes. The cost is more battery use while the app runs.
"""
from __future__ import annotations

import sys

_PROCESS_POWER_THROTTLING = 4
_EXECUTION_SPEED = 1


def velocidad_completa() -> bool:
    """True if Windows accepted it. On other systems, or on any error, does nothing."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class Estado(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.SetProcessInformation.restype = wintypes.BOOL
        e = Estado(1, _EXECUTION_SPEED, 0)   # we control the setting, and it is off
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                            ctypes.byref(e), ctypes.sizeof(e)))
    except (OSError, AttributeError):
        return False
