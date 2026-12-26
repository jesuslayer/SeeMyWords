# MediaPipe imports matplotlib.pyplot only for a 3D plot the app never calls. matplotlib is not
# shipped (large, slow to start), so an empty stand-in takes its place.
import sys
import types

_m = types.ModuleType("matplotlib")
_m.__path__ = []
_m.pyplot = types.ModuleType("matplotlib.pyplot")
sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _m, _m.pyplot
