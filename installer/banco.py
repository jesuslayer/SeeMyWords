"""Test build only, never shipped: the frozen recogniser on saved clips. banco.exe clips.pkl out.json

Only give it a pickle file you made yourself."""
import json
import pickle
import sys

import app  # noqa: F401  (same modules as the real program)
import lengua
import reconocedor

r = reconocedor.Reconocedor(lengua.cargar_config("asl"))
with open(sys.argv[1], "rb") as f:
    d = pickle.load(f)
with open(sys.argv[2], "w") as f:
    json.dump([[w, [[s, repr(float(p))] for s, p in r.predecir(x)]] for w, x in d], f)
