"""Lesen der eingefrorenen Daten (data/): Rashomon-Messung (18 Historien x 60 Modelle) und vorgerechnete Datenwert-Zählungen.

Dateien erzeugen `tools/rsd_make_rashomon.py` (mit scikit-learn im Test-venv) und `tools/rsd_make_datenwert.py` (NumPy); die App trainiert nie ein Modell.
Herkunft und Stand: `data/QUELLE.json`."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True, eq=False)
class Bundle:
    R: np.ndarray           # (18, 60, 17) je Historie 60 Modelle: Klasse, MSE Test, MSE gegen mu, MSE Validierung, Shapley (6), Permutation (6), Position
    wahrheit: np.ndarray    # (18, 6) Wahrheit je Funktional je Historie (Hintergrund 25 Trainingszeilen, 30 Zeilen)
    dw: dict                # vorgerechnete Datenwert-Zählungen (Abschnitte a, b, c)


@lru_cache(maxsize=1)
def load():
    d = np.load(DATA / "rsd_rashomon.npz")
    with open(DATA / "rsd_datenwert.json", encoding="utf-8") as f:
        dw = json.load(f)
    return Bundle(d["R"], d["wahrheit"], dw)
