"""Gemeinsame Fixtures: Importpfad und die eingefrorenen Daten (DEMO-PLAYBOOK §1b)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rsd_tables as T  # noqa: E402


@pytest.fixture(scope="session")
def bundle():
    return T.load()


@pytest.fixture(scope="session")
def R_alle(bundle):
    return bundle.R


def zahlen_spiel(Z, y, Zte, yte, modell="nn1"):
    """Nutzentabelle eines Handspiels: Trainingspunkte Z (n, 1), Labels y, Prüfmenge; v(leer) wird auf minus mittleres y^2 gesetzt (Prognose 0, Konvention der Handbeispiele)."""
    import rsd_datenwert as D
    u = D.nutzen_tabelle(modell, np.asarray(Z, float), np.asarray(y, float), np.asarray(Zte, float), np.asarray(yte, float))
    u[0] = -float(np.mean(np.asarray(yte, float) ** 2))
    return u
