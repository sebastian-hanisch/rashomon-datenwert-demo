"""Eingefrorene Daten (data/): Form, innere Widerspruchsfreiheit, Neurechnung gegen die Dateien (Band, nicht bitgenau; scikit-learn nur im Test-venv).

Rashomon: je Historie 60 Modelle (24 Boosting, 18 Wald, 12 Netz, 6 linear). Datenwert: die vorgerechneten Zählungen über 150 bzw. 600 Trainingsmengen werden für die ersten Mengen
live nachgerechnet (dieselben Funktionen wie der Tab)."""

import sys
from pathlib import Path

import numpy as np
import pytest

import rsd_constants as C
import rsd_datenwert as D
import rsd_generator as G
import rsd_rank as RK
import rsd_tables as T

ROOT = Path(__file__).resolve().parent.parent


def test_formen_und_klassen_je_historie(bundle):
    assert bundle.R.shape == (18, 60, 17) and bundle.wahrheit.shape == (18, 6)
    assert np.isfinite(bundle.R).all() and np.isfinite(bundle.wahrheit).all()
    for R_ in bundle.R:
        assert np.bincount(R_[:, 0].astype(int), minlength=4).tolist() == [24, 18, 12, 6]
        assert R_[:, 16].tolist() == list(range(60))                                       # Position im Gitter
    assert (bundle.R[:, :, 1] > 0).all() and (bundle.R[:, :, 2] >= 0).all()


def test_fehler_gegen_mu_ist_kleiner_als_fehler_gegen_y(bundle):
    """MSE gegen y = MSE gegen mu + Rauschvarianz (etwa 0,25 auf den Testzeilen): die Differenz liegt je Modell bei 0,2 bis 0,3."""
    d = bundle.R[:, :, 1] - bundle.R[:, :, 2]
    assert d.min() > 0.18 and d.max() < 0.32


def test_shapley_wichtigkeit_gewicht_ist_klein_und_wahrheit_hat_gewicht_null(bundle):
    assert np.all(bundle.wahrheit[:, 5] == 0.0)                                            # Gewicht: Nullspieler der wahren Funktion
    lin = bundle.R[:, :, 0] == 3
    assert np.all(bundle.R[:, :, 9][lin] < 0.05)                                           # lineares Modell mit Koeffizienten nahe 0 für das Rauschmerkmal


def test_datenwert_json_hat_die_erwarteten_felder_und_laengen(bundle):
    a, b, c = bundle.dw["a"], bundle.dw["b"], bundle.dw["c"]
    assert a["n_mengen"] == 150 and a["modelle"] == list(C.MODELLE_A) and a["ms"] == list(C.MS)
    for mo in C.MODELLE_A:
        for m in C.MS:
            assert all(len(a[k][mo][str(m)]) == 150 for k in ("rho", "l2", "best", "loo_rho"))
    assert len(a["paare"]) == 15 and all(len(p["rho"]) == 150 for p in a["paare"])
    for shift in ("shift2", "shift1"):
        assert b[shift]["n_mengen"] == 600 and len(b[shift]["res1"]) == 600
        assert all(len(b[shift]["datenwert"][mo][str(m)]) == 600 for mo in C.MODELLE_B for m in C.MS)
    assert set(b) == {"shift2", "auswahl2", "shift1", "auswahl0"}
    assert c["n12"]["nn1"]["n_mengen"] == 60 and c["n30"]["nn1"]["n_mengen"] == 30 and set(c["n30"]["gegenverfahren"]) == {"ridge1", "ridge10", "nn1"}


def test_vorgerechnete_zaehlung_a_stimmt_mit_der_live_rechnung_der_ersten_mengen(bundle):
    for sd in (0, 1, 2):
        for modell, m in (("nn1", 10), ("ridge1", 100), ("artmittel", 1000)):
            Z, y, ZA, yA, ZB, yB = D.menge_a(sd, m)
            pa = D.shapley_aus_u(D.nutzen_tabelle(modell, Z, y, ZA, yA), 8)
            pb = D.shapley_aus_u(D.nutzen_tabelle(modell, Z, y, ZB, yB), 8)
            assert RK.spearman(pa, pb) == pytest.approx(bundle.dw["a"]["rho"][modell][str(m)][sd], abs=1e-4)
            assert RK.rel_l2(pb, pa) == pytest.approx(bundle.dw["a"]["l2"][modell][str(m)][sd], abs=1e-4)


def test_vorgerechnete_zaehlung_b_stimmt_mit_der_live_rechnung_der_ersten_mengen(bundle):
    for sd in range(6):
        for shift, key in ((2.0, "shift2"), (1.0, "shift1")):
            for modell, m in (("nn1", 100), ("ridge1", 10)):
                Z, yv, c, ZA, yA = D.menge_b(sd, shift, m)
                phi = D.shapley_aus_u(D.nutzen_tabelle(modell, Z, yv, ZA, yA), 8)
                assert D.p_niedrigster(phi, c) == pytest.approx(bundle.dw["b"][key]["datenwert"][modell][str(m)][sd], abs=1e-4)
            r1 = D.residuen("ridge1", Z, yv)
            assert float(np.argmax(r1) == c) == pytest.approx(bundle.dw["b"][key]["res1"][sd], abs=1e-4)


def test_ein_punkt_je_menge_ist_verfaelscht_und_nur_um_den_betrag():
    for sd in range(10):
        Z, yv, c, ZA, yA = D.menge_b(sd, 2.0, 10)
        Z0, y0, c0, _, _ = D.menge_b(sd, 0.0, 10)
        diff = yv - y0
        assert c == c0 and diff[c] == pytest.approx(2.0, abs=1e-12) and np.count_nonzero(diff) == 1


def test_menge_n_zwei_verfaelschte_punkte_bei_30():
    Z, y, ZT, yT, cs = D.menge_n(30, 0, True)
    Zc, y0, _, _, _ = D.menge_n(12, 0, True)
    assert len(cs) == 2 and len(set(cs)) == 2 and Z.shape == (30, 20) and ZT.shape == (100, 20)
    X, y_rein = G.daten(30, 300)
    assert (y - y_rein)[cs].tolist() == pytest.approx([2.0, 2.0]) and np.count_nonzero(y - y_rein) == 2


def test_neurechnung_rashomon_gegen_die_datei(bundle):
    """Historie 3, je ein Modell der vier Klassen (Boosting Position 0, Wald 24, Netz 42, linear 54) neu trainiert: Band 1e-6 (Boosting, Wald, linear), 1e-2 (Netz, L-BFGS; Windows unter 3e-3, Linux bis 4,5e-3)."""
    pytest.importorskip("sklearn")
    sys.path.insert(0, str(ROOT / "tools"))
    import rsd_make_rashomon as M
    z, w = M.historie(3, positionen=[0, 24, 42, 54])
    alt = bundle.R[0]
    for zeile, pos, tol in zip(z, (0, 24, 42, 54), (1e-6, 1e-6, 1e-2, 1e-6)):
        assert np.max(np.abs(zeile[1:10] - alt[pos, 1:10])) < tol, pos
    assert np.max(np.abs(w - bundle.wahrheit[0])) < 1e-9
