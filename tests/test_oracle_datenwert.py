"""Orakel (anderer Rechenweg als der Code der Demo) für Datenwert, Schätzer, Modelle des Nutzens, Rangmaße und Rashomon-Auswerter.

(a) Koalitionsformel = alle N! Reihenfolgen (N = 4, 6, einmal 8) mit 1-NN und Ridge, Effizienz; (b) Schätzer mit allen N! Reihenfolgen = exakt, Mittel vieler Läufe mit K = 1 im Band;
(c) Rangkorrelation gegen scipy; (d) eta² gegen scipy.f_oneway; (e) 1-NN und Ridge (Dualform) gegen scikit-learn (nur Test-venv, Fremdreferenz); (f) lineares Modell: Shapley-Aufzählung
über Merkmale gegen die geschlossene Form; (g) Rashomon-Auswerter gegen eine Schleife über alle Paare."""

import itertools
import math

import numpy as np
import pytest
from scipy.stats import f_oneway, spearmanr

import rsd_datenwert as D
import rsd_exact as E
import rsd_generator as G
import rsd_models as M
import rsd_rank as RK
import rsd_rashomon as RA


def _spiel(n, modell, sd=3, m=50):
    X, y = G.daten(n, sd)
    Xt, yt = G.daten(m, sd + 1000)
    return M.design(X), y, M.design(Xt), yt, D.nutzen_tabelle(modell, M.design(X), y, M.design(Xt), yt)


@pytest.mark.parametrize("n, modell", [(4, "nn1"), (4, "ridge1"), (6, "nn1"), (6, "ridge1"), (6, "knn3"), (6, "artmittel"), (8, "ridge10")])
def test_koalitionsformel_gleich_alle_reihenfolgen_und_effizienz(n, modell):
    *_, u = _spiel(n, modell)
    phi = D.shapley_aus_u(u, n)
    assert np.max(np.abs(phi - D.shapley_reihenfolgen(u, n))) < 1e-12
    assert phi.sum() == pytest.approx(u[-1] - u[0], abs=1e-12)


@pytest.mark.parametrize("modell", ["nn1", "ridge1"])
def test_schaetzer_mit_allen_reihenfolgen_ist_exakt_und_k1_im_band(modell):
    n = 6
    *_, u = _spiel(n, modell, sd=7)
    exakt = D.shapley_aus_u(u, n)
    alle = np.array(list(itertools.permutations(range(n))))
    assert np.max(np.abs(D.schaetzer_aus_u(u, n, alle) - exakt)) < 1e-12
    # K = 1, viele Läufe: erwartungstreu im Band von 4,5 Standardfehlern
    laeufe = np.array([D.schaetzer_aus_u(u, n, D.reihenfolgen(n, 1, 1000 + i)) for i in range(3000)])
    se = laeufe.std(axis=0, ddof=1) / math.sqrt(len(laeufe))
    assert np.max(np.abs((laeufe.mean(axis=0) - exakt) / se)) < 4.5


def test_schaetzer_ohne_tabelle_gleich_schaetzer_aus_tabelle():
    """Der Schätzer ohne Nutzentabelle (n = 30-Weg) trainiert je Prefix neu und muss auf kleinem n dieselben Zahlen geben wie der Weg über die Tabelle."""
    for modell in ("nn1", "ridge1", "knn3"):
        Z, y, Zt, yt, u = _spiel(8, modell, sd=11)
        perms = D.reihenfolgen(8, 20, 4)
        assert D.schaetzer(modell, Z, y, Zt, yt, perms).tolist() == pytest.approx(D.schaetzer_aus_u(u, 8, perms).tolist(), abs=1e-12)


def test_reihenfolgen_sind_permutationen_und_vom_zufalls_seed_bestimmt():
    p = D.reihenfolgen(8, 50, 3)
    assert all(sorted(r) == list(range(8)) for r in p)
    assert np.array_equal(p, D.reihenfolgen(8, 50, 3)) and not np.array_equal(p, D.reihenfolgen(8, 50, 4))


def test_rangkorrelation_gegen_scipy():
    rng = np.random.default_rng(4)
    for i in range(100):
        a = rng.normal(size=8) if i < 50 else rng.integers(0, 4, 8).astype(float)
        b = rng.normal(size=8) if i < 50 else rng.integers(0, 4, 8).astype(float)
        with np.errstate(all="ignore"):
            ref = spearmanr(a, b)[0]
        got = RK.spearman(a, b)
        assert (np.isnan(ref) and np.isnan(got)) or got == pytest.approx(ref, abs=1e-12)


def test_eta2_gegen_f_oneway_auf_zufallsgruppen():
    rng = np.random.default_rng(5)
    for _ in range(30):
        k = int(rng.integers(2, 5))
        kl = np.repeat(np.arange(k), rng.integers(2, 6, k))
        w = rng.normal(size=len(kl)) + kl * 0.5
        f, _ = f_oneway(*[w[kl == j] for j in range(k)])
        assert RA.eta2(w, kl) == pytest.approx(f * (k - 1) / (f * (k - 1) + len(w) - k), abs=1e-10)


def test_1nn_und_ridge_gegen_scikit_learn():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    rng = np.random.default_rng(6)
    for sd in range(6):
        Z, y, Zt, yt, _ = _spiel(8, "nn1", sd=sd)
        for _ in range(5):
            idx = np.sort(rng.choice(8, int(rng.integers(1, 9)), replace=False))
            Dm = M.distanzen(Z, Zt)
            kn = KNeighborsRegressor(n_neighbors=1).fit(Z[idx], y[idx]).predict(Zt)
            assert M.vorhersage("nn1", Z, y, idx, Zt, Dm) == pytest.approx(kn, abs=1e-12)
            if len(idx) >= 3:
                for alpha in (0.1, 1.0, 10.0):
                    rd = Ridge(alpha=alpha).fit(Z[idx], y[idx]).predict(Zt)
                    assert M.vorhersage(f"ridge{alpha:g}", Z, y, idx, Zt) == pytest.approx(rd, abs=1e-8)


def test_lineares_modell_shapley_gegen_geschlossene_form():
    """f(x) = w * z(x): interventionaler Shapley-Wert der Merkmalsgruppe j = Summe w_k (z_k - Mittel des Hintergrunds) über die Spalten der Gruppe (Linear-SHAP)."""
    rng = np.random.default_rng(2)
    w = rng.normal(size=20)
    X, _ = G.daten(30, 5)
    B = X[:25]
    Xe = X[25:30]
    f = lambda a: M.design(a) @ w   # noqa: E731
    phi = E.exact_from_table(E.coalition_values(f, Xe, B))
    Z, ZB = M.design(Xe), M.design(B)
    gruppen = [[0, 1, 2, 3], list(range(4, 16)), [16], [17], [18], [19]]
    ref = np.array([[sum(w[k] * (Z[i, k] - ZB[:, k].mean()) for k in g) for g in gruppen] for i in range(len(Xe))])
    assert np.max(np.abs(phi - ref)) < 1e-10


def test_rashomon_auswerter_gegen_schleife_ueber_alle_paare(R_alle):
    for R_ in R_alle[:4]:
        ok = RA.menge(R_, 0.10)
        idx = np.flatnonzero(ok)
        gl, vk = [], []
        for i, j in itertools.combinations(idx, 2):
            r = spearmanr(R_[i, 4:10], R_[j, 4:10])[0]
            (gl if R_[i, 0] == R_[j, 0] else vk).append(r)
        g, rho = RA.paare(R_, ok, 0)
        assert sorted(rho[g].tolist()) == pytest.approx(sorted(gl), abs=1e-12) and sorted(rho[~g].tolist()) == pytest.approx(sorted(vk), abs=1e-12)
        crit = R_[:, 1]
        assert set(idx.tolist()) == {i for i in range(60) if crit[i] <= crit.min() * 1.10}
