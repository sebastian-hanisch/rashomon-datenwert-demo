"""Eigenschaften (je 20 bis 50 Zufallsinstanzen, fester Zufalls-Seed) und Randfälle (DEMO-PLAYBOOK §12) für Datenwert, Schätzer und Rashomon-Menge."""

import warnings

import numpy as np
import pytest

import rsd_constants as C
import rsd_datenwert as D
import rsd_evaluation as ev
import rsd_generator as G
import rsd_models as M
import rsd_rank as RK
import rsd_rashomon as RA


def _tab(n, modell="ridge1", sd=1, m=40):
    X, y = G.daten(n, sd)
    Xt, yt = G.daten(m, sd + 500)
    return M.design(X), y, M.design(Xt), yt


# ------------------------------------------------------------------------------------------------------------------ Eigenschaften


@pytest.mark.parametrize("modell", ["nn1", "ridge1", "artmittel"])
def test_verschiebung_von_v_leer_aendert_jeden_wert_um_dieselbe_zahl_und_keine_rangfolge(modell):
    for sd in range(20):
        Z, y, Zt, yt = _tab(5, sd=sd)
        u = D.nutzen_tabelle(modell, Z, y, Zt, yt)
        phi = D.shapley_aus_u(u, 5)
        u2 = u.copy()
        u2[0] += 3.7
        d = D.shapley_aus_u(u2, 5) - phi
        assert d == pytest.approx(np.full(5, -3.7 / 5), abs=1e-12)
        assert np.array_equal(np.argsort(phi, kind="stable"), np.argsort(D.shapley_aus_u(u2, 5), kind="stable"))


def test_datenwerte_summieren_sich_zu_v_alle_minus_v_leer():
    for sd in range(20):
        for modell in ("knn3", "ridge0.1"):
            Z, y, Zt, yt = _tab(6, sd=sd)
            u = D.nutzen_tabelle(modell, Z, y, Zt, yt)
            assert D.shapley_aus_u(u, 6).sum() == pytest.approx(u[-1] - u[0], abs=1e-12)


def test_zwei_gleiche_trainingszeilen_haben_bei_ridge_gleichen_datenwert():
    for sd in range(20):
        Z, y, Zt, yt = _tab(5, sd=sd)
        Z = np.vstack([Z, Z[0]])
        y = np.append(y, y[0])
        u = D.nutzen_tabelle("ridge1", Z, y, Zt, yt)
        phi = D.shapley_aus_u(u, 6)
        assert phi[0] == pytest.approx(phi[5], abs=1e-10)


def test_punkt_der_in_keiner_prognose_vorkommt_hat_beim_1nn_wert_null():
    """Ein Trainingspunkt, der von allen Prüfzeilen sehr weit weg liegt, ist in keiner Koalition der nächste Nachbar: kein Zuwachs durch ihn (Wert 0), bis auf die leere Koalition (konstante Prognose)."""
    for sd in range(20):
        Z, y, Zt, yt = _tab(5, sd=sd)
        Z = np.vstack([Z, np.full(Z.shape[1], 50.0)])                # weit weg von allen Prüfzeilen
        y = np.append(y, 3.0)
        u = D.nutzen_tabelle("nn1", Z, y, Zt, yt)
        k, masks, _ = D.spiel(6)
        for m in range(1, k):
            if masks[m, :5].any():                                   # sobald ein anderer Punkt dabei ist, ändert der ferne Punkt nichts
                assert u[m | (1 << 5)] == pytest.approx(u[m], abs=1e-12)


def test_streuung_des_schaetzers_faellt_mit_k_im_mittel_ueber_trainingsmengen():
    sds = []
    for K in (5, 20, 80):
        s = []
        for sd in range(8):
            Z, y, Zt, yt = _tab(6, sd=sd)
            u = D.nutzen_tabelle("ridge1", Z, y, Zt, yt)
            lauf = np.array([D.schaetzer_aus_u(u, 6, D.reihenfolgen(6, K, 100 * sd + i)) for i in range(25)])
            s.append(lauf.std(axis=0, ddof=1).mean())
        sds.append(float(np.mean(s)))
    assert sds[0] > sds[1] > sds[2]


def test_menge_waechst_monoton_in_der_toleranz_und_enthaelt_das_beste_modell(R_alle):
    for R_ in R_alle:
        for kr in (0, 1):
            sizes = [RA.menge(R_, e / 100, kr).sum() for e in range(2, 21)]
            assert all(b >= a for a, b in zip(sizes, sizes[1:]))
            crit = R_[:, 1] if kr == 0 else R_[:, 3]
            assert RA.menge(R_, 0.02, kr)[int(np.argmin(crit))]


def test_zahl_der_funktionen_ist_hoechstens_die_zahl_der_modelle_und_jaccard_in_0_1(R_alle):
    for R_ in R_alle:
        ok = RA.menge(R_, 0.10)
        assert len(np.unique(np.round(R_[ok, 1], 12))) <= ok.sum()
        assert 0 <= RA.jaccard(ok, RA.menge(R_, 0.10, 1)) <= 1 and RA.jaccard(ok, ok) == 1


def test_umordnen_der_merkmale_aendert_nur_die_reihenfolge_der_wichtigkeiten_im_rangmass():
    rng = np.random.default_rng(3)
    for _ in range(30):
        a, b = rng.normal(size=6), rng.normal(size=6)
        p = rng.permutation(6)
        assert RK.spearman(a, b) == pytest.approx(RK.spearman(a[p], b[p]), abs=1e-12)


def test_gleicher_zufalls_seed_gleiche_laeufe():
    Z, y, Zt, yt = _tab(8)
    u = D.nutzen_tabelle("ridge1", Z, y, Zt, yt)
    a = D.schaetzer_aus_u(u, 8, D.reihenfolgen(8, 30, 5))
    assert np.array_equal(a, D.schaetzer_aus_u(u, 8, D.reihenfolgen(8, 30, 5))) and not np.array_equal(a, D.schaetzer_aus_u(u, 8, D.reihenfolgen(8, 30, 6)))


# ------------------------------------------------------------------------------------------------------------------ Randfälle


def test_pruefmenge_mit_einer_zeile():
    Z, y, Zt, yt = _tab(4, m=1)
    for modell in ("nn1", "ridge1", "artmittel"):
        u = D.nutzen_tabelle(modell, Z, y, Zt, yt)
        assert np.isfinite(u).all() and D.shapley_aus_u(u, 4).sum() == pytest.approx(u[-1] - u[0], abs=1e-12)


def test_alle_datenwerte_gleich_rangkorrelation_nicht_definiert_und_gezaehlt():
    assert np.isnan(RK.spearman(np.zeros(8), np.arange(8.0)))
    d = np.array([0.1, 0.1, 0.1, 0.1])
    assert D.p_niedrigster(d, 2) == 0.25 and D.p_niedrigster(np.array([1.0, 0.0, 0.0]), 0) == 0.0          # Gleichstand zählt 1 / Zahl der Gleichstände
    assert D.anteil_unter_niedrigsten(np.array([0.0, 0.0, 0.0]), [0, 2], 2) == 0.5                          # bei Gleichstand entscheidet der kleinere Index


def test_ein_und_zwei_trainingspunkte():
    for n in (1, 2):
        Z, y, Zt, yt = _tab(n)
        u = D.nutzen_tabelle("nn1", Z, y, Zt, yt)
        assert len(u) == 2 ** n and D.shapley_aus_u(u, n).sum() == pytest.approx(u[-1] - u[0], abs=1e-12)
        assert D.loo(u, n).shape == (n,)
    u = D.nutzen_tabelle("nn1", *_tab(1))
    assert D.shapley_aus_u(u, 1)[0] == pytest.approx(u[1] - u[0], abs=1e-12)                              # ein Punkt: sein Zuwachs gegen die leere Koalition


def test_k_gleich_1_und_toleranz_0(R_alle):
    Z, y, Zt, yt = _tab(6)
    u = D.nutzen_tabelle("ridge1", Z, y, Zt, yt)
    assert D.schaetzer_aus_u(u, 6, D.reihenfolgen(6, 1, 1)).shape == (6,)
    for R_ in R_alle[:3]:
        ok0 = RA.menge(R_, 0.0)
        assert ok0.sum() >= 1 and R_[ok0, 1].max() == R_[:, 1].min()                                        # Toleranz 0: nur das beste Modell (und exakte Gleichstände)


def test_menge_mit_einem_modell_hat_keine_paare_und_eta2_ist_nicht_definiert(R_alle):
    R_ = R_alle[0]
    ok = np.zeros(60, dtype=bool)
    ok[int(np.argmin(R_[:, 1]))] = True
    g, rho = RA.paare(R_, ok, 0)
    assert len(rho) == 0 and len(g) == 0                                                                    # keine Paare: nicht definiert, nicht 0
    assert np.isnan(RA.eta2([0.5], [2])) and np.isnan(RA.eta2([0.5, 0.6], [1, 1]))                          # eine Klasse
    z = RA.zusammenfassung(R_alle[:2], 0.0)
    g = z["groessen"]
    assert len(z["gleich"]) + len(z["verschieden"]) == int((g * (g - 1) // 2).sum())                         # Zahl der Paare = n (n - 1) / 2 je Menge


def test_konstante_spalte_und_regler_an_den_grenzen():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(RK.nanmean(np.array([np.nan, np.nan])))
    for kw in (dict(tol=2, hist=17), dict(tol=20, krit=C.KRITERIEN[1], wicht="Permutation"), dict(lin=False, klassen=("Netz",)), dict(klassen=("Netz", "linear")),
               dict(m=10, train=149), dict(m=1000, train=0, modell="artmittel"), dict(shift=C.SHIFTS[2], modell_b="ridge1", m=10), dict(shift=C.SHIFTS[1], train=149),
               dict(n_punkte=12, k=10), dict(n_punkte=30, k=10, modell_b="ridge1")):
        s = ev.Settings(**kw)
        h = ev.historie(s)
        assert h.ok.sum() >= 1 and np.isfinite(h.art).all()
        assert np.isfinite(ev.pruefmenge(s).phi_a).all()
        vf = ev.verfaelscht(s)
        assert np.isfinite(vf.phi).all() and 1 <= vf.rang <= 8
        sl = ev.schaetzer_lauf(s)
        assert np.isfinite(sl.lauf1).all() and sl.abrufe == s.k * s.n_punkte
        if s.klassen:
            assert ev.klasse_stats(s)["rang1"].sum() > 0
