"""Handbeispiele des Plans (Datenwert mit verfälschtem Punkt, Schätzer exakt, Rashomon von Hand, eta² und Jaccard, Mittelung über Zufalls-Seeds, Zählungen, Datenwert mit drei Punkten)
als exakte Tests: Brüche und Ganzzahlen. Die Repo-Funktionen (`rsd_datenwert`, `rsd_rashomon`, `rsd_rank`) laufen auf den Handspielen; Fremdreferenzen sind scipy und numpy.

v(leer) wird in den Handspielen auf minus mittleres y^2 gesetzt (Prognose 0, Konvention des Plans): das verschiebt jeden Datenwert um dieselbe Zahl und ändert keine Rangfolge."""

import itertools
import math
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import f_oneway, spearmanr

import rsd_datenwert as D
import rsd_rank as RK
import rsd_rashomon as RA

from conftest import zahlen_spiel

ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------------------------------------------------------ Teil 1: Datenwert mit einem verfälschten Punkt (4 Punkte, 1-NN)
P1 = {"Z": [[0], [1], [2], [3]], "y": [0, 1, 2, 6], "Zte": [[0.5], [1.5], [2.5], [3.5]], "yte": [0.5, 1.5, 2.5, 3.5]}


def test_teil1_nutzentabelle_von_hand():
    u = zahlen_spiel(P1["Z"], P1["y"], P1["Zte"], P1["yte"])
    assert u[0] == pytest.approx(-21 / 4)                                             # Prognose 0: (1/4 + 9/4 + 25/4 + 49/4) / 4 = 21/4
    assert u[0b1000] == pytest.approx(-69 / 4)                                        # {P4}: alle Prognosen 6, Fehlerquadrate 121/4, 81/4, 49/4, 25/4
    assert u[0b1101] == pytest.approx(-7 / 4)                                         # {P1, P3, P4}: Prognosen 0, 2, 2, 6, Quadratsumme 7, Mittel 7/4
    assert u[0b1111] == pytest.approx(-7 / 4)


def test_teil1_datenwerte_leave_one_out_und_effizienz():
    u = zahlen_spiel(P1["Z"], P1["y"], P1["Zte"], P1["yte"])
    phi = D.shapley_aus_u(u, 4)
    assert phi.tolist() == pytest.approx([13 / 12, 13 / 6, 25 / 6, -47 / 12], abs=1e-12)
    assert phi.sum() == pytest.approx(7 / 2, abs=1e-12) == pytest.approx(u[-1] - u[0], abs=1e-12)           # Effizienz
    assert D.loo(u, 4).tolist() == pytest.approx([0, 0, 3, -1], abs=1e-12)                                   # zwei Gleichstände, kein Rang
    assert int(np.argmin(phi)) == 3                                                                          # der verfälschte Punkt P4 hat den niedrigsten, negativen Wert
    assert D.shapley_reihenfolgen(u, 4).tolist() == pytest.approx(phi.tolist(), abs=1e-12)                   # Koalitionsformel = alle 24 Reihenfolgen
    u5 = u.copy()
    u5[0] += 5
    assert (D.shapley_aus_u(u5, 4) - phi).tolist() == pytest.approx([-5 / 4] * 4, abs=1e-12)                 # Verschiebung von v(leer) um +5: jeder Wert um -5/4


def test_teil1_gerade_durch_kleinste_quadrate_in_bruechen():
    """Zweites Modell des Plans: Gerade durch kleinste Quadrate (bei einem Punkt dessen Label), exakt in Brüchen (zweiter Rechenweg gegen numpy.polyfit)."""
    xs, ys = [F(0), F(1), F(2), F(3)], [F(0), F(1), F(2), F(6)]
    xt = [F(1, 2), F(3, 2), F(5, 2), F(7, 2)]
    yt = list(xt)

    def prognose(idx, x):
        if len(idx) == 1:
            return ys[idx[0]]
        xm = sum(xs[i] for i in idx) / len(idx)
        ym = sum(ys[i] for i in idx) / len(idx)
        b = sum((xs[i] - xm) * (ys[i] - ym) for i in idx) / sum((xs[i] - xm) ** 2 for i in idx)
        return ym + b * (x - xm)

    def nutzen(idx):
        if not idx:
            return -sum(t ** 2 for t in yt) / 4
        return -sum((yt[k] - prognose(idx, xt[k])) ** 2 for k in range(4)) / 4

    u = {k: nutzen([i for i in range(4) if (k >> i) & 1]) for k in range(16)}
    phi = []
    for j in range(4):
        s = F(0)
        for k in range(16):
            if (k >> j) & 1:
                continue
            r = bin(k).count("1")
            s += F(math.factorial(r) * math.factorial(3 - r), 24) * (u[k | (1 << j)] - u[k])
        phi.append(s)
    assert phi == [F(70921, 29400), F(356309, 117600), F(86221, 29400), F(-655891, 117600)]
    assert sum(phi) == F(1119, 400)
    # Fremdreferenz numpy.polyfit für die Prognose auf allen vier Punkten
    c = np.polyfit([0, 1, 2, 3], [0, 1, 2, 6], 1)
    assert [float(prognose([0, 1, 2, 3], x)) for x in xt] == pytest.approx([c[0] * float(x) + c[1] for x in xt], abs=1e-12)
    # der verfälschte Punkt hat unter beiden Modellen den niedrigsten Wert, der beste Punkt wechselt; Ränge (2, 3, 4, 1) gegen (2, 4, 3, 1), Spearman 4/5
    a = D.shapley_aus_u(zahlen_spiel(P1["Z"], P1["y"], P1["Zte"], P1["yte"]), 4)
    b = np.array([float(v) for v in phi])
    assert (int(np.argmin(a)), int(np.argmin(b))) == (3, 3) and (int(np.argmax(a)), int(np.argmax(b))) == (2, 1)
    assert RK.spearman(a, b) == pytest.approx(0.8, abs=1e-12) and spearmanr(a, b)[0] == pytest.approx(0.8, abs=1e-12)
    assert 1 - F(6 * 2, 4 * 15) == F(4, 5)                                                                   # Summe d^2 = 2


# ------------------------------------------------------------------------------------------------------------------ Teil 2: der Schätzer exakt


def test_teil2_schaetzer_verteilung_aus_allen_ausgaengen():
    u = zahlen_spiel(P1["Z"], P1["y"], P1["Zte"], P1["yte"])
    perms = list(itertools.permutations(range(4)))
    # K = 1: je Reihenfolge ein Zuwachsvektor; P4 (Index 3) hat allein den niedrigsten Wert in 22 von 24 Reihenfolgen
    ests1 = [D.schaetzer_aus_u(u, 4, [p]) for p in perms]
    allein1 = sum(1 for e in ests1 if (np.isclose(e, e.min(), atol=1e-12).sum() == 1) and int(np.argmin(e)) == 3)
    assert F(allein1, 24) == F(11, 12) and allein1 == 22
    # K = 2: alle 24^2 Ausgänge (mit Zurücklegen): 143/144
    allein2 = sum(1 for p, q in itertools.product(perms, repeat=2)
                  if (lambda e: np.isclose(e, e.min(), atol=1e-12).sum() == 1 and int(np.argmin(e)) == 3)(D.schaetzer_aus_u(u, 4, [p, q])))
    assert F(allein2, 576) == F(143, 144)
    # erwartungstreu: Mittel aller 24 Reihenfolgen = exakt; Varianz der Zuwächse (1565/144, 205/18, 413/36, 3197/144)
    exakt = D.shapley_aus_u(u, 4)
    assert np.mean(ests1, axis=0).tolist() == pytest.approx(exakt.tolist(), abs=1e-12)
    assert D.schaetzer_aus_u(u, 4, np.array(perms)).tolist() == pytest.approx(exakt.tolist(), abs=1e-12)    # alle 24 Reihenfolgen = exakt
    assert np.var(ests1, axis=0).tolist() == pytest.approx([1565 / 144, 205 / 18, 413 / 36, 3197 / 144], abs=1e-9)
    assert (4 * 1, 4 * 2) == (4, 8) and 2 ** 4 == 16                                                         # Kosten N = 4: 4 K Abrufe gegen 16


# ------------------------------------------------------------------------------------------------------------------ Teil 3: Rashomon von Hand

A = np.array([1.0, 1, -1, -1])
Cc = np.array([1.0, -1, 1, -1])
E_ = np.array([1.0, -1, -1, 1]) / 10
B_ = A + E_
Y_ = A + Cc
SPALTEN = {"a": A, "b": B_, "c": Cc}


def _mse(namen):
    X = np.column_stack([SPALTEN[n] for n in namen])
    coef, *_ = np.linalg.lstsq(X, Y_, rcond=None)
    return float(np.mean((Y_ - X @ coef) ** 2)), coef, X


def test_teil3_mse_aller_sieben_teilmengen():
    erw = {("a",): 1, ("c",): 1, ("a", "b"): 1, ("b",): 102 / 101, ("a", "c"): 0, ("a", "b", "c"): 0, ("b", "c"): 1 / 101}
    for namen, soll in erw.items():
        assert _mse(namen)[0] == pytest.approx(soll, abs=1e-12), namen
    assert 2 ** 3 - 1 == 7 and 2 ** 6 - 1 == 63
    _, coef, _ = _mse(("a", "b", "c"))
    assert coef[1] == pytest.approx(0, abs=1e-12)                                                           # Koeffizient von b exakt 0: dieselbe Funktion, zweimal gezählt


def test_teil3_menge_nach_toleranz_mit_der_repo_funktion():
    """Der beste Fehler ist 0: um die relative Toleranz des Repos prüfen zu können, wird zu jedem Fehler 1 addiert (der Abstand zum besten bleibt gleich)."""
    namen = [("a",), ("c",), ("a", "b"), ("b",), ("a", "c"), ("a", "b", "c"), ("b", "c")]
    mse = np.array([_mse(n)[0] for n in namen]) + 1.0
    R_ = np.zeros((7, 17))
    R_[:, 1] = mse
    R_[:, 3] = mse
    assert RA.menge(R_, 0.0).sum() == 2                                                                     # Toleranz 0: {a, c} und {a, b, c} (eine Funktion)
    assert RA.menge(R_, 1 / 100).sum() == 3                                                                 # {b, c} kommt dazu
    assert RA.menge(R_, 1 / 102).sum() == 2                                                                 # bei 1/102 fällt {b, c} heraus
    ok1 = RA.menge(R_, 1.0)
    assert ok1.sum() == 6 and not ok1[3]                                                                    # bei 1: sechs Modelle, {b} bleibt draußen
    assert RA.menge(R_, 1.0, kriterium=1).sum() == 6                                                        # derselbe Fehler als Validierungsfehler


def test_teil3_wichtigkeit_der_zwilling_wechselt_von_unwichtig_zu_fast_gleich_wichtig():
    def imp(namen):
        _, coef, X = _mse(namen)
        wi = dict.fromkeys("abc", 0.0)
        for j, n in enumerate(namen):
            wi[n] = float(np.mean(np.abs(coef[j] * X[:, j])))
        return np.array([wi["a"], wi["b"], wi["c"]])

    i1, i2 = imp(("a", "c")), imp(("b", "c"))
    assert i1.tolist() == pytest.approx([1, 0, 1], abs=1e-12) and i2.tolist() == pytest.approx([0, 100 / 101, 1], abs=1e-12)
    assert i1[0] + i1[1] == pytest.approx(1) and i2[0] + i2[1] == pytest.approx(100 / 101)                  # die Gruppe stimmt (1 gegen 100/101), der Einzelwert nicht
    # Die Wichtigkeiten (1, 0, 1) sind in exakter Rechnung ein Gleichstand; np.mean liefert sie je Plattform mit einem Unterschied im letzten Bit (auf GitHub 1 gegen 1 - 1e-16,
    # die Rangkorrelation sprang dort von 0 auf -0,5, CI 2026-11-20). Der Rangvergleich gilt darum für auf 12 Stellen gerundete Werte.
    r1, r2 = np.round(i1, 12), np.round(i2, 12)
    assert RK.spearman(r1, r2) == pytest.approx(0.0, abs=1e-12) and spearmanr(r1, r2)[0] == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------------------------------------------------------ Teil 4: Varianzanteil der Klasse und Mengenvergleich


def test_teil4_eta2_und_jaccard():
    w, kl = [1, 2, 4, 5], ["x", "x", "y", "y"]
    assert RA.eta2(w, kl) == pytest.approx(0.9, abs=1e-12)                                                  # SST = 10, SSB = 9
    assert np.isnan(RA.eta2([1, 2, 4, 5], ["x", "x", "x", "x"]))                                           # eine Klasse: nicht definiert
    assert RA.eta2([1, 1, 5, 5], ["x", "x", "y", "y"]) == pytest.approx(1.0)                                # die Klasse macht die ganze Varianz aus
    assert RA.eta2([1, 5, 1, 5], ["x", "x", "y", "y"]) == pytest.approx(0.0, abs=1e-12)                     # keine
    for a_, b_ in (([1, 2, 4, 5], [0, 0, 1, 1]), ([1.0, 3.0, 2.0, 9.0, 4.0, 6.0], [0, 0, 1, 1, 2, 2])):
        grp = [np.array(a_)[np.array(b_) == k] for k in np.unique(b_)]
        f, _ = f_oneway(*grp)
        df_b, df_w = len(grp) - 1, len(a_) - len(grp)
        assert RA.eta2(a_, b_) == pytest.approx(f * df_b / (f * df_b + df_w), abs=1e-12)                    # eta² aus dem F-Wert
    T_ = np.array([True, True, True, True, False])
    V = np.array([False, False, True, True, True])                                                          # Testmenge {1..4}, Validierungsmenge {3, 4, 5}
    assert RA.jaccard(T_, V) == pytest.approx(2 / 5) and (V & ~T_).sum() / V.sum() == pytest.approx(1 / 3) and (T_ & ~V).sum() / T_.sum() == pytest.approx(1 / 2)


# ------------------------------------------------------------------------------------------------------------------ Teil 5: Mittelung über Zufalls-Seeds exakt


def test_teil5_varianz_des_mittels_schrumpft_nur_im_zufalls_seed_anteil():
    d_werte, e_werte = [F(3, 10), F(7, 10)], [F(-1, 5), F(1, 5)]
    for s, soll in ((1, F(2, 25)), (2, F(3, 50)), (4, F(1, 25) + F(1, 25) / 4)):
        werte = [d + sum(es) / s for d in d_werte for es in itertools.product(e_werte, repeat=s)]
        mw = sum(werte) / len(werte)
        var = sum((w - mw) ** 2 for w in werte) / len(werte)
        assert var == F(1, 25) + F(1, 25) / s == soll
    assert float(F(1, 25) + F(1, 25) / 1) == pytest.approx(0.08) and float(F(1, 25) + F(1, 25) / 4) == pytest.approx(0.05)
    for s in (1, 2, 4):                                                                                    # Gleichstand: Anteil 0 oder 1 je Zufalls-Seed, Wahrscheinlichkeit 1/2
        werte = [F(sum(t), s) for t in itertools.product((0, 1), repeat=s)]
        mw = sum(werte) / len(werte)
        assert sum((w - mw) ** 2 for w in werte) / len(werte) == F(1, 4 * s)


# ------------------------------------------------------------------------------------------------------------------ Teil 6: Zählungen


def test_teil6_zaehlungen():
    assert (2 ** 8, math.factorial(8), 2 ** 12, 2 ** 30) == (256, 40320, 4096, 1073741824)
    assert (100 * 12, 300 * 12, 100 * 30, 300 * 30) == (1200, 3600, 3000, 9000)
    assert 4096 / 12 == pytest.approx(341.33, abs=0.01) and 2 ** 30 / 30 == pytest.approx(35.79e6, rel=1e-3)   # Gleichstand der Kosten: K = 341,3 (342 ist die erste größere ganze Zahl), N = 30 bei etwa 35,8 Millionen
    assert math.ceil(4096 / 12) == 342
    assert math.comb(30, 5) == 142506 and 18 * 60 == 1080
    sys.path.insert(0, str(ROOT / "tools"))
    import rsd_make_rashomon as M
    liste = M.modell_liste()
    assert len(liste) == 60 and [sum(1 for k, _ in liste if k == c) for c in ("gbm", "rf", "mlp", "lin")] == [24, 18, 12, 6]


# ------------------------------------------------------------------------------------------------------------------ Teil 7: Datenwert von Hand, drei Punkte (die Prüfmenge dreht die Rangfolge)

Z7, Y7 = [[0], [2], [5]], [1, 4, 2]
TA = ([[0.5], [0.5]], [0, 2])
TB = ([[3], [3]], [4, 3])


def test_teil7_nutzen_datenwerte_und_ranglage_drehen_sich():
    uA = zahlen_spiel(Z7, Y7, *TA)
    uB = zahlen_spiel(Z7, Y7, *TB)
    assert uA.tolist() == pytest.approx([-2, -1, -10, -1, -2, -1, -10, -1], abs=1e-12)                    # Bitmaske: leer, {1}, {2}, {1,2}, {3}, {1,3}, {2,3}, {1,2,3} (Plan: nach Größe geordnet)
    assert uB.tolist() == pytest.approx([-25 / 2, -13 / 2, -1 / 2, -1 / 2, -5 / 2, -5 / 2, -1 / 2, -1 / 2], abs=1e-12)
    pa, pb = D.shapley_aus_u(uA, 3), D.shapley_aus_u(uB, 3)
    assert pa.tolist() == pytest.approx([5, -4, 0], abs=1e-12) and pb.tolist() == pytest.approx([2, 6, 4], abs=1e-12)
    assert pa.sum() == pytest.approx(1) and pb.sum() == pytest.approx(12)                                  # Effizienz
    assert RK.spearman(pa, pb) == pytest.approx(-1.0, abs=1e-12) and spearmanr(pa, pb)[0] == pytest.approx(-1.0, abs=1e-12)    # Ränge (3, 1, 2) gegen (1, 3, 2), Summe d^2 = 8
    assert (int(np.argmax(pa)), int(np.argmax(pb))) == (0, 1)                                              # der beste Punkt wechselt von P1 zu P2
    assert D.loo(uA, 3).tolist() == pytest.approx([9, 0, 0], abs=1e-12) and D.loo(uB, 3).tolist() == pytest.approx([0, 2, 0], abs=1e-12)    # zwei Gleichstände: kein Rang
    assert np.isnan(RK.spearman(D.loo(uA, 3), np.array([1.0, 1.0, 1.0])))                                 # konstanter Vektor: nicht definiert
    uA7 = uA.copy()
    uA7[0] += 7
    assert (D.shapley_aus_u(uA7, 3) - pa).tolist() == pytest.approx([-7 / 3] * 3, abs=1e-12)               # v(leer) +7: jeder Wert um -7/3, keine Rangfolge
    assert D.shapley_reihenfolgen(uA, 3).tolist() == pytest.approx(pa.tolist(), abs=1e-12)
    assert D.shapley_reihenfolgen(uB, 3).tolist() == pytest.approx(pb.tolist(), abs=1e-12)
