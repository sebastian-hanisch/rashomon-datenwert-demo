"""Claims: jede Zahl der README (Tabelle „Zahl → Test“) wird hier aus den eingefrorenen Daten über dieselben Auswertungsfunktionen wie in der App nachgerechnet.

Zählt über das GANZE Raster (18 Historien, 600 bzw. 150 Trainingsmengen), nie über eine einzelne Zelle. `nahe` heißt: die README-Zahl steht auf die genannte Stelle gerundet
(Abstand höchstens eine halbe Einheit der letzten Stelle). Die Neurechnung der Rashomon-Dateien mit scikit-learn prüft `tests/test_frozen.py`; Datenwert-Zählungen werden dort für
die ersten Trainingsmengen live nachgerechnet."""

import numpy as np
import pytest

import rsd_constants as C
import rsd_evaluation as ev
import rsd_rashomon as RA
import rsd_tables as T


def nahe(x, soll, einheit=0.01):
    return abs(float(x) - soll) <= einheit / 2 + 1e-9


# ------------------------------------------------------------------------------------------------------------------ Rashomon (18 Historien, 60 Modelle je Historie)


@pytest.mark.parametrize("eps, median, lo, hi, summe, klassen", [
    (0.05, 9, 4, 21, 177, [44, 0, 128, 5]),
    (0.10, 26.5, 13, 38, 462, [191, 39, 178, 54]),
    (0.15, 38.5, 30, 46, 680, [281, 111, 193, 95]),
])
def test_r1_r2_menge_groesse_und_klassen(R_alle, eps, median, lo, hi, summe, klassen):
    z = RA.zusammenfassung(R_alle, eps)
    assert len(z["groessen"]) == 18
    assert (float(np.median(z["groessen"])), int(z["groessen"].min()), int(z["groessen"].max()), int(z["groessen"].sum())) == (median, lo, hi, summe)
    assert z["klassen"].tolist() == klassen


def test_r2_bei_5_prozent_fast_nur_netze_und_boosting_nie_wald(R_alle):
    z = RA.zusammenfassung(R_alle, 0.05)
    assert z["klassen"][2] == 128 and z["klassen"][0] == 44 and z["klassen"][1] == 0 and z["klassen"].sum() == 177
    assert [int(R_[np.argmin(R_[:, 1]), 0]) for R_ in R_alle] == [2] * 18                       # das beste Modell ist in 18 von 18 Historien ein Netz


@pytest.mark.parametrize("eps, gl, n_gl, vk, n_vk, kleinster, vk_h, vk_lo, vk_hi", [
    (0.05, 0.98, 561, 0.84, 401, 0.60, 0.81, 0.60, 0.96),
    (0.10, 0.97, 2038, 0.85, 4022, 0.31, 0.86, 0.71, 0.96),
    (0.15, 0.95, 3627, 0.84, 9116, 0.20, 0.84, 0.68, 0.92),
])
def test_r3_rangkorrelation_gleiche_und_verschiedene_klassen(R_alle, eps, gl, n_gl, vk, n_vk, kleinster, vk_h, vk_lo, vk_hi):
    z = RA.zusammenfassung(R_alle, eps)
    assert (len(z["gleich"]), len(z["verschieden"])) == (n_gl, n_vk)
    assert nahe(np.mean(z["gleich"]), gl) and nahe(np.mean(z["verschieden"]), vk)
    assert nahe(min(z["gleich"].min(), z["verschieden"].min()), kleinster)
    assert nahe(np.nanmean(z["verschieden_h"]), vk_h) and nahe(np.nanmin(z["verschieden_h"]), vk_lo) and nahe(np.nanmax(z["verschieden_h"]), vk_hi)
    assert np.mean(z["verschieden"]) < np.mean(z["gleich"])                                    # zwischen den Klassen kleiner als innerhalb: in diesem Mittel über 18 Historien


def test_r3_zwischen_klassen_kleiner_als_innerhalb_je_historie_gezaehlt(R_alle):
    for eps, definiert in ((0.05, 9), (0.10, 18), (0.15, 18)):                                    # bei 5 % haben nur 9 Historien Modelle aus mindestens zwei Klassen und Paare in beiden Gruppen
        z = RA.zusammenfassung(R_alle, eps)
        ok = np.isfinite(z["gleich_h"]) & np.isfinite(z["verschieden_h"])
        assert int(ok.sum()) == definiert and int((z["verschieden_h"][ok] < z["gleich_h"][ok]).sum()) == definiert


def test_r3_permutationswichtigkeit_und_validierungsmenge(R_alle):
    zp = RA.zusammenfassung(R_alle, 0.10, 0, True, 1)
    assert nahe(np.mean(zp["gleich"]), 0.98) and nahe(np.mean(zp["verschieden"]), 0.94)
    for eps, vk, gl, kl in ((0.05, 0.81, 0.97, 0.31), (0.10, 0.82, 0.96, 0.26), (0.15, 0.83, 0.95, 0.20)):
        zv = RA.zusammenfassung(R_alle, eps, 1)
        assert nahe(np.mean(zv["verschieden"]), vk) and nahe(np.mean(zv["gleich"]), gl) and nahe(min(zv["gleich"].min(), zv["verschieden"].min()), kl)


def test_r4_r5_art_anteil_je_klasse_und_varianzanteil(R_alle):
    z10 = RA.zusammenfassung(R_alle, 0.10)
    assert [round(float(v), 2) for v in z10["art_klasse"]] == [0.37, 0.37, 0.53, 0.53]
    z15 = RA.zusammenfassung(R_alle, 0.15)
    assert [round(float(v), 2) for v in z15["art_klasse"]] == [0.36, 0.35, 0.53, 0.53]
    assert nahe(z10["art_klasse"][2] - z10["art_klasse"][0], 0.16)                              # Netz minus Boosting
    for eps, mean, lo, hi, n in ((0.05, 0.94, 0.53, 1.00, 9), (0.10, 0.87, 0.37, 0.99, 18), (0.15, 0.85, 0.44, 0.97, 18)):
        e = RA.zusammenfassung(R_alle, eps)["eta2"]
        e = e[np.isfinite(e)]
        assert len(e) == n and nahe(e.mean(), mean) and nahe(e.min(), lo) and nahe(e.max(), hi)


def test_r7_rang1_in_der_10_prozent_menge(R_alle):
    assert RA.zusammenfassung(R_alle, 0.10)["rang1"].tolist() == [225, 230, 7]


def test_r7_rang1_nach_klasse_und_messart_summe_verdeckt_die_klasse(R_alle):
    """Rang 1 (Art, Vorlauf, anderes) je Klasse in der 10-%-Menge: die ausgeglichene Summe 225 / 230 / 7 besteht aus zwei Lagern (Bäume: Vorlauf, Netz und linear: Art); Zeilen Boosting, Wald, Netz, linear."""
    z = RA.zusammenfassung(R_alle, 0.10)
    assert z["rang1_klasse"].tolist() == [[16, 172, 3], [4, 31, 4], [161, 17, 0], [44, 10, 0]]
    assert z["rang1_klasse"].sum(0).tolist() == z["rang1"].tolist() and z["rang1_klasse"].sum(1).tolist() == z["klassen"].tolist()
    zp = RA.zusammenfassung(R_alle, 0.10, 0, True, 1)                                              # Permutationswichtigkeit: andere Zählung
    assert zp["rang1"].tolist() == [176, 286, 0]
    assert zp["rang1_klasse"].tolist() == [[0, 191, 0], [0, 39, 0], [156, 22, 0], [20, 34, 0]]
    ev_k = ev.klasse_stats(ev.Settings())                                                          # dieselbe Zählung auf dem Weg der App
    assert ev_k["rang1_klasse"].tolist() == z["rang1_klasse"].tolist() and ev_k["rang1"].tolist() == [225, 230, 7]


def test_r7_anderes_ist_zoll_und_das_gewicht_steht_nie_vorn(R_alle):
    zoll = gewicht = andere = 0
    for art in (0, 1):
        for R_ in R_alle:
            ok = RA.menge(R_, 0.10)
            top = np.argmax(RA.wichtigkeit(R_, art)[ok], axis=1)
            if art == 0:
                zoll += int((top == 2).sum())
                andere += int(((top != 0) & (top != 4)).sum())
            gewicht += int((top == 5).sum())
    assert zoll == 7 == andere and gewicht == 0                                                    # Merkmale: 0 Art, 1 Kunde, 2 Zoll, 3 Wochenende, 4 Vorlauf, 5 Gewicht


def test_r2_bestes_modell_nach_validierungsfehler_ist_nicht_immer_ein_netz(R_alle):
    """Nach Testfehler ist das beste Modell in 18 von 18 Historien ein Netz (`test_r2_bei_5_prozent_*`); nach Validierungsfehler in 14, in den übrigen vier (Historien 2, 9, 14, 17) Boosting."""
    klassen = [int(R_[np.argmin(R_[:, 3]), 0]) for R_ in R_alle]
    assert klassen.count(2) == 14 and [i + 1 for i, k in enumerate(klassen) if k == 0] == [2, 9, 14, 17] and klassen.count(0) == 4 and set(klassen) == {0, 2}


def test_r3_minimum_der_rangkorrelation_sinkt_mit_mehr_historien_bei_10_und_15_prozent(R_alle):
    """Kleinster Wert über alle Paare (gleiche und verschiedene Klassen), erste neun Historien gegen alle 18: bei 10 % 0,49 gegen 0,31, bei 5 % bleibt es 0,60, bei 15 % 0,49 gegen 0,20."""
    def minimum(rs, eps):
        z = RA.zusammenfassung(rs, eps)
        return min(z["gleich"].min(), z["verschieden"].min())
    for eps, neun, alle in ((0.05, 0.60, 0.60), (0.10, 0.49, 0.31), (0.15, 0.49, 0.20)):
        assert nahe(minimum(R_alle[:9], eps), neun) and nahe(minimum(R_alle, eps), alle), eps


def test_r3_anteil_der_paare_verschiedener_klassen_unter_0_7_bei_10_prozent(R_alle):
    v = RA.zusammenfassung(R_alle, 0.10)["verschieden"]
    assert len(v) == 4022 and int((v < 0.7).sum()) == 535 and round(100 * float((v < 0.7).mean())) == 13


def test_regler_toleranz_reicht_von_2_bis_20_prozent_in_schritten_von_1():
    assert C.TOL_PROZENT == tuple(range(2, 21)) and C.DEFAULT_TOL == 10                          # die Befunde und Tests nennen nur 5, 10 und 15 %


def test_wahrheit_je_funktional_produktterm_der_linearen_modelle(R_alle):
    """Die sechs linearen Modelle: Gitterpositionen 54 bis 56 ohne, 57 bis 59 mit dem Produktterm Art x Vorlauf (tools/rsd_make_rashomon.py); in der 10-%-Menge haben 36 der 54 linearen Modelle ihn."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import rsd_make_rashomon as M
    lin = M.modell_liste()[54:60]
    assert [(kl, hp["inter"]) for kl, hp in lin] == [("lin", False)] * 3 + [("lin", True)] * 3 and [hp["alpha"] for _, hp in lin] == [0.1, 1.0, 10.0] * 2
    for eps, n_lin, n_prod in ((0.05, 5, 5), (0.10, 54, 36), (0.15, 95, 53)):
        m = [RA.menge(R_, eps) & (R_[:, 0] == 3) for R_ in R_alle]
        assert sum(int(x.sum()) for x in m) == n_lin and sum(int((x & (R_[:, 16] >= 57)).sum()) for x, R_ in zip(m, R_alle)) == n_prod, eps
    assert all(int(R_[i, 16]) == 54 + j for R_ in R_alle for j, i in enumerate(np.flatnonzero(R_[:, 0] == 3)))      # die Positionen 54 bis 59 sind die linearen Modelle jeder Historie


def test_wahrheit_je_funktional_ueber_18_historien_und_lineare_modelle_in_der_menge(bundle, R_alle):
    mean, lo, hi, art_vorn = ev.wahrheit_art_spanne()
    assert nahe(mean, 0.54) and nahe(lo, 0.49) and nahe(hi, 0.57) and art_vorn == 17            # Rang 1 der Wahrheit je Funktional ist die Art in 17 von 18 Historien
    lin = sum(int((RA.menge(R_, 0.10) & (R_[:, 0] == 3)).sum()) for R_ in R_alle)
    assert lin == 54 and 6 * 18 == 108


@pytest.mark.parametrize("eps, mean, se, lo, hi, falsch, fehlt, med_val", [
    (0.05, 0.35, 0.03, 0.20, 0.52, 0.47, 0.39, 10.5),
    (0.10, 0.60, 0.04, 0.29, 0.87, 0.21, 0.25, 25.0),
    (0.15, 0.76, 0.03, 0.46, 0.94, 0.11, 0.15, 37.5),
])
def test_r6_menge_nach_test_gegen_validierung_jaccard(R_alle, eps, mean, se, lo, hi, falsch, fehlt, med_val):
    j, f, fe = RA.jaccard_je_historie(R_alle, eps)
    assert len(j) == 18 and int((j < 1).sum()) == 18                                           # kleiner als 1 in 18 von 18 Historien
    assert nahe(j.mean(), mean) and nahe(ev.se(j), se) and nahe(j.min(), lo) and nahe(j.max(), hi)
    assert nahe(f.mean(), falsch) and nahe(fe.mean(), fehlt)
    assert float(np.median([RA.menge(r, eps, 1).sum() for r in R_alle])) == med_val


# ------------------------------------------------------------------------------------------------------------------ Datenwert (a): Prüfmenge und Modell (150 Trainingsmengen)


@pytest.mark.parametrize("modell, ms_rho, ms_l2, ms_best", [
    ("nn1", (0.49, 0.85, 0.96), (0.82, 0.31, 0.10), (0.22, 0.59, 0.83)),
    ("ridge1", (0.40, 0.85, 0.97), (0.87, 0.29, 0.11), (0.19, 0.59, 0.86)),
])
def test_d1_pruefmenge_rangkorrelation_betrag_und_bester_punkt(modell, ms_rho, ms_l2, ms_best):
    for m, rho, l2, best in zip(C.MS, ms_rho, ms_l2, ms_best):
        v = ev.verteilung_a(modell, m)
        assert v["n"] == 150 and nahe(v["mean"], rho) and nahe(v["l2"], l2) and nahe(v["best"], best)
    assert all(ev.verteilung_a(mo, m)["se"] <= 0.05 for mo in C.MODELLE_A for m in C.MS)           # Standardfehler höchstens 0,05
    assert ev.verteilung_a("nn1", 10)["se"] < 0.04 and ev.verteilung_a("nn1", 1000)["se"] < 0.01
    assert ev.verteilung_a("nn1", 10)["loo_undef"] == 0                                           # in allen 150 Mengen definiert; Gleichstände trotzdem möglich


def test_d1_leave_one_out_der_trainingspunkte_ist_unruhiger():
    assert nahe(ev.verteilung_a("nn1", 10)["loo_mean"], 0.20) and nahe(ev.verteilung_a("ridge1", 10)["loo_mean"], 0.27)
    for mo in C.MODELLE_A:
        assert ev.verteilung_a(mo, 10)["loo_mean"] < ev.verteilung_a(mo, 10)["mean"]


def test_d2_modellwechsel_bei_1000_pruefzeilen():
    w = ev.modellwechsel()
    assert w["n_paare"] == 15 and w["n_mengen"] == 150
    assert nahe(w["rho"][0], 0.82) and nahe(w["rho"][1], 0.95) and nahe(w["best"][0], 0.39) and nahe(w["best"][1], 0.84) and nahe(w["worst"][0], 0.84) and nahe(w["worst"][1], 0.97)
    ps = T.load().dw["a"]["paare"]
    rho = {(p["a"], p["b"]): np.nanmean(np.array([np.nan if v is None else v for v in p["rho"]], float)) for p in ps}
    ridge = [v for (a, b), v in rho.items() if a.startswith("ridge") and b.startswith("ridge")]
    uebrige = [v for (a, b), v in rho.items() if not (a.startswith("ridge") and b.startswith("ridge"))]
    assert len(ridge) == 3 and len(uebrige) == 12 and nahe(np.mean(ridge), 0.93) and nahe(np.mean(uebrige), 0.86)
    gl = [np.nanmean(np.array([np.nan if v is None else v for v in p["rho_gleichgut"]], float)) for p in ps]
    n_gl = [sum(v is not None for v in p["rho_gleichgut"]) for p in ps]
    assert nahe(min(gl), 0.83) and nahe(max(gl), 0.96) and (min(n_gl), max(n_gl)) == (13, 105)       # nur Mengen, in denen beide Modelle höchstens 10 % im Fehler auseinander liegen


# ------------------------------------------------------------------------------------------------------------------ Datenwert (b): verfälschter Punkt (600 Trainingsmengen)


@pytest.mark.parametrize("modell, dw, diffs, zs", [
    ("nn1", (0.76, 0.80, 0.81), (0.03, 0.08, 0.09), (1.9, 5.0, 5.6)),
    ("ridge1", (0.74, 0.79, 0.80), (0.01, 0.07, 0.08), (0.8, 4.2, 4.6)),
])
def test_d3_vier_rauschbreiten_datenwert_gegen_residuum(modell, dw, diffs, zs):
    for m, a, d, z in zip(C.MS, dw, diffs, zs):
        t = ev.trefferzahlen(C.SHIFTS[2], modell, m)
        assert t["n"] == 600 and abs(t["dw"] - a) <= 0.0051 and nahe(t["diff"], d) and abs(t["diff"] / t["diff_se"] - z) <= 0.06
        assert nahe(t["res1"], 0.72) and nahe(t["res10"], 0.73) and nahe(t["dw_se"], 0.02, 0.01)
    assert ev.trefferzahlen(C.SHIFTS[2], modell, 1000)["dw"] > 0.125 * 6                              # weit über dem Zufall (12,5 %)


def test_d3_leave_one_out_der_trainingspunkte_bei_vier_rauschbreiten():
    assert [round(ev.trefferzahlen(C.SHIFTS[2], "nn1", m)["loo"], 2) for m in C.MS] == [0.49, 0.78, 0.83]
    assert [round(ev.trefferzahlen(C.SHIFTS[2], "ridge1", m)["loo"], 2) for m in C.MS] == [0.52, 0.67, 0.71]


@pytest.mark.parametrize("modell, dw, diffs", [("nn1", (0.32, 0.39, 0.39), (-0.05, 0.02, 0.02)), ("ridge1", (0.34, 0.36, 0.38), (-0.04, -0.02, 0.01))])
def test_d4_zwei_rauschbreiten_kein_vorsprung(modell, dw, diffs):
    for m, a, d in zip(C.MS, dw, diffs):
        t = ev.trefferzahlen(C.SHIFTS[1], modell, m)
        assert abs(t["dw"] - a) <= 0.0051 and abs(t["diff"] - d) <= 0.0051
        assert t["diff"] / t["diff_se"] < 2                                                      # nie mehr als zwei Standardfehler vor dem Residuum
    assert nahe(ev.trefferzahlen(C.SHIFTS[1], modell, 100)["res1"], 0.37) and nahe(ev.trefferzahlen(C.SHIFTS[1], modell, 100)["res10"], 0.36, 0.01)


def test_d4_vorsprung_nur_ab_100_pruefzeilen_und_vier_rauschbreiten():
    """Über alle 2 Modelle x 3 Prüfzeilengrößen x 2 Verfälschungen: Vorsprung von mehr als zwei Standardfehlern genau in vier von zwölf Zellen (vier Rauschbreiten, m = 100 und 1000)."""
    n_vorn = 0
    for sh in (C.SHIFTS[2], C.SHIFTS[1]):
        for mo in C.MODELLE_B:
            for m in C.MS:
                t = ev.trefferzahlen(sh, mo, m)
                n_vorn += t["diff"] / t["diff_se"] > 2
    assert n_vorn == 4


def test_d5_datenauswahl_zaehlung_ueber_600_trainingsmengen():
    a = ev.datenauswahl_zaehlung(C.SHIFTS[2], "nn1", 100)
    assert nahe(a["alle"], 1.41, 0.01) and nahe(a["dw"], 0.93) and nahe(a["orakel"], 0.95) and nahe(a["zufall"], 1.42) and nahe(a["dw_besser_als_alle"], 0.99)
    r = ev.datenauswahl_zaehlung(C.SHIFTS[2], "ridge1", 100)
    assert nahe(r["alle"], 0.84, 0.01) and nahe(r["dw"], 0.68) and nahe(r["orakel"], 0.69) and nahe(r["dw_besser_als_alle"], 0.86)
    k = ev.datenauswahl_zaehlung(C.SHIFTS[0], "nn1", 100)                                          # Kontrolle ohne Verfälschung
    assert nahe(k["alle"], 0.93) and nahe(k["dw"], 0.80) and nahe(k["dw_besser_als_alle"], 0.91)
    assert a["dw"] < a["alle"] and a["zufall"] > a["dw"]


# ------------------------------------------------------------------------------------------------------------------ Datenwert (c): Schätzer


def test_d6_schaetzer_bei_12_punkten_gegen_exakt():
    for modell, a100, a300, ab in (("nn1", 0.96, 0.98, 0.87), ("ridge1", 0.90, 0.95, 0.84)):
        z100, z300 = ev.schaetzer_zaehlung(modell, 12, 100), ev.schaetzer_zaehlung(modell, 12, 300)
        assert z100["n"] == 60 and nahe(z100["est_gegen_exakt"], a100) and nahe(z300["est_gegen_exakt"], a300) and nahe(z100["exakt_ab"], ab)
        assert z100["est_gegen_exakt"] > z100["exakt_ab"]                                          # der Schätzfehler bei K = 100 ist kleiner als die Streuung durch die Prüfmenge
    assert ev.schaetzer_zaehlung("nn1", 12, 10)["est_gegen_exakt"] < ev.schaetzer_zaehlung("nn1", 12, 300)["est_gegen_exakt"]


def test_d7_schaetzer_bei_30_punkten():
    n1, r1 = ev.schaetzer_zaehlung("nn1", 30, 100), ev.schaetzer_zaehlung("ridge1", 30, 100)
    assert n1["n"] == 30 and nahe(n1["treffer"], 0.65) and nahe(r1["treffer"], 0.60)
    assert nahe(ev.schaetzer_zaehlung("nn1", 30, 300)["treffer"], 0.68) and nahe(ev.schaetzer_zaehlung("ridge1", 30, 300)["treffer"], 0.68)
    g = n1["gegen"]
    assert nahe(g["ridge1"], 0.55) and nahe(g["ridge10"], 0.50) and nahe(g["nn1"], 0.43)
    assert n1["treffer"] > 2 / 30 * 5                                                              # weit über dem Zufall (6,7 %)
    assert ev.schaetzer_zaehlung("nn1", 30, 30)["treffer"] is None                                 # nur K = 100 und 300 vorgerechnet


def test_zaehlungen_der_kosten():
    s = ev.Settings(k=100, n_punkte=12)
    sl = ev.schaetzer_lauf(s)
    assert (sl.abrufe, sl.abrufe_exakt) == (1200, 4096) and ev.schaetzer_lauf(ev.Settings(k=300, n_punkte=30)).abrufe == 9000
