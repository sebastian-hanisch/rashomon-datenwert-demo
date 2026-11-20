"""Erzeugt die vorgerechneten Datenwert-Zählungen (data/rsd_datenwert.json) oder prüft sie gegen eine Neurechnung (--check, drei Trainingsmengen je Abschnitt).

Der Tab Datenwert zeigt live eine einzelne Trainingsmenge; die Verteilungen über viele Trainingsmengen sind hier vorgerechnet (reines NumPy, kein scikit-learn nötig).
Abschnitt a (8 Trainingspunkte, 150 Trainingsmengen, Daten-Zufalls-Seeds 0 bis 149, zwei unabhängige Prüfmengen A und B mit je 1000 Zeilen, nested für m = 10, 100, 1000):
  Rangkorrelation, relativer L2-Abstand und gleicher bester Punkt der Datenwerte zwischen A und B je Modell; Leave-one-out; Wechsel des Modells (15 Paare, m = 1000).
Abschnitt b (8 Trainingspunkte, 600 Trainingsmengen mit den Daten-Zufalls-Seeds 5000 bis 5599; ein Punkt je Menge im Label um +2,0 (vier Rauschbreiten) bzw. +1,0 (zwei) verfälscht,
  saubere Prüflabels, Prüfmengen 600000 + 2 sd): Anteil der Mengen, in denen der verfälschte Punkt den niedrigsten Wert hat (Gleichstand zählt 1 / Zahl der Gleichstände), für
  Datenwert und Leave-one-out der Trainingspunkte je Modell (nn1, ridge1) und m, dazu mein Gegenverfahren ohne Prüfmenge (größtes Residuum im Ridge auf den anderen 7 Punkten,
  alpha 1 und 10); Datenauswahl (Fehler auf 3000 Referenzzeilen nach Weglassen des Punkts mit dem niedrigsten Wert).
Abschnitt c (Schätzer): N = 12 exakt vergleichbar (60 Trainingsmengen, Prüfmenge A und B mit je 100 Zeilen), N = 30 (30 Trainingsmengen, zwei Punkte um +2,0 verfälscht, 100 saubere
  Prüfzeilen, kein exakter Wert möglich, 2^30 Koalitionen).
Aufruf (im Ordner der Demo): python tools/rsd_make_datenwert.py --write | --check"""

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import rsd_datenwert as D  # noqa: E402
import rsd_generator as G  # noqa: E402
import rsd_rank as R  # noqa: E402
from rsd_models import MODELLE, design, distanzen, vorhersage  # noqa: E402

DATA = ROOT / "data"
MS = (10, 100, 1000)
N_A, S_A = 8, 150
S_B, SHIFTS = 600, (2.0, 1.0)
MODELLE_B = ("nn1", "ridge1")
K_LISTE = (10, 30, 100, 300)


def r4(x):
    return round(float(x), 5)


def abschnitt_a(n_sets=S_A, log=print):
    rho = {mo: {m: [] for m in MS} for mo in MODELLE}
    l2 = {mo: {m: [] for m in MS} for mo in MODELLE}
    best = {mo: {m: [] for m in MS} for mo in MODELLE}
    looro = {mo: {m: [] for m in MS} for mo in MODELLE}
    paar_rho = {(a, b): [] for a, b in itertools.combinations(MODELLE, 2)}
    paar_best = {k: [] for k in paar_rho}
    paar_worst = {k: [] for k in paar_rho}
    paar_gleich = {k: [] for k in paar_rho}
    fehler_voll = {mo: [] for mo in MODELLE}
    for sd in range(n_sets):
        X, y = G.daten(N_A, sd)
        Z = design(X)
        XA, yA = G.daten(1000, 100000 + 2 * sd)
        XB, yB = G.daten(1000, 100001 + 2 * sd)
        ZA, ZB = design(XA), design(XB)
        phis = {}
        for mo in MODELLE:
            for m in MS:
                uA = D.nutzen_tabelle(mo, Z, y, ZA[:m], yA[:m])
                uB = D.nutzen_tabelle(mo, Z, y, ZB[:m], yB[:m])
                pa, pb = D.shapley_aus_u(uA, N_A), D.shapley_aus_u(uB, N_A)
                rho[mo][m].append(R.spearman(pa, pb))
                l2[mo][m].append(R.rel_l2(pb, pa))
                best[mo][m].append(float(np.argmax(pa) == np.argmax(pb)))
                looro[mo][m].append(R.spearman(D.loo(uA, N_A), D.loo(uB, N_A)))
                if m == 1000:
                    phis[mo] = pa
                    fehler_voll[mo].append(-uA[-1])
        for a, b in paar_rho:
            paar_rho[(a, b)].append(R.spearman(phis[a], phis[b]))
            paar_best[(a, b)].append(float(np.argmax(phis[a]) == np.argmax(phis[b])))
            paar_worst[(a, b)].append(float(np.argmin(phis[a]) == np.argmin(phis[b])))
            fa, fb = fehler_voll[a][-1], fehler_voll[b][-1]
            paar_gleich[(a, b)].append(R.spearman(phis[a], phis[b]) if abs(fa - fb) <= 0.10 * min(fa, fb) else np.nan)
        if sd % 30 == 29:
            log(f"  a: {sd + 1} Trainingsmengen")
    return {
        "n_mengen": n_sets, "modelle": list(MODELLE), "ms": list(MS),
        "rho": {mo: {str(m): [r4(v) for v in rho[mo][m]] for m in MS} for mo in MODELLE},
        "l2": {mo: {str(m): [r4(v) for v in l2[mo][m]] for m in MS} for mo in MODELLE},
        "best": {mo: {str(m): [r4(v) for v in best[mo][m]] for m in MS} for mo in MODELLE},
        "loo_rho": {mo: {str(m): [None if np.isnan(v) else r4(v) for v in looro[mo][m]] for m in MS} for mo in MODELLE},
        "paare": [{"a": a, "b": b, "rho": [None if np.isnan(v) else r4(v) for v in paar_rho[(a, b)]], "best": [r4(v) for v in paar_best[(a, b)]],
                   "worst": [r4(v) for v in paar_worst[(a, b)]], "rho_gleichgut": [None if np.isnan(v) else r4(v) for v in paar_gleich[(a, b)]]} for a, b in paar_rho],
    }


def abschnitt_b(n_sets=S_B, log=print):
    ref_X, ref_y = G.daten(3000, 650001)
    Zref = design(ref_X)
    Dref = None
    out = {}
    for shift in (2.0, 1.0, 0.0):
        hit = {mo: {m: [] for m in MS} for mo in MODELLE_B}
        hit_loo = {mo: {m: [] for m in MS} for mo in MODELLE_B}
        res1, res10 = [], []
        aus = {mo: {m: {"alle": [], "dw": [], "loo": [], "residuum": [], "zufall": [], "orakel": []} for m in MS} for mo in MODELLE_B}
        for sd in range(n_sets):
            c = int(np.random.default_rng(777000 + sd).integers(8))
            X, y0 = G.daten(8, 5000 + sd)
            yv = y0.copy()
            yv[c] += shift
            Z = design(X)
            XA, yA = G.daten(1000, 600000 + 2 * sd)
            ZA = design(XA)
            r1, r10 = D.residuen("ridge1", Z, yv), D.residuen("ridge10", Z, yv)
            if shift > 0:
                res1.append(float(np.argmax(r1) == c))
                res10.append(float(np.argmax(r10) == c))
            zuf = int(np.random.default_rng(888000 + sd).integers(8))
            for mo in MODELLE_B:
                Dm = distanzen(Z, Zref) if mo == "nn1" else None
                for m in MS:
                    u = D.nutzen_tabelle(mo, Z, yv, ZA[:m], yA[:m])
                    phi, lo = D.shapley_aus_u(u, 8), D.loo(u, 8)
                    if shift > 0:
                        hit[mo][m].append(D.p_niedrigster(phi, c))
                        hit_loo[mo][m].append(D.p_niedrigster(lo, c))
                    if shift in (2.0, 0.0):
                        def fehler(entfernt):
                            idx = np.array([i for i in range(8) if i != entfernt]) if entfernt is not None else np.arange(8)
                            return float(np.mean((ref_y - vorhersage(mo, Z, yv, idx, Zref, Dm)) ** 2))
                        a = aus[mo][m]
                        a["alle"].append(fehler(None))
                        a["dw"].append(fehler(int(np.argmin(phi))))
                        a["loo"].append(fehler(int(np.argmin(lo))))
                        a["residuum"].append(fehler(int(np.argmax(r1))))
                        a["zufall"].append(fehler(zuf))
                        a["orakel"].append(fehler(c))
            if sd % 200 == 199:
                log(f"  b (+{shift}): {sd + 1} Trainingsmengen")
        if shift > 0:
            out[f"shift{shift:g}"] = {
                "n_mengen": n_sets, "res1": [r4(v) for v in res1], "res10": [r4(v) for v in res10],
                "datenwert": {mo: {str(m): [r4(v) for v in hit[mo][m]] for m in MS} for mo in MODELLE_B},
                "loo": {mo: {str(m): [r4(v) for v in hit_loo[mo][m]] for m in MS} for mo in MODELLE_B},
            }
        if shift in (2.0, 0.0):
            out[f"auswahl{shift:g}"] = {mo: {str(m): {k: r4(np.mean(v)) for k, v in aus[mo][m].items()} | {"dw_besser_als_alle": r4(np.mean(np.array(aus[mo][m]["dw"]) < np.array(aus[mo][m]["alle"])))}
                                             for m in MS} for mo in MODELLE_B}
    return out


def abschnitt_c(n12=60, n30=30, log=print):
    res = {"n12": {}, "n30": {}}
    for mo in MODELLE_B:
        acc = {K: {"est_gegen_exakt": [], "zwei_laeufe": [], "niedrigster": []} for K in K_LISTE}
        ab, exakt_rho = [], []
        for sd in range(n12):
            X, y = G.daten(12, sd)
            Z = design(X)
            XA, yA = G.daten(100, 200000 + 2 * sd)
            XB, yB = G.daten(100, 200001 + 2 * sd)
            uA = D.nutzen_tabelle(mo, Z, y, design(XA), yA)
            uB = D.nutzen_tabelle(mo, Z, y, design(XB), yB)
            pa = D.shapley_aus_u(uA, 12)
            exakt_rho.append(R.spearman(pa, D.shapley_aus_u(uB, 12)))
            for K in K_LISTE:
                e1 = D.schaetzer_aus_u(uA, 12, D.reihenfolgen(12, K, 31000 + sd))
                e2 = D.schaetzer_aus_u(uA, 12, D.reihenfolgen(12, K, 32000 + sd))
                acc[K]["est_gegen_exakt"].append(R.spearman(e1, pa))
                acc[K]["zwei_laeufe"].append(R.spearman(e1, e2))
                acc[K]["niedrigster"].append(float(np.argmin(e1) == np.argmin(pa)))
        res["n12"][mo] = {"exakt_A_gegen_B": r4(R.nanmean(np.array(exakt_rho))), "n_mengen": n12,
                          "K": {str(K): {k: r4(R.nanmean(np.array(v))) for k, v in acc[K].items()} for K in K_LISTE}}
        log(f"  c N = 12 {mo}")
        # N = 30: zwei verfälschte Punkte
        treff = {K: [] for K in (100, 300)}
        lauf = {K: [] for K in (100, 300)}
        gegen = {"ridge1": [], "ridge10": [], "nn1": []}
        for sd in range(n30):
            rng = np.random.default_rng(555000 + sd)
            cs = rng.choice(30, 2, replace=False)
            X, y = G.daten(30, 300 + sd)
            yv = y.copy()
            yv[cs] += 2.0
            Z = design(X)
            XT, yT = G.daten(100, 400000 + sd)
            ZT = design(XT)
            for K in (100, 300):
                e1 = D.schaetzer(mo, Z, yv, ZT, yT, D.reihenfolgen(30, K, 41000 + sd))
                e2 = D.schaetzer(mo, Z, yv, ZT, yT, D.reihenfolgen(30, K, 42000 + sd))
                treff[K].append(D.anteil_unter_niedrigsten(e1, cs.tolist(), 2))
                lauf[K].append(R.spearman(e1, e2))
            if mo == MODELLE_B[0]:
                for g in gegen:
                    r = D.residuen(g, Z, yv)
                    gegen[g].append(D.anteil_unter_niedrigsten(-r, cs.tolist(), 2))
        res["n30"][mo] = {"n_mengen": n30, "treffer": {str(K): r4(np.mean(treff[K])) for K in treff}, "zwei_laeufe": {str(K): r4(R.nanmean(np.array(lauf[K]))) for K in lauf}}
        if mo == MODELLE_B[0]:
            res["n30"]["gegenverfahren"] = {g: r4(np.mean(v)) for g, v in gegen.items()}
        log(f"  c N = 30 {mo}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.write:
        t0 = time.time()
        out = {"stand": "2026-11-19", "a": abschnitt_a(), "b": abschnitt_b(), "c": abschnitt_c()}
        json.dump(out, open(DATA / "rsd_datenwert.json", "w", encoding="utf-8"))
        print(f"fertig nach {time.time() - t0:.0f} s")
    if a.check:
        alt = json.load(open(DATA / "rsd_datenwert.json", encoding="utf-8"))
        neu = abschnitt_a(n_sets=3, log=lambda *x: None)
        schlecht = 0.0
        for mo in MODELLE:
            for m in MS:
                x, y = np.array(neu["rho"][mo][str(m)], float), np.array(alt["a"]["rho"][mo][str(m)][:3], float)
                ok = np.isfinite(x) & np.isfinite(y)
                schlecht = max(schlecht, float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else 0.0)
        print(f"Abschnitt a, drei Trainingsmengen: größte Abweichung der Rangkorrelationen {schlecht:.1e}")


if __name__ == "__main__":
    main()
