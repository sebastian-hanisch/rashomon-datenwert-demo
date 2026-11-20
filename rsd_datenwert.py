"""Datenwert: Shapley-Wert über Trainingspunkte statt über Merkmale (Fachwort nach Ghorbani und Zou 2019; nicht der „Messwert“ aus anderen Demos).

Spiel über die N Trainingspunkte (Bitmasken 0 bis 2^N - 1). Nutzen v(S) = minus mittlerer quadratischer Fehler des auf S trainierten Modells auf einer Prüfmenge;
v(leer) = minus MSE der Prognose „Mittel aller N Trainingswerte“ (eine Konvention: verschiebt jeden Datenwert um dieselbe Zahl und ändert keine Rangfolge).
Datenwert = exakter Shapley-Wert (Koalitionsformel, 2^N Koalitionen) oder Schätzer aus K gezogenen Reihenfolgen (K * N Nutzenabrufe, `rsd_rng.SplitMix64`; ausdrücklich kein
Data Shapley mit Konvergenzkriterium). Zweites Maß: Leave-one-out der Trainingspunkte v(alle) - v(alle ohne Punkt) (nicht das Leave-one-out der Merkmale)."""

import itertools
import math

import numpy as np

from rsd_models import distanzen, vorhersage
from rsd_rng import SplitMix64

_SPIEL = {}


def spiel(n):
    """(K, Bitmasken (K, n) bool, Gewichte s! (n - s - 1)! / n! für s = 0 bis n - 1)."""
    if n not in _SPIEL:
        k = 1 << n
        masks = ((np.arange(k)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
        fak = [math.factorial(i) for i in range(n + 1)]
        w = np.array([fak[s] * fak[n - s - 1] / fak[n] for s in range(n)])
        _SPIEL[n] = (k, masks, w)
    return _SPIEL[n]


def nutzen_leer(ytr, yte):
    return -float(np.mean((yte - ytr.mean()) ** 2))


def nutzen_koalition(modell, Ztr, ytr, idx, Zte, yte, Dm=None):
    """Nutzen einer nicht leeren Koalition (Index-Feld idx)."""
    return -float(np.mean((yte - vorhersage(modell, Ztr, ytr, idx, Zte, Dm)) ** 2))


def nutzen_tabelle(modell, Ztr, ytr, Zte, yte):
    """u[Bitmaske] für alle 2^N Koalitionen."""
    n = len(ytr)
    k, masks, _ = spiel(n)
    Dm = distanzen(Ztr, Zte) if modell in ("nn1", "knn3") else None
    u = np.zeros(k)
    u[0] = nutzen_leer(ytr, yte)
    for m in range(1, k):
        u[m] = nutzen_koalition(modell, Ztr, ytr, np.flatnonzero(masks[m]), Zte, yte, Dm)
    return u


def shapley_aus_u(u, n):
    """Exakte Datenwerte aus der Nutzentabelle (Koalitionsformel)."""
    k, masks, w = spiel(n)
    size = masks.sum(axis=1)
    phi = np.zeros(n)
    for j in range(n):
        ks = np.flatnonzero(~masks[:, j])
        phi[j] = np.sum(w[size[ks]] * (u[ks | (1 << j)] - u[ks]))
    return phi


def shapley_reihenfolgen(u, n):
    """Orakel: Mittel der Zuwächse über ALLE n! Reihenfolgen (unabhängig von der Koalitionsformel)."""
    phi = np.zeros(n)
    cnt = 0
    for p in itertools.permutations(range(n)):
        k, prev = 0, u[0]
        for j in p:
            k |= 1 << j
            phi[j] += u[k] - prev
            prev = u[k]
        cnt += 1
    return phi / cnt


def loo(u, n):
    """Leave-one-out der Trainingspunkte: v(alle) - v(alle ohne j)."""
    k = 1 << n
    return np.array([u[k - 1] - u[(k - 1) & ~(1 << j)] for j in range(n)])


def reihenfolgen(n, K, seed):
    """K Reihenfolgen der n Punkte aus dem Strom SplitMix64(seed), je Reihenfolge ein Fisher-Yates-Mischen."""
    rng = SplitMix64(seed)
    out = []
    for _ in range(K):
        p = list(range(n))
        rng.shuffle(p)
        out.append(p)
    return np.array(out)


def schaetzer_aus_u(u, n, perms):
    """Schätzer aus einer Nutzentabelle: je Reihenfolge n Abrufe (Zuwächse der Prefix-Koalitionen), Mittel über die Reihenfolgen."""
    phi = np.zeros(n)
    for p in perms:
        k, prev = 0, u[0]
        for j in p:
            k |= 1 << j
            phi[j] += u[k] - prev
            prev = u[k]
    return phi / len(perms)


def schaetzer(modell, Ztr, ytr, Zte, yte, perms):
    """Schätzer ohne Nutzentabelle (für n = 30): jeder Abruf trainiert das Modell auf den Prefix-Punkten (K * n Trainings)."""
    n = len(ytr)
    Dm = distanzen(Ztr, Zte) if modell in ("nn1", "knn3") else None
    u0 = nutzen_leer(ytr, yte)
    phi = np.zeros(n)
    for p in perms:
        prev = u0
        for t in range(n):
            val = nutzen_koalition(modell, Ztr, ytr, np.sort(p[:t + 1]), Zte, yte, Dm)
            phi[p[t]] += val - prev
            prev = val
    return phi / len(perms)


def residuen(modell, Ztr, ytr):
    """Gegenverfahren ohne Prüfmenge (mein Gegenverfahren, kein Verfahren aus der Literatur): |Label - Prognose| jedes Punkts aus dem auf den übrigen Punkten trainierten Modell."""
    n = len(ytr)
    alle = np.arange(n)
    Dm = distanzen(Ztr, Ztr) if modell in ("nn1", "knn3") else None
    out = np.zeros(n)
    for i in range(n):
        idx = np.delete(alle, i)
        out[i] = abs(ytr[i] - vorhersage(modell, Ztr, ytr, idx, Ztr[i:i + 1], None if Dm is None else Dm[i:i + 1])[0])
    return out


def p_niedrigster(w, c):
    """Anteil, mit dem Punkt c den niedrigsten Wert hat: 1 / Zahl der Gleichstände am Minimum, wenn c dazugehört, sonst 0."""
    gl = np.flatnonzero(np.isclose(w, w.min(), atol=1e-12))
    return (1.0 / len(gl)) if c in gl else 0.0


def anteil_unter_niedrigsten(w, cs, k=2):
    """Anteil der Punkte aus cs unter den k niedrigsten Werten (bei Gleichstand an der Grenze entscheidet der kleinere Index)."""
    o = set(np.argsort(w, kind="stable")[:k].tolist())
    return float(np.mean([c in o for c in cs]))


# ------------------------------------------------------------------------------------------------------------------------------ Trainings- und Prüfmengen des Tabs

from functools import lru_cache  # noqa: E402

import rsd_generator as G  # noqa: E402
from rsd_models import design  # noqa: E402

N_PUNKTE = 8


@lru_cache(maxsize=64)
def menge_a(sd, m):
    """Abschnitt a: Trainingsmenge sd (8 Punkte, Daten-Zufalls-Seed sd) und zwei unabhängige Prüfmengen A und B mit je m Zeilen (nested aus 1000: Seeds 100000 + 2 sd und 100001 + 2 sd).
    Rückgabe (Ztr, ytr, ZA, yA, ZB, yB)."""
    X, y = G.daten(N_PUNKTE, sd)
    XA, yA = G.daten(1000, 100000 + 2 * sd)
    XB, yB = G.daten(1000, 100001 + 2 * sd)
    return design(X), y, design(XA[:m]), yA[:m], design(XB[:m]), yB[:m]


@lru_cache(maxsize=64)
def menge_b(sd, shift, m):
    """Abschnitt b: Trainingsmenge (8 Punkte, Seed 5000 + sd), ein zufälliger Punkt c (Seed 777000 + sd) im Label um `shift` verfälscht, saubere Prüfmenge mit m Zeilen (Seed 600000 + 2 sd).
    Rückgabe (Ztr, y_verfälscht, c, ZA, yA)."""
    c = int(np.random.default_rng(777000 + sd).integers(N_PUNKTE))
    X, y0 = G.daten(N_PUNKTE, 5000 + sd)
    yv = y0.copy()
    yv[c] += shift
    XA, yA = G.daten(1000, 600000 + 2 * sd)
    return design(X), yv, c, design(XA[:m]), yA[:m]


@lru_cache(maxsize=1)
def referenz():
    """3000 saubere Referenzzeilen (Seed 650001) für die Datenauswahl: (Z, y)."""
    X, y = G.daten(3000, 650001)
    return design(X), y


def datenauswahl_fehler(modell, Ztr, yv, entfernt):
    """MSE gegen y auf den 3000 Referenzzeilen, wenn das Modell auf den 8 Punkten ohne `entfernt` (None = alle) trainiert wird."""
    Zref, yref = referenz()
    idx = np.array([i for i in range(len(yv)) if i != entfernt]) if entfernt is not None else np.arange(len(yv))
    Dm = distanzen(Ztr, Zref) if modell in ("nn1", "knn3") else None
    return float(np.mean((yref - vorhersage(modell, Ztr, yv, idx, Zref, Dm)) ** 2))


def menge_n(n_punkte, sd, verfaelschte):
    """Abschnitt c: n_punkte Trainingspunkte (n = 12: Seed sd; n = 30: Seed 300 + sd, zwei Punkte um +2,0 verfälscht) mit Prüfmenge A (100 Zeilen)."""
    if n_punkte == 12:
        X, y = G.daten(12, sd)
        XA, yA = G.daten(100, 200000 + 2 * sd)
        return design(X), y, design(XA), yA, []
    cs = np.random.default_rng(555000 + sd).choice(30, 2, replace=False)
    X, y = G.daten(30, 300 + sd)
    y = y.copy()
    y[cs] += 2.0
    XT, yT = G.daten(100, 400000 + sd)
    return design(X), y, design(XT), yT, cs.tolist()
