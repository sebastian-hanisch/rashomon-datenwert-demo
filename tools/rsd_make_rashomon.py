"""Erzeugt die eingefrorene Rashomon-Messung (data/rsd_rashomon.npz) oder prüft sie gegen eine Neurechnung.

Das Gitter ist hier eindeutig festgeschrieben (der Plan nannte es nicht eindeutig; Z5 i): 60 Modelle je Historie, n = 1000 Trainingszeilen:
 * Boosting 24: Bäume 100/300, Tiefe 2/3/5, Lernrate 0,05/0,1, Teilziehung 1,0/0,7 (scikit-learn GradientBoostingRegressor, Zufalls-Seed = Position + 1000 * Historie)
 * Random Forest 18: 100 Bäume, Merkmalsanteil 0,33/0,5/1, Mindestblatt 1/3/10, zwei Zufalls-Seeds (0, 1) (Zufalls-Seed der Maschine = Seed + 1000 * Historie + Position)
 * Netz 12: eine versteckte Schicht mit 8/16/32 Einheiten, L2-Strafe 1/3/10, dazu drei weitere Zufalls-Seeds der Standardeinstellung (16 Einheiten, 3); StandardScaler auf Zahlenmerkmalen,
   Dummies für Art und Kunde, L-BFGS, 500 Iterationen; auf R² gegen mu abgestimmt (Standard 16 Einheiten, Strafe 3)
 * linear 6: Ridge (alpha 0,1/1/10) auf Dummies (Art 4, Kunde 12) und vier Zahlenmerkmalen, mit und ohne Art x Vorlauf
Je Modell eine Zeile: Klasse (0 Boosting, 1 Wald, 2 Netz, 3 linear), MSE gegen y auf 3000 Testzeilen, MSE gegen mu (dieselben Zeilen), MSE gegen y auf 300 Validierungszeilen,
Shapley-Wichtigkeit (6; Mittel von |Beitrag| über 30 Zeilen, Hintergrund 25 Trainingszeilen, interventional, exakt), Permutationswichtigkeit (6; 3 Wiederholungen auf 1000 Zeilen), Position.
Historien: Daten-Zufalls-Seeds 100 + ds, ds = 3 bis 20 (18 Historien); Testzeilen 8000 + ds, Validierung 7000 + ds, Wichtigkeitszeilen 9000 + ds.

Aufruf (Test-venv mit scikit-learn, im Ordner der Demo):
  python tools/rsd_make_rashomon.py --rechnen 3 4 5      rechnet diese Historien (je etwa ein bis zwei Minuten) nach data/rsd_rashomon_<ds>.npy
  python tools/rsd_make_rashomon.py --zusammen          fügt alle 18 zu data/rsd_rashomon.npz zusammen (inklusive Wahrheit je Funktional je Historie)
  python tools/rsd_make_rashomon.py --check [ds ...]     rechnet Historien neu und vergleicht mit der Datei (Standard: Historie 3; Band, nicht bitgenau)"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import rsd_exact as E  # noqa: E402
import rsd_generator as G  # noqa: E402
from rsd_models import design  # noqa: E402

warnings.filterwarnings("ignore")
DATA = ROOT / "data"
DS_ALLE = tuple(range(3, 21))
KL = ("gbm", "rf", "mlp", "lin")


def modell_liste():
    liste = []
    for ne in (100, 300):
        for md in (2, 3, 5):
            for lr in (0.05, 0.1):
                for ss in (1.0, 0.7):
                    liste.append(("gbm", dict(n_estimators=ne, max_depth=md, learning_rate=lr, subsample=ss)))
    for mf in (0.33, 0.5, 1.0):
        for msl in (1, 3, 10):
            for rs in (0, 1):
                liste.append(("rf", dict(n_estimators=100, max_features=mf, min_samples_leaf=msl, _rs=rs)))
    for h in ((8,), (16,), (32,)):
        for al in (1.0, 3.0, 10.0):
            liste.append(("mlp", dict(hidden_layer_sizes=h, alpha=al)))
    for rs in (1, 2, 3):
        liste.append(("mlp", dict(_rs=rs)))
    for inter in (False, True):
        for al in (0.1, 1.0, 10.0):
            liste.append(("lin", dict(alpha=al, inter=inter)))
    return liste


def mache_modell(kl, seed, **hp):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if kl == "gbm":
        p = dict(n_estimators=200, max_depth=3, learning_rate=0.1)
        p.update(hp)
        return GradientBoostingRegressor(random_state=seed, **p)
    if kl == "rf":
        p = dict(n_estimators=60, min_samples_leaf=3, max_features=0.5, n_jobs=1)
        p.update(hp)
        return RandomForestRegressor(random_state=seed, **p)
    if kl == "mlp":
        p = dict(hidden_layer_sizes=(16,), alpha=3.0, max_iter=500, solver="lbfgs")
        p.update(hp)
        ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [0, 1]), ("sk", StandardScaler(), [2, 3, 4, 5])])
        return make_pipeline(ct, MLPRegressor(random_state=seed, **p))
    raise ValueError(kl)


class Lin:
    """Ridge auf Dummies und vier Zahlenmerkmalen; optional Art x Vorlauf. Eigene Klasse (Aufruf wie ein scikit-learn-Modell)."""

    def __init__(self, alpha=1.0, inter=False):
        self.alpha, self.inter = alpha, inter

    def _f(self, X):
        Z = design(X)
        return np.column_stack([Z, Z[:, :4] * Z[:, [18]]]) if self.inter else Z

    def fit(self, X, y):
        from sklearn.linear_model import Ridge
        self.m_ = Ridge(alpha=self.alpha).fit(self._f(X), y)
        return self

    def predict(self, X):
        return self.m_.predict(self._f(X))


def historie(ds, n=1000, positionen=None):
    """Eine Historie: Feld (60, 17) wie oben beschrieben; Rückgabe (Feld, Wahrheit je Funktional (6,))."""
    from sklearn.inspection import permutation_importance

    alle = modell_liste()
    liste = [(i, alle[i]) for i in (positionen if positionen is not None else range(len(alle)))]
    X, y = G.daten(n, 100 + ds)
    Xt, yt = G.daten(3000, 8000 + ds)
    mu = G.wahrheit(Xt)
    Xv, yv = G.daten(300, 7000 + ds)
    Xp, yp = G.daten(1000, 9000 + ds)
    B = X[np.random.default_rng(ds).choice(len(X), 25, replace=False)]
    zeilen = []
    for i, (kl, hp) in liste:
        hp = dict(hp)
        rs = hp.pop("_rs", i)
        m = Lin(**hp).fit(X, y) if kl == "lin" else mache_modell(kl, rs + 1000 * ds, **hp).fit(X, y)
        pr = m.predict(Xt)
        sh = np.abs(E.exact_from_table(E.coalition_values(m.predict, Xp[:30], B, chunk=200000))).mean(axis=0)
        if kl == "lin":
            pe = rechne_perm_linear(m, Xp, yp)
        else:
            pe = permutation_importance(m, Xp, yp, n_repeats=3, random_state=0, scoring="neg_mean_squared_error").importances_mean
        zeilen.append((KL.index(kl), float(np.mean((pr - yt) ** 2)), float(np.mean((pr - mu) ** 2)), float(np.mean((m.predict(Xv) - yv) ** 2)), *sh, *pe, i))
    wahr = np.abs(E.exact_from_table(E.coalition_values(G.wahrheit, Xp[:30], B, chunk=200000))).mean(axis=0)
    return np.array(zeilen), wahr


def rechne_perm_linear(m, Xp, yp):
    """Permutationswichtigkeit des linearen Modells von Hand (3 Wiederholungen, Zufalls-Seed 0): Anstieg des MSE, wenn die Spalte j gemischt wird."""
    rng = np.random.default_rng(0)
    base = np.mean((m.predict(Xp) - yp) ** 2)
    out = np.zeros(6)
    for j in range(6):
        w = []
        for _ in range(3):
            Xs = Xp.copy()
            Xs[:, j] = rng.permutation(Xs[:, j])
            w.append(np.mean((m.predict(Xs) - yp) ** 2) - base)
        out[j] = np.mean(w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rechnen", nargs="*", type=int)
    ap.add_argument("--zusammen", action="store_true")
    ap.add_argument("--check", nargs="*", type=int)
    a = ap.parse_args()
    if a.rechnen:
        for ds in a.rechnen:
            t0 = time.time()
            z, w = historie(ds)
            np.save(DATA / f"rsd_rashomon_{ds}.npy", z)
            np.save(DATA / f"rsd_wahrheit_{ds}.npy", w)
            print(f"Historie {ds}: {len(z)} Modelle, MSE gegen y {z[:, 1].min():.4f} bis {z[:, 1].max():.4f} [{time.time() - t0:.0f} s]", flush=True)
    if a.zusammen:
        R = np.stack([np.load(DATA / f"rsd_rashomon_{ds}.npy") for ds in DS_ALLE])
        Wt = np.stack([np.load(DATA / f"rsd_wahrheit_{ds}.npy") for ds in DS_ALLE])
        np.savez_compressed(DATA / "rsd_rashomon.npz", R=R, wahrheit=Wt, ds=np.array(DS_ALLE))
        print("zusammengefügt:", R.shape, Wt.shape)
        for ds in DS_ALLE:
            for pre in ("rsd_rashomon_", "rsd_wahrheit_"):
                (DATA / f"{pre}{ds}.npy").unlink(missing_ok=True)
    if a.check is not None:
        d = np.load(DATA / "rsd_rashomon.npz")
        for ds in (a.check or [3]):
            z, w = historie(ds)
            alt = d["R"][list(d["ds"]).index(ds)]
            ok = np.isfinite(z) & np.isfinite(alt)
            print(f"Historie {ds}: größte Abweichung {np.max(np.abs(z[ok] - alt[ok])):.2e} (Test-MSE {np.max(np.abs(z[:, 1] - alt[:, 1])):.2e}), Wahrheit {np.max(np.abs(w - d['wahrheit'][list(d['ds']).index(ds)])):.2e}")


if __name__ == "__main__":
    main()
