"""Modelle für den Nutzen des Datenwerts (NumPy, keine Bibliothek): 1 nächster Nachbar, k = 3, Ridge in der Dualform, Mittel je Art; und die Merkmalsmatrix (Dummies und Zahlen).

Alle Modelle bekommen die Trainingspunkte als Index `idx` in die Trainingsmenge und prognostizieren die Zeilen einer Prüfmenge; das Ridge-Modell zieht seinen eigenen Mittelwert je
Koalition ab (Achsenabschnitt ungestraft). Gleichstand beim nächsten Nachbarn: der niedrigere Index der Trainingsmenge (`argmin` nimmt den ersten Treffer)."""

import numpy as np

MODELLE = ("nn1", "knn3", "ridge0.1", "ridge1", "ridge10", "artmittel")
MODELL_NAMEN = {"nn1": "1 nächster Nachbar", "knn3": "3 nächste Nachbarn", "ridge0.1": "Ridge (α 0,1)", "ridge1": "Ridge (α 1)", "ridge10": "Ridge (α 10)", "artmittel": "Mittel je Art"}


def design(X):
    """Merkmalsmatrix (n, 20): Art (4 Dummies), Kunde (12 Dummies), Zoll, Wochenende, Vorlauf / 10, Gewicht / 3."""
    art = np.eye(4)[X[:, 0].astype(int)]
    kunde = np.eye(12)[X[:, 1].astype(int)]
    return np.column_stack([art, kunde, X[:, 2], X[:, 3], X[:, 4] / 10.0, X[:, 5] / 3.0])


def distanzen(Ztr, Zte):
    """Euklidische Abstände (n_test, n_train)."""
    return np.linalg.norm(Zte[:, None, :] - Ztr[None, :, :], axis=2)


def vorhersage(modell, Ztr, ytr, idx, Zte, Dm=None):
    """Prognose des auf den Trainingspunkten `idx` (nicht leer, Index-Feld) trainierten Modells für die Zeilen Zte. Dm: Abstände (n_test, n_train) bei Nachbarn-Modellen."""
    if modell == "nn1":
        return ytr[idx[np.argmin(Dm[:, idx], axis=1)]]
    if modell == "knn3":
        kk = min(3, len(idx))
        o = np.argsort(Dm[:, idx], axis=1, kind="stable")[:, :kk]
        return ytr[idx][o].mean(axis=1)
    if modell.startswith("ridge"):
        alpha = float(modell[5:])
        Zs, ys = Ztr[idx], ytr[idx]
        zb, yb = Zs.mean(axis=0), ys.mean()
        Zc, yc = Zs - zb, ys - yb
        w = Zc.T @ np.linalg.solve(Zc @ Zc.T + alpha * np.eye(len(idx)), yc)
        return yb + (Zte - zb) @ w
    if modell == "artmittel":
        art_tr = np.argmax(Ztr[:, :4], axis=1)
        art_te = np.argmax(Zte[:, :4], axis=1)
        pred = np.full(len(Zte), ytr[idx].mean())
        for a in range(4):
            sel = idx[art_tr[idx] == a]
            if len(sel):
                pred[art_te == a] = ytr[sel].mean()
        return pred
    raise ValueError(modell)
