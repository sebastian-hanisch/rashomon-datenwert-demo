"""Rashomon-Menge: die Modelle eines festen Gitters, deren Fehler höchstens um die relative Toleranz ε über dem des besten liegt (relative Schwelle wie bei Dong, Rudin 2020; Fisher, Rudin, Dominici 2019 setzen eine additive an).

Eingabe ist das eingefrorene Feld einer Historie R (60 Modelle, 17 Spalten): 0 Klasse (0 Boosting, 1 Random Forest, 2 Netz, 3 linear), 1 MSE gegen y auf 3000 Testzeilen,
2 MSE gegen μ, 3 MSE gegen y auf 300 Validierungszeilen, 4 bis 9 Shapley-Wichtigkeit (Mittel von |Beitrag| über 30 Zeilen, Hintergrund 25 Trainingszeilen, interventional),
10 bis 15 Permutationswichtigkeit, 16 Position im Gitter. Zähleinheiten: Modelle (60 je Historie), Historien (18), Paare von Modellen."""

import itertools

import numpy as np

import rsd_rank as R

KLASSEN = ("Boosting", "Random Forest", "Netz", "linear")
N_MODELLE = 60
KRITERIEN = ("Testfehler (3000 Zeilen)", "Validierungsfehler (300 Zeilen)")
WICHTIGKEIT = ("Shapley", "Permutation")


def aktiv(R_, lin=True):
    """Modelle im Gitter: ohne die lineare Klasse (Klasse 3), wenn `lin` falsch ist."""
    return np.ones(len(R_), dtype=bool) if lin else R_[:, 0] != 3


def menge(R_, eps, kriterium=0, lin=True):
    """Maske der Modelle, deren Fehler höchstens (1 + eps) mal so groß ist wie der des besten aktiven Modells. kriterium: 0 Testfehler, 1 Validierungsfehler."""
    crit = R_[:, 1] if kriterium == 0 else R_[:, 3]
    akt = aktiv(R_, lin)
    return akt & (crit <= crit[akt].min() * (1 + eps))


def wichtigkeit(R_, art=0):
    """Wichtigkeiten (60, 6): art 0 Shapley, 1 Permutation."""
    return R_[:, 4:10] if art == 0 else R_[:, 10:16]


def art_anteil(imp):
    """Anteil Art / (Art + Vorlauf) je Modell."""
    return imp[:, 0] / (imp[:, 0] + imp[:, 4])


def paare(R_, ok, art=0):
    """Rangkorrelation der Wichtigkeit je Paar von Modellen der Menge. Rückgabe (gleiche_klasse (bool, p), rho (p,))."""
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return np.zeros(0, dtype=bool), np.zeros(0)
    a, b = np.array(list(itertools.combinations(idx, 2))).T
    imp = wichtigkeit(R_, art)
    return R_[a, 0] == R_[b, 0], R.spearman(imp[a], imp[b])


def eta2(werte, klassen):
    """Varianzanteil der Klasse an einer Größe: Streuung zwischen den Klassenmitteln / Gesamtstreuung (eta²); nan, wenn weniger als zwei Klassen vorkommen oder alle Werte gleich sind."""
    werte, klassen = np.asarray(werte, float), np.asarray(klassen)
    if len(np.unique(klassen)) < 2:
        return float("nan")
    sst = float(((werte - werte.mean()) ** 2).sum())
    if sst == 0:
        return float("nan")
    ssb = float(sum((klassen == k).sum() * (werte[klassen == k].mean() - werte.mean()) ** 2 for k in np.unique(klassen)))
    return ssb / sst


def jaccard(a, b):
    """Jaccard-Ähnlichkeit zweier Mengen (Masken): Schnitt / Vereinigung."""
    return float((a & b).sum() / max((a | b).sum(), 1))


def zusammenfassung(Rs, eps, kriterium=0, lin=True, art=0):
    """Kennzahlen über alle Historien (Rs: (n_hist, 60, 17)) bei Toleranz eps. Rückgabe ein Wörterbuch:
    groessen (n_hist,), klassen (4,) Zähler über alle Mengen, gleich/verschieden (gepoolte Rangkorrelationen), gleich_h/verschieden_h (Mittel je Historie), art (Art-Anteile aller Modelle der Mengen),
    art_klasse (Mittel je Klasse), eta2 (je Historie), rang1 (Zähler Art, Vorlauf, anderes), rang1_klasse ((4, 3): derselbe Zähler je Klasse)."""
    groessen, klassen = [], np.zeros(4, int)
    gl, vk, gl_h, vk_h, art_all, art_cls, e2 = [], [], [], [], [], [], []
    rang1 = np.zeros(3, int)
    rang1_klasse = np.zeros((4, 3), int)
    for R_ in Rs:
        ok = menge(R_, eps, kriterium, lin)
        groessen.append(int(ok.sum()))
        klassen += np.bincount(R_[ok, 0].astype(int), minlength=4)
        g, rho = paare(R_, ok, art)
        gl.extend(rho[g].tolist())
        vk.extend(rho[~g].tolist())
        gl_h.append(R.nanmean(rho[g]) if g.any() else np.nan)
        vk_h.append(R.nanmean(rho[~g]) if (~g).any() else np.nan)
        imp = wichtigkeit(R_, art)[ok]
        a = art_anteil(imp)
        art_all.extend(a.tolist())
        art_cls.extend(R_[ok, 0].astype(int).tolist())
        e2.append(eta2(a, R_[ok, 0]))
        top = np.argmax(imp, axis=1)
        rang1 += [(top == 0).sum(), (top == 4).sum(), ((top != 0) & (top != 4)).sum()]
        np.add.at(rang1_klasse, (R_[ok, 0].astype(int), np.where(top == 0, 0, np.where(top == 4, 1, 2))), 1)
    art_all, art_cls = np.array(art_all), np.array(art_cls)
    return {"groessen": np.array(groessen), "klassen": klassen, "gleich": np.array(gl), "verschieden": np.array(vk), "gleich_h": np.array(gl_h), "verschieden_h": np.array(vk_h),
            "art": art_all, "art_cls": art_cls, "art_klasse": np.array([art_all[art_cls == k].mean() if (art_cls == k).any() else np.nan for k in range(4)]),
            "eta2": np.array(e2), "rang1": rang1, "rang1_klasse": rang1_klasse}


def jaccard_je_historie(Rs, eps, lin=True):
    """Jaccard der Menge nach Testfehler und der Menge nach Validierungsfehler je Historie, dazu die Anteile „in V, nicht in T“ und „in T, nicht in V“."""
    jac, falsch, fehlt = [], [], []
    for R_ in Rs:
        t, v = menge(R_, eps, 0, lin), menge(R_, eps, 1, lin)
        jac.append(jaccard(t, v))
        falsch.append((v & ~t).sum() / max(v.sum(), 1))
        fehlt.append((t & ~v).sum() / max(t.sum(), 1))
    return np.array(jac), np.array(falsch), np.array(fehlt)
