"""Auswertung und Verdikte (reine Funktionen: `verdict_*` liefern (Art, Text), die App ruft `getattr(st, Art)(Text)`).

Gleich gute Modelle: alles liest die eingefrorene Messung (18 Historien x 60 Modelle). Datenwert: ein Trainingsmenge-Beispiel wird live gerechnet (NumPy, 2^8 Koalitionen), die Verteilungen über
150 bzw. 600 Trainingsmengen sind vorgerechnet. Zähleinheiten (im Text immer genannt): Modelle, Historien, Paare von Modellen, Trainingsmengen, Reihenfolgen, Nutzenabrufe."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import rsd_constants as C
import rsd_datenwert as D
import rsd_models as M
import rsd_rank as RK
import rsd_rashomon as RA
import rsd_tables as T


@dataclass(frozen=True)
class Settings:
    tol: int = C.DEFAULT_TOL
    hist: int = C.DEFAULT_HIST
    krit: str = C.KRITERIEN[0]
    wicht: str = C.WICHTIGKEITEN[0]
    lin: bool = True
    klassen: tuple = C.KLASSEN
    modell: str = "nn1"
    m: int = C.DEFAULT_M
    train: int = C.DEFAULT_TRAIN
    shift: str = C.SHIFTS[0]
    modell_b: str = "nn1"
    n_punkte: int = 12
    k: int = 30
    seed: int = C.DEFAULT_SEED


def fmt(x, nd=2):
    """Zahl mit Dezimalkomma."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x, nd=0):
    return f"{100 * x:.{nd}f} %".replace(".", ",")


def se(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")


def kriterium_index(s):
    return C.KRITERIEN.index(s.krit)


def wichtigkeit_index(s):
    return C.WICHTIGKEITEN.index(s.wicht)


# ------------------------------------------------------------------------------------------------------------------------------ Experiment 1: gleich gute Modelle


@dataclass(frozen=True)
class Historie:
    fehler: np.ndarray        # (60,) Fehler nach dem gewählten Kriterium
    art: np.ndarray           # (60,) Anteil Art / (Art + Vorlauf) der gewählten Wichtigkeit
    klasse: np.ndarray        # (60,) Klasse 0 bis 3
    ok: np.ndarray            # (60,) Maske der Menge
    aktiv: np.ndarray         # (60,) Modelle im Gitter (ohne linear, wenn abgeschaltet)
    wahrheit_art: float       # Wahrheit je Funktional dieser Historie
    gleich: float             # mittlere Rangkorrelation innerhalb der Klassen (nan, wenn keine Paare)
    verschieden: float
    n_gleich: int
    n_verschieden: int
    rho_gleich: np.ndarray    # Rangkorrelationen der Paare innerhalb einer Klasse
    rho_verschieden: np.ndarray


def historie(s: Settings) -> Historie:
    b = T.load()
    R_ = b.R[s.hist]
    ki, wi = kriterium_index(s), wichtigkeit_index(s)
    ok = RA.menge(R_, s.tol / 100, ki, s.lin)
    g, rho = RA.paare(R_, ok, wi)
    w = b.wahrheit[s.hist]
    return Historie(R_[:, 1] if ki == 0 else R_[:, 3], RA.art_anteil(RA.wichtigkeit(R_, wi)), R_[:, 0].astype(int), ok, RA.aktiv(R_, s.lin), float(w[0] / (w[0] + w[4])),
                    float(RK.nanmean(rho[g])) if g.any() else float("nan"), float(RK.nanmean(rho[~g])) if (~g).any() else float("nan"), int(g.sum()), int((~g).sum()), rho[g], rho[~g])


@lru_cache(maxsize=None)
def alle_historien(tol, krit, wicht, lin):
    """Kennzahlen über alle 18 Historien (Wörterbuch aus `RA.zusammenfassung`); tol in Prozent."""
    return RA.zusammenfassung(T.load().R, tol / 100, krit, lin, wicht)


def _mittel_oder_nan(a):
    a = np.asarray(a, float)
    return float(a.mean()) if len(a) else float("nan")


def verdict_gleich_gut(tol, krit_name, z):
    """z: Zusammenfassung über alle Historien. Art: warning, wenn die Rangkorrelation zwischen Klassen im Mittel unter 0,9 liegt, sonst info.
    Die Schwelle 0,9 ist eine Festlegung der Demo ohne statistische Herleitung: sie bestimmt nur die Farbe des Verdikts, keine Zahl der Befunde hängt an ihr.
    Bei sehr enger Toleranz kann es keine Paare geben (Menge mit einem Modell oder nur einer Klasse): dann steht „nicht definiert“ statt einer Zahl."""
    n_hist = len(z["groessen"])
    gl, vk = _mittel_oder_nan(z["gleich"]), _mittel_oder_nan(z["verschieden"])
    alle = np.concatenate([z["gleich"], z["verschieden"]])
    kleinster = float(alle.min()) if len(alle) else float("nan")
    zahl = lambda x: fmt(x) if np.isfinite(x) else "nicht definiert"   # noqa: E731
    vh = z["verschieden_h"][np.isfinite(z["verschieden_h"])]
    spanne_h = f"je Historie {fmt(float(vh.min()))} bis {fmt(float(vh.max()))}" if len(vh) else "je Historie nicht definiert"
    text = (f"Toleranz **{tol} %** (Fehler höchstens das {fmt(1 + tol / 100)}-Fache des besten Modells), {krit_name}: im Median **{fmt(float(np.median(z['groessen'])), 1)} von 60** Modellen ({int(z['groessen'].min())} bis {int(z['groessen'].max())} je Historie, {n_hist} Historien); "
            f"Rangkorrelation der Wichtigkeit **{zahl(gl)}** innerhalb einer Klasse ({len(z['gleich'])} Paare), **{zahl(vk)}** zwischen Klassen ({len(z['verschieden'])} Paare; "
            f"{spanne_h}), kleinster Wert über alle Paare {zahl(kleinster)}. "
            "Die Farbe ist eine Festlegung der Demo: Warnung, wenn die Rangkorrelation zwischen Klassen im Mittel unter 0,9 liegt.")
    return ("warning" if vk < 0.9 else "info"), text


def verdict_jaccard(tol, jac, falsch, fehlt):
    """jac, falsch, fehlt: Felder je Historie. Art: warning unter 0,8 im Mittel (die Menge ist ohne Prüfdatensatz keine feste Menge)."""
    mean, s_ = float(np.mean(jac)), se(jac)
    kind = "warning" if mean < 0.8 else "info"
    return kind, (f"Bei Toleranz **{tol} %** sind die Menge nach dem Testfehler (3000 Zeilen) und nach dem Validierungsfehler (300 Zeilen) im Mittel zu Jaccard **{fmt(mean)}** gleich "
                  f"(Standardfehler {fmt(s_)}, je Historie {fmt(float(np.min(jac)))} bis {fmt(float(np.max(jac)))}, {len(jac)} Historien); {pct(float(np.mean(falsch)))} der Validierungsmenge liegen nicht in der Testmenge, "
                  f"{pct(float(np.mean(fehlt)))} der Testmenge fehlen in der Validierungsmenge (beide Anteile je Historie gerechnet, dann gemittelt). Die Größe dieser Zahl hängt am Gitter, nur die Richtung (kleiner als 1) ist belastbar.")


# ------------------------------------------------------------------------------------------------------------------------------ Experiment 2: Klasse oder Einstellung


def klasse_stats(s: Settings):
    """Art-Anteil je gewählter Klasse und Varianzanteil der Klasse (eta²) über alle Historien, nur mit den gewählten Klassen. Rückgabe ein Wörterbuch."""
    b = T.load()
    sel = [C.KLASSEN.index(k) for k in s.klassen]
    wi = wichtigkeit_index(s)
    art, cls, e2, rang1 = [], [], [], np.zeros(3, int)
    rang1_klasse = np.zeros((4, 3), int)      # Rang 1 (Art, Vorlauf, anderes) je Klasse (Zeilen 0 bis 3), auch für nicht gewählte Klassen null
    for R_ in b.R:
        ok = RA.menge(R_, s.tol / 100, kriterium_index(s), s.lin) & np.isin(R_[:, 0].astype(int), sel)
        if not ok.any():
            continue
        imp = RA.wichtigkeit(R_, wi)[ok]
        a = RA.art_anteil(imp)
        art.extend(a.tolist())
        cls.extend(R_[ok, 0].astype(int).tolist())
        e2.append(RA.eta2(a, R_[ok, 0]))
        top = np.argmax(imp, axis=1)
        rang1 += [(top == 0).sum(), (top == 4).sum(), ((top != 0) & (top != 4)).sum()]
        np.add.at(rang1_klasse, (R_[ok, 0].astype(int), np.where(top == 0, 0, np.where(top == 4, 1, 2))), 1)
    art, cls, e2 = np.array(art), np.array(cls), np.array(e2)
    return {"art": art, "cls": cls, "eta2": e2, "rang1": rang1, "rang1_klasse": rang1_klasse, "klassen": sel,
            "mean": {k: float(art[cls == k].mean()) for k in sel if (cls == k).any()}, "min": {k: float(art[cls == k].min()) for k in sel if (cls == k).any()},
            "max": {k: float(art[cls == k].max()) for k in sel if (cls == k).any()}, "n": {k: int((cls == k).sum()) for k in sel}}


def wahrheit_art_spanne():
    """Wahrheit je Funktional (Art-Anteil an (Art + Vorlauf), Hintergrund 25 Trainingszeilen, 30 Zeilen je Historie): Mittel, kleinster, größter Wert über 18 Historien; Zahl der Historien mit Art vorn."""
    w = T.load().wahrheit
    a = w[:, 0] / (w[:, 0] + w[:, 4])
    return float(a.mean()), float(a.min()), float(a.max()), int((np.argmax(w, axis=1) == 0).sum())


def verdict_klasse(tol, st_, wahr):
    """st_: Ausgabe von `klasse_stats`; wahr: (Mittel, kleinster, größter Wert) der Wahrheit je Funktional über 18 Historien."""
    teile = ", ".join(f"{C.KLASSEN[k]} {fmt(st_['mean'][k])}" for k in st_["klassen"] if k in st_["mean"])
    e2 = st_["eta2"][np.isfinite(st_["eta2"])]
    if len(e2):
        e2t = f"auf die Klasse entfallen im Mittel **{fmt(float(e2.mean()))}** der Varianz des Art-Anteils in der Menge ({fmt(float(e2.min()))} bis {fmt(float(e2.max()))} je Historie, {len(e2)} Historien mit mindestens zwei Klassen)"
    else:
        e2t = "der Varianzanteil der Klasse ist nicht definiert (weniger als zwei Klassen in den Mengen)"
    r = st_["rang1"]
    if "rang1_klasse" in st_:
        je_klasse = "; nach Klasse (Art / Vorlauf / anderes): " + ", ".join(f"{C.KLASSEN[k]} {int(st_['rang1_klasse'][k][0])} / {int(st_['rang1_klasse'][k][1])} / {int(st_['rang1_klasse'][k][2])}"
                                                                          for k in st_["klassen"] if k in st_["mean"])
    else:
        je_klasse = ""
    return "info", (f"Toleranz {tol} %: Art-Anteil je Klasse in der Menge: {teile}; Wahrheit je Funktional {fmt(wahr[0])} ({fmt(wahr[1])} bis {fmt(wahr[2])} je Historie, Hintergrund 25 Zeilen); {e2t}. "
                    f"Rang 1 der Wichtigkeit: Art {int(r[0])}, Vorlauf {int(r[1])}, anderes {int(r[2])} von {int(r.sum())} Modellen{je_klasse}. "
                    "Rang 1 ist keine Kennzahl: Art und Vorlauf liegen in der Wahrheit nahe beieinander; die Zählung nach Klasse zeigt, welche Bauart welches Merkmal vorn nennt.")


# ------------------------------------------------------------------------------------------------------------------------------ Datenwert (a): Prüfmenge und Modell


@dataclass(frozen=True)
class Pruefmenge:
    phi_a: np.ndarray
    phi_b: np.ndarray
    loo_a: np.ndarray
    loo_b: np.ndarray
    rho: float
    l2: float
    bester_gleich: bool
    loo_gleichstaende: int      # Zahl der Leave-one-out-Werte, die mit einem anderen exakt gleich sind (A)
    loo_rho: float


def pruefmenge(s: Settings) -> Pruefmenge:
    Z, y, ZA, yA, ZB, yB = D.menge_a(s.train, s.m)
    uA, uB = D.nutzen_tabelle(s.modell, Z, y, ZA, yA), D.nutzen_tabelle(s.modell, Z, y, ZB, yB)
    pa, pb = D.shapley_aus_u(uA, C.N_PUNKTE), D.shapley_aus_u(uB, C.N_PUNKTE)
    la, lb = D.loo(uA, C.N_PUNKTE), D.loo(uB, C.N_PUNKTE)
    gleich = int(sum(1 for i in range(C.N_PUNKTE) if np.isclose(la, la[i], atol=1e-12).sum() > 1))
    return Pruefmenge(pa, pb, la, lb, float(RK.spearman(pa, pb)), float(RK.rel_l2(pb, pa)), bool(np.argmax(pa) == np.argmax(pb)), gleich, float(RK.spearman(la, lb)))


def verteilung_a(modell, m):
    """Vorgerechnete Verteilung über 150 Trainingsmengen: Rangkorrelation (Mittel, Standardfehler), relativer L2 (Median), gleicher bester Punkt (Anteil), Leave-one-out-Rangkorrelation
    (Mittel, Zahl der nicht definierten Mengen)."""
    a = T.load().dw["a"]
    rho = np.array([np.nan if v is None else v for v in a["rho"][modell][str(m)]], float)
    loo = np.array([np.nan if v is None else v for v in a["loo_rho"][modell][str(m)]], float)
    return {"rho": rho, "mean": float(np.nanmean(rho)), "se": se(rho), "l2": float(np.median(a["l2"][modell][str(m)])), "best": float(np.mean(a["best"][modell][str(m)])),
            "loo_mean": float(np.nanmean(loo)) if np.isfinite(loo).any() else float("nan"), "loo_undef": int(np.isnan(loo).sum()), "n": a["n_mengen"]}


def modellwechsel():
    """15 Modellpaare bei 1000 Prüfzeilen: Rangkorrelation (Mittel je Paar, kleinster und größter), gleicher bester (kleinster, größter Anteil), gleicher schlechtester Punkt (kleinster, größter Anteil)."""
    paare = T.load().dw["a"]["paare"]
    rho = [float(np.nanmean(np.array([np.nan if v is None else v for v in p["rho"]], float))) for p in paare]
    best = [float(np.mean(p["best"])) for p in paare]
    worst = [float(np.mean(p["worst"])) for p in paare]
    return {"rho": (min(rho), max(rho)), "best": (min(best), max(best)), "worst": (min(worst), max(worst)), "n_paare": len(paare), "n_mengen": T.load().dw["a"]["n_mengen"]}


def verdict_pruefmenge(modell_name, m, v):
    """v: Ausgabe von `verteilung_a`. Art: warning unter 0,7 (Rangfolge hängt an der Prüfmenge), info unter 0,9, sonst success."""
    kind = "warning" if v["mean"] < 0.7 else ("info" if v["mean"] < 0.9 else "success")
    return kind, (f"{modell_name}, {m} Prüfzeilen: Rangkorrelation der Datenwerte zweier unabhängiger Prüfmengen im Mittel **{fmt(v['mean'])}** (Standardfehler {fmt(v['se'])}, {v['n']} Trainingsmengen mit je 8 Punkten), "
                  f"relativer L2-Abstand im Median {fmt(v['l2'])}, gleicher bester Punkt in {pct(v['best'])} der Mengen. Beim Datenwert stimmen Rang- und Betragsmaß überein.")


def verdict_modellwechsel(w):
    return "info", (f"Wechsel des Modells bei 1000 Prüfzeilen ({w['n_paare']} Modellpaare, {w['n_mengen']} Trainingsmengen): Rangkorrelation der Datenwerte {fmt(w['rho'][0])} bis {fmt(w['rho'][1])} je Paar, "
                    f"gleicher bester Punkt in {pct(w['best'][0])} bis {pct(w['best'][1])}, gleicher schlechtester Punkt in {pct(w['worst'][0])} bis {pct(w['worst'][1])}. "
                    "Bei diesem Vehikel ist die Prüfmenge die größere Unsicherheit, das Modell die kleinere.")


# ------------------------------------------------------------------------------------------------------------------------------ Datenwert (b): verfälschter Punkt


@dataclass(frozen=True)
class Verfaelscht:
    phi: np.ndarray
    loo: np.ndarray
    residuum: np.ndarray       # Ridge (alpha 1) auf den übrigen 7 Punkten
    c: int                     # Index des verfälschten Punkts (auch ohne Verfälschung gezogen, dann nur Orakel)
    rang: int                  # Rang des Punkts c unter den Datenwerten (1 = niedrigster; Gleichstand: bester Rang)
    fehler: dict               # Fehler auf 3000 Referenzzeilen: alle 8, niedrigster Datenwert weg, niedrigstes Leave-one-out weg, größtes Residuum weg, Zufallspunkt weg, Punkt c weg


def verfaelscht(s: Settings) -> Verfaelscht:
    shift = C.SHIFT_WERT[s.shift]
    Z, yv, c, ZA, yA = D.menge_b(s.train, shift, s.m)
    u = D.nutzen_tabelle(s.modell_b, Z, yv, ZA, yA)
    phi, lo = D.shapley_aus_u(u, C.N_PUNKTE), D.loo(u, C.N_PUNKTE)
    res = D.residuen("ridge1", Z, yv)
    zuf = int(np.random.default_rng(888000 + s.train).integers(C.N_PUNKTE))
    rang = int((phi < phi[c] - 1e-12).sum()) + 1
    f = {"alle 8 Punkte": D.datenauswahl_fehler(s.modell_b, Z, yv, None), "niedrigster Datenwert weg": D.datenauswahl_fehler(s.modell_b, Z, yv, int(np.argmin(phi))),
         "niedrigstes Leave-one-out weg": D.datenauswahl_fehler(s.modell_b, Z, yv, int(np.argmin(lo))), "größtes Residuum weg": D.datenauswahl_fehler(s.modell_b, Z, yv, int(np.argmax(res))),
         "Zufallspunkt weg": D.datenauswahl_fehler(s.modell_b, Z, yv, zuf), "Punkt c weg (Orakel)": D.datenauswahl_fehler(s.modell_b, Z, yv, c)}
    return Verfaelscht(phi, lo, res, c, rang, f)


def trefferzahlen(shift_text, modell_b, m):
    """Vorgerechnete Zählung über 600 Trainingsmengen (nur bei Verfälschung): Anteil, in dem der verfälschte Punkt den niedrigsten Datenwert hat (mit Standardfehler), Leave-one-out der Trainingspunkte,
    Residuum ohne Prüfmenge (Ridge alpha 1 und 10) und die gepaarte Differenz Datenwert minus Residuum (alpha 1). None ohne Verfälschung."""
    shift = C.SHIFT_WERT[shift_text]
    if shift == 0:
        return None
    d = T.load().dw["b"][f"shift{shift:g}"]
    dw, lo = np.array(d["datenwert"][modell_b][str(m)], float), np.array(d["loo"][modell_b][str(m)], float)
    r1, r10 = np.array(d["res1"], float), np.array(d["res10"], float)
    diff = dw - r1
    return {"dw": float(dw.mean()), "dw_se": se(dw), "loo": float(lo.mean()), "res1": float(r1.mean()), "res10": float(r10.mean()), "diff": float(diff.mean()), "diff_se": se(diff), "n": d["n_mengen"]}


def verdict_verfaelscht(shift_text, modell_name, m, t):
    """t: Ausgabe von `trefferzahlen`. success: der Datenwert liegt mehr als zwei Standardfehler der gepaarten Differenz vor dem Residuum; sonst warning (kein Vorsprung)."""
    z = t["diff"] / t["diff_se"]
    kind = "success" if z > 2 else "warning"
    text = (f"Verfälschung {shift_text}, {modell_name}, {m} Prüfzeilen: Der verfälschte Punkt hat in **{pct(t['dw'])}** der {t['n']} Trainingsmengen den niedrigsten Datenwert (Standardfehler {fmt(t['dw_se'], 3)}; Zufall 12,5 %); "
            f"das Leave-one-out der Trainingspunkte trifft {pct(t['loo'])}, mein Gegenverfahren ohne Prüfmenge (größtes Residuum, Ridge α 1) {pct(t['res1'])} (α 10: {pct(t['res10'])}). "
            f"Gepaarte Differenz Datenwert minus Residuum: {fmt(t['diff'])} ({fmt(z, 1)} Standardfehler).")
    if kind == "warning":
        text += " Hier gibt es keinen belegten Vorsprung vor dem Residuum."
    return kind, text


def datenauswahl_zaehlung(shift_text, modell_b, m):
    """Vorgerechnete Datenauswahl (Fehler auf 3000 Referenzzeilen nach Weglassen eines Punkts, Mittel über 600 Trainingsmengen) bei Verfälschung +2,0 oder ohne Verfälschung."""
    shift = C.SHIFT_WERT[shift_text]
    key = f"auswahl{shift:g}" if shift in (2.0, 0.0) else None
    if key is None:
        return None
    return T.load().dw["b"][key][modell_b][str(m)]


# ------------------------------------------------------------------------------------------------------------------------------ Datenwert (c): Schätzer


@dataclass(frozen=True)
class SchaetzerLauf:
    exakt: np.ndarray | None        # nur n = 12
    lauf1: np.ndarray
    lauf2: np.ndarray
    rho_exakt: float                # Schätzer gegen exakt (nur n = 12)
    rho_laeufe: float
    niedrigster_gleich: bool | None
    treffer: float | None           # n = 30: Anteil der zwei verfälschten Punkte unter den zwei niedrigsten Werten (Lauf 1)
    abrufe: int
    abrufe_exakt: int
    cs: tuple


def schaetzer_lauf(s: Settings) -> SchaetzerLauf:
    Z, y, ZA, yA, cs = D.menge_n(s.n_punkte, s.train, True)
    p1, p2 = D.reihenfolgen(s.n_punkte, s.k, 31000 + s.seed), D.reihenfolgen(s.n_punkte, s.k, 32000 + s.seed)
    if s.n_punkte == 12:
        u = D.nutzen_tabelle(s.modell_b, Z, y, ZA, yA)
        ex = D.shapley_aus_u(u, 12)
        e1, e2 = D.schaetzer_aus_u(u, 12, p1), D.schaetzer_aus_u(u, 12, p2)
        return SchaetzerLauf(ex, e1, e2, float(RK.spearman(e1, ex)), float(RK.spearman(e1, e2)), bool(np.argmin(e1) == np.argmin(ex)), None, s.k * 12, 2 ** 12, ())
    e1, e2 = D.schaetzer(s.modell_b, Z, y, ZA, yA, p1), D.schaetzer(s.modell_b, Z, y, ZA, yA, p2)
    return SchaetzerLauf(None, e1, e2, float("nan"), float(RK.spearman(e1, e2)), None, D.anteil_unter_niedrigsten(e1, cs, 2), s.k * 30, 2 ** 30, tuple(cs))


def schaetzer_zaehlung(modell_b, n_punkte, k):
    """Vorgerechnete Zählung: n = 12 (60 Trainingsmengen): Rangkorrelation Schätzer gegen exakt, zweier Läufe, gleicher niedrigster Punkt, und exakt A gegen B (Prüfmenge allein);
    n = 30 (30 Trainingsmengen, K = 100 oder 300): Anteil der zwei verfälschten Punkte unter den zwei niedrigsten Werten und Rangkorrelation zweier Läufe, dazu die Gegenverfahren."""
    c = T.load().dw["c"]
    if n_punkte == 12:
        z = c["n12"][modell_b]
        return {"n": z["n_mengen"], "exakt_ab": z["exakt_A_gegen_B"], **z["K"][str(k)]}
    z = c["n30"][modell_b]
    kk = str(k) if str(k) in z["treffer"] else None
    return {"n": z["n_mengen"], "treffer": None if kk is None else z["treffer"][kk], "zwei_laeufe": None if kk is None else z["zwei_laeufe"][kk], "gegen": c["n30"].get("gegenverfahren")}


def verdict_schaetzer(modell_name, k, n_punkte, z, abrufe, abrufe_exakt):
    """Art: info; bei n = 12 nennt der Text, dass die Prüfmenge allein (A gegen B) schon eine Streuung von 1 - exakt_ab bringt."""
    if n_punkte == 12:
        kind = "success" if z["est_gegen_exakt"] > z["exakt_ab"] else "info"
        return kind, (f"{modell_name}, 12 Trainingspunkte, {k} Reihenfolgen ({abrufe} von {abrufe_exakt} Abrufen): Rangkorrelation des Schätzers mit der Aufzählung **{fmt(z['est_gegen_exakt'])}**, "
                      f"zweier Läufe {fmt(z['zwei_laeufe'])} ({z['n']} Trainingsmengen); die Prüfmenge allein (100 Zeilen, A gegen B) kostet {fmt(z['exakt_ab'])}. Ab K = 342 ist Aufzählen billiger.")
    if z["treffer"] is None:
        return "info", f"{modell_name}, 30 Trainingspunkte, {k} Reihenfolgen: für diese K liegt keine vorgerechnete Zählung vor (nur K = 100 und 300); eine Aufzählung wäre mit 2^30 = 1073741824 Abrufen nicht möglich."
    return "info", (f"{modell_name}, 30 Trainingspunkte (2 um +2,0 verfälscht), {k} Reihenfolgen ({abrufe} Trainings): **{pct(z['treffer'])}** der verfälschten Punkte (zwei je Menge, gemittelt über {z['n']} Trainingsmengen) "
                    f"liegen unter den zwei niedrigsten Werten (Zufall 6,7 % der Punkte; in wie vielen Mengen beide dort liegen, ist nicht gemessen), Rangkorrelation zweier Läufe {fmt(z['zwei_laeufe'])}; mein Gegenverfahren ohne Prüfmenge: Ridge α 1 {pct(z['gegen']['ridge1'])}, "
                    f"α 10 {pct(z['gegen']['ridge10'])}, 1-NN {pct(z['gegen']['nn1'])}.")
