"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Text steht hier. Ein Verdikt ist eine reine Funktion (Art, Text)."""

import numpy as np
import pytest

import rsd_evaluation as ev


def _z(gl, vk, gr=(9, 26, 38), n_gl=561, n_vk=401):
    return {"gleich": np.full(n_gl, gl), "verschieden": np.full(n_vk, vk), "groessen": np.array(gr), "verschieden_h": np.array([vk - 0.1, vk, vk + 0.05])}


def test_zahlenformat_und_standardfehler():
    assert ev.fmt(0.4449) == "0,44" and ev.fmt(26.5, 1) == "26,5" and ev.pct(0.27) == "27 %" and ev.pct(0.0) == "0 %"
    assert ev.se([1.0, 3.0]) == pytest.approx(1.0) and np.isnan(ev.se([1.0])) and ev.se([1.0, np.nan, 3.0]) == pytest.approx(1.0)


def test_gleich_gut_schwelle_und_zahlen():
    kind, text = ev.verdict_gleich_gut(10, "Testfehler (3000 Zeilen)", _z(0.97, 0.85, gr=(13, 26, 27, 38)))
    assert kind == "warning" and "Toleranz **10 %**" in text and "im Median **26,5 von 60** Modellen (13 bis 38 je Historie, 4 Historien)" in text
    assert "(Fehler höchstens das 1,10-Fache des besten Modells)" in text and "Die Farbe ist eine Festlegung der Demo: Warnung, wenn die Rangkorrelation zwischen Klassen im Mittel unter 0,9 liegt." in text
    assert "**0,97** innerhalb einer Klasse (561 Paare), **0,85** zwischen Klassen (401 Paare;" in text and "kleinster Wert über alle Paare 0,85" in text
    assert ev.verdict_gleich_gut(10, "x", _z(0.97, 0.8999))[0] == "warning" and ev.verdict_gleich_gut(10, "x", _z(0.97, 0.9))[0] == "info"      # 0,9 ist inklusive Info


def test_gleich_gut_ohne_paare_nennt_nicht_definiert_statt_abzustuerzen():
    """Toleranz 2 %: in manchen Historien besteht die Menge aus einem Modell oder nur einer Klasse, dann gibt es keine Paare (Fund aus dem Layout-Test, die Zahl der Paare war 0)."""
    z = {"gleich": np.zeros(0), "verschieden": np.zeros(0), "groessen": np.array([1, 1, 2]), "verschieden_h": np.array([np.nan, np.nan, np.nan])}
    kind, text = ev.verdict_gleich_gut(2, "Testfehler (3000 Zeilen)", z)
    assert kind == "info" and "nicht definiert** innerhalb einer Klasse (0 Paare)" in text and "kleinster Wert über alle Paare nicht definiert" in text and "je Historie nicht definiert" in text
    s = ev.Settings(tol=2)
    kind, text = ev.verdict_gleich_gut(2, s.krit, ev.alle_historien(2, 0, 0, True))
    assert kind in ("info", "warning") and "Toleranz **2 %**" in text


def test_jaccard_verdikt_warnt_unter_0_8():
    jac = np.array([0.2, 0.4, 0.6])
    kind, text = ev.verdict_jaccard(5, jac, np.array([0.5, 0.4, 0.3]), np.array([0.4, 0.3, 0.2]))
    assert kind == "warning" and "Toleranz **5 %**" in text and "Jaccard **0,40**" in text and "je Historie 0,20 bis 0,60, 3 Historien" in text
    assert "40 % der Validierungsmenge liegen nicht in der Testmenge, 30 % der Testmenge fehlen in der Validierungsmenge (beide Anteile je Historie gerechnet, dann gemittelt)" in text and "nur die Richtung (kleiner als 1) ist belastbar" in text
    assert ev.verdict_jaccard(5, np.array([0.79, 0.79]), np.zeros(2), np.zeros(2))[0] == "warning" and ev.verdict_jaccard(5, np.array([0.8, 0.8]), np.zeros(2), np.zeros(2))[0] == "info"


def test_klasse_verdikt_nennt_klassenmittel_eta2_und_rang1():
    st = {"klassen": [0, 2], "mean": {0: 0.37, 2: 0.53}, "eta2": np.array([0.4, 0.9, np.nan]), "rang1": np.array([225, 230, 7])}
    kind, text = ev.verdict_klasse(10, st, (0.54, 0.49, 0.57))
    assert kind == "info" and "Boosting 0,37, Netz 0,53" in text and "Wahrheit je Funktional 0,54 (0,49 bis 0,57 je Historie" in text
    assert "**0,65** der Varianz" in text and "(0,40 bis 0,90 je Historie, 2 Historien mit mindestens zwei Klassen)" in text and "Art 225, Vorlauf 230, anderes 7 von 462" in text
    assert "; nach Klasse (Art" not in text                                                               # ohne Zählung je Klasse nur die Summe
    st["rang1_klasse"] = np.array([[16, 172, 3], [4, 31, 4], [161, 17, 0], [44, 10, 0]])
    text = ev.verdict_klasse(10, st, (0.54, 0.49, 0.57))[1]
    assert "von 462 Modellen; nach Klasse (Art / Vorlauf / anderes): Boosting 16 / 172 / 3, Netz 161 / 17 / 0. Rang 1 ist keine Kennzahl" in text           # nur die gewählten Klassen
    st["eta2"] = np.array([np.nan])
    assert "nicht definiert" in ev.verdict_klasse(10, st, (0.54, 0.49, 0.57))[1]


def test_pruefmenge_schwellen():
    v = {"mean": 0.51, "se": 0.03, "n": 150, "l2": 0.84, "best": 0.22}
    kind, text = ev.verdict_pruefmenge("1 nächster Nachbar", 10, v)
    assert kind == "warning" and "1 nächster Nachbar, 10 Prüfzeilen" in text and "**0,51**" in text and "Standardfehler 0,03, 150 Trainingsmengen" in text and "Median 0,84" in text and "22 % der Mengen" in text
    assert ev.verdict_pruefmenge("x", 10, dict(v, mean=0.6999))[0] == "warning" and ev.verdict_pruefmenge("x", 10, dict(v, mean=0.7))[0] == "info"
    assert ev.verdict_pruefmenge("x", 10, dict(v, mean=0.8999))[0] == "info" and ev.verdict_pruefmenge("x", 10, dict(v, mean=0.9))[0] == "success"


def test_modellwechsel_text():
    kind, text = ev.verdict_modellwechsel({"rho": (0.82, 0.95), "best": (0.39, 0.84), "worst": (0.84, 0.97), "n_paare": 15, "n_mengen": 150})
    assert kind == "info" and "15 Modellpaare, 150 Trainingsmengen" in text and "0,82 bis 0,95" in text and "39 % bis 84 %" in text and "84 % bis 97 %" in text


def test_verfaelscht_verdikt_schwelle_zwei_standardfehler():
    t = {"dw": 0.80, "dw_se": 0.016, "loo": 0.78, "res1": 0.72, "res10": 0.73, "diff": 0.08, "diff_se": 0.016, "n": 600}
    kind, text = ev.verdict_verfaelscht("+2,0 (etwa vier Rauschbreiten)", "1 nächster Nachbar", 100, t)
    assert kind == "success" and "in **80 %** der 600 Trainingsmengen" in text and "Standardfehler 0,016; Zufall 12,5 %" in text and "trifft 78 %" in text
    assert "(größtes Residuum, Ridge α 1) 72 % (α 10: 73 %)" in text and "0,08 (5,0 Standardfehler)" in text and "keinen belegten Vorsprung" not in text
    assert ev.verdict_verfaelscht("x", "m", 10, dict(t, diff=0.0321))[0] == "success"                      # genau über zwei Standardfehler (2,0063)
    kind, text = ev.verdict_verfaelscht("x", "m", 10, dict(t, diff=0.032))
    assert kind == "warning" and "keinen belegten Vorsprung" in text                                       # genau zwei Standardfehler gilt noch nicht als Vorsprung


def test_schaetzer_verdikte():
    z12 = {"est_gegen_exakt": 0.96, "zwei_laeufe": 0.94, "n": 60, "exakt_ab": 0.87}
    kind, text = ev.verdict_schaetzer("1 nächster Nachbar", 100, 12, z12, 1200, 4096)
    assert kind == "success" and "100 Reihenfolgen (1200 von 4096 Abrufen)" in text and "**0,96**" in text and "zweier Läufe 0,94 (60 Trainingsmengen)" in text and "kostet 0,87" in text and "Ab K = 342" in text
    assert ev.verdict_schaetzer("m", 10, 12, dict(z12, est_gegen_exakt=0.80), 120, 4096)[0] == "info"
    z30 = {"treffer": 0.65, "zwei_laeufe": 0.87, "n": 30, "gegen": {"ridge1": 0.55, "ridge10": 0.5, "nn1": 0.43}}
    kind, text = ev.verdict_schaetzer("m", 100, 30, z30, 3000, 2 ** 30)
    assert kind == "info" and "**65 %** der verfälschten Punkte" in text and "über 30 Trainingsmengen" in text and "nicht gemessen" in text and "Zufall 6,7 %" in text and "Ridge α 1 55 %" in text and "α 10 50 %" in text and "1-NN 43 %" in text
    assert "keine vorgerechnete Zählung" in ev.verdict_schaetzer("m", 30, 30, dict(z30, treffer=None), 900, 2 ** 30)[1]
