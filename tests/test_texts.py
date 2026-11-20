"""Texte: README und App sagen dasselbe (zwei Fassungen werden verglichen, nicht von Hand synchron gehalten); keine ASCII-Umlaute, keine verbotenen Wörter in den festen Texten."""

import re
from pathlib import Path

import rsd_constants as C
import rsd_texts as X

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_grenzen_tabelle_der_app_steht_wortgleich_in_der_readme():
    assert X.GRENZEN.strip() in README


def test_readme_hat_die_pflichtabschnitte_in_der_reihenfolge():
    ueberschriften = re.findall(r"^## (.+)$", README, flags=re.M)
    erwartet = ["Warum dieses Problem", "Modell", "Methodik", "Befunde (gemessen, keine Behauptungen)", "Befunde und Korrekturen", "Ehrliche Grenzen", "Verifikation", "Dateistruktur",
                "🚧 Bewusst nicht enthalten / nicht gemessen", "Quellen", "Lokal ausführen", "Tests ausführen"]
    assert ueberschriften == erwartet


def test_feste_texte_ohne_verbotene_woerter_und_mit_umlauten():
    alle = " ".join([X.EINLEITUNG, X.SO_FUNKTIONIERT, X.GRENZEN, X.FORMELN, X.REIHENFOLGE_ZEILE, X.TAB_SATZ, " ".join(C.PRESET_HELP.values()), " ".join(C.PRESETS)])
    for verboten in ("Saatwert", "Schwanz", "trägt", "tragen", "Standardfall", "Phase 0", "geplant", "Stück"):
        assert verboten not in alle, verboten
    for ascii_umlaut in (" ae ", "ue ", "Waehr", "fuer ", "ueber", "koennen"):
        assert ascii_umlaut not in alle.replace("Reihenfolge", ""), ascii_umlaut


def test_keine_scheinpruefungen_in_den_tests():
    for p in (ROOT / "tests").glob("test_*.py"):
        text = p.read_text(encoding="utf-8")
        if p.name == "test_texts.py":
            continue
        assert "or True" not in text and "assert True" not in text, p.name


def test_formeln_haben_kein_ungeschuetztes_prozent():
    """KaTeX liest % als Kommentar (auch in \text{...}): in den Formeltexten steht kein einzelnes Prozentzeichen."""
    for text in (X.FORMELN,):
        assert "%" not in text.replace(r"\%", "")


def test_einleitung_nennt_den_expander_und_behauptet_nicht_mehr_als_gemessen():
    """Die Lesehilfe und der Expander „In einfachen Worten“ stehen in app.py (erzeugt von tools/set_demo_explainer.py); die Einleitung verweist darauf. Die Rangkorrelation zwischen den Klassen ist im Mittel 0,85,
    der kleinste Wert 0,31: „auseinander“ ohne Einschränkung wäre stärker als der Befund (`test_r3_*`)."""
    assert "öffnet „💬 In einfachen Worten“" in X.EINLEITUNG and not hasattr(X, "FORMELN_LESEHILFE")
    assert "gehen trotzdem auseinander" not in X.EINLEITUNG and "im Mittel ähnlich, bei einzelnen Paaren deutlich verschieden" in X.EINLEITUNG


def test_so_funktioniert_nennt_das_gewicht_als_rauschen_und_hat_keinen_trainingsmenge_satz():
    assert "reines Rauschen und geht nicht in die wahre Funktion μ ein" in X.SO_FUNKTIONIERT and "Trainingsmenge-Beispiel" not in X.SO_FUNKTIONIERT
    assert "Ein Beispiel mit einer Trainingsmenge aus 8 Punkten" in X.SO_FUNKTIONIERT


def test_dezimalkomma_in_den_festen_texten():
    for text in (X.EINLEITUNG, X.SO_FUNKTIONIERT, X.GRENZEN, X.REIHENFOLGE_ZEILE, " ".join(C.PRESET_HELP.values())):
        assert not re.search(r"(?<![\w.])\d\.\d", text), text[:80]
