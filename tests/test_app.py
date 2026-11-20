"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_expander_in_einfachen_worten_und_lesehilfe_verweisen_auf_die_erklaerseite():
    """Die Blöcke erzeugt tools/set_demo_explainer.py (Website-Repo) aus der Spezifikation der Erklärseite; hier nur, was die App davon braucht:
    kurzer Einsteigertext ohne Zahlen, Link auf die Seite, Lesehilfe mit Symboltabelle (inklusive Beitrag und Art-Anteil) und Link auf den Fachteil, die Lesehilfe nur einmal."""
    import re
    at = _fresh_app()
    simple = next(e for e in at.expander if e.label == "💬 In einfachen Worten")
    text = " ".join(m.value for m in simple.markdown)
    prose = re.sub(r"\[[^\]]*\]\([^)]*\)", "", text)
    assert 60 <= len(prose.split()) <= 160 and not re.search(r"\d", prose)
    assert "https://sebastianhanisch.net/gleich-gute-modelle-erklaert.html" in text
    math = next(e for e in at.expander if e.label == "📐 Mathematische Formulierung")
    first = math.markdown[0].value
    assert first.strip().startswith("**Lesehilfe.**") and "| Symbol | Bedeutung |" in first and "$\\phi_j(x)$" in first and "| $A$ |" in first
    assert "https://sebastianhanisch.net/gleich-gute-modelle-erklaert.html#fachleute" in first
    assert sum(m.value.count("**Lesehilfe.**") for m in math.markdown) == 1


def test_jedes_preset_laeuft_mit_kernfragen_experimenten_und_datenwert():
    import rsd_constants as C
    for name in C.PRESETS:
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        assert [h.value for h in at.subheader if h.value.startswith(("🔬", "🧪"))] == [
            "🔬 Experiment 1: Gleich gute Modelle", "🔬 Experiment 2: Klasse oder Einstellung?", "🧪 Datenwert: der Wert eines Trainingspunkts (ohne Zusage)"]
        assert any(h.value == "🚧 Wo die Annahmen enden" for h in at.subheader) and len(at.tabs) == 3


def test_jede_auswahl_der_auswahlregler_laeuft():
    import rsd_constants as C
    at = _fresh_app()
    for key, art, optionen in (("krit_radio", "radio", list(C.KRITERIEN)), ("wicht_radio", "radio", list(C.WICHTIGKEITEN)), ("modell_select", "selectbox", list(C.MODELLE_A)),
                               ("shift_radio", "radio", list(C.SHIFTS)), ("modell_b_radio", "radio", list(C.MODELLE_B)), ("n_punkte_radio", "radio", list(C.N_SCHAETZER)),
                               ("m_select", "select_slider", list(C.MS)), ("k_select", "select_slider", list(C.K_WERTE)), ("tol_select", "select_slider", [2, 10, 20])):
        for o in optionen:
            getattr(at.sidebar, art)(key=key).set_value(o).run(timeout=TIMEOUT)
            assert not at.exception, (key, o, [str(e) for e in at.exception])


def test_klassen_auswahl_auch_leer_und_toggle_lineare_klasse():
    at = _fresh_app()
    at.sidebar.multiselect(key="klassen_multi").set_value(["Netz"]).run(timeout=TIMEOUT)
    assert not at.exception
    at.sidebar.multiselect(key="klassen_multi").set_value([]).run(timeout=TIMEOUT)
    assert not at.exception and any("Keine Klasse gewählt" in i.value for i in at.info)
    at.sidebar.multiselect(key="klassen_multi").set_value(["Boosting", "Random Forest", "Netz", "linear"]).run(timeout=TIMEOUT)
    at.sidebar.toggle(key="lin_toggle").set_value(False).run(timeout=TIMEOUT)
    assert not at.exception


def test_seed_knopf_und_permalink_wird_begrenzt():
    at = _fresh_app()
    alt = at.sidebar.number_input(key="seed_input").value
    at.sidebar.button[-1].click().run(timeout=TIMEOUT)
    assert not at.exception and at.sidebar.number_input(key="seed_input").value != alt
    at = AppTest.from_file(APP_PATH)
    at.query_params["tol"] = "7"
    at.query_params["hist"] = "99"          # außerhalb: auf 17 begrenzt
    at.query_params["m"] = "55"             # nicht erlaubt: Standard bleibt
    at.query_params["lin"] = "false"
    at.query_params["klassen"] = "Netz,gibt es nicht"
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.select_slider(key="tol_select").value == 7 and at.sidebar.slider(key="hist_slider").value == 17
    assert at.sidebar.select_slider(key="m_select").value == 100 and at.sidebar.toggle(key="lin_toggle").value is False
    assert at.sidebar.multiselect(key="klassen_multi").value == ["Netz"]
