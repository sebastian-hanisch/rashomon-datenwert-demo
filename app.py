"""Gleich gut, andere Antwort? Rashomon-Menge und der Wert eines Trainingspunkts - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei Experimente auf einem erfundenen Vehikel (Container-Verweilzeit, bekannte Funktion mu): Wie viele Modelle sind gleich gut, und geben sie dieselbe Antwort? Klasse oder Einstellung?
Dazu ein Abschnitt Datenwert (ohne Zusage für den Betrieb). Die Modelle sind eingefroren (data/, erzeugt von tools/rsd_make_*.py); der Datenwert einer Trainingsmenge wird live gerechnet (NumPy).
Aufbau und Regeln: DEMO-PLAYBOOK.md (§2). Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import rsd_constants as C
import rsd_evaluation as ev
import rsd_models as M
import rsd_rashomon as RA
import rsd_tables as T
import rsd_texts as X
from rsd_layout import dunkles_design, kopf_css
from rsd_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params
from rsd_visualization import (build_auswahl, build_datenwerte, build_klassen_art, build_klassen_zaehler, build_paare, build_schaetzer, build_streuung, build_verfaelscht,
                               build_verteilung)

st.set_page_config(page_title=f"{X.TITEL} – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _pruefmenge(settings):
    return ev.pruefmenge(settings)


@st.cache_data(show_spinner=False)
def _verfaelscht(settings):
    return ev.verfaelscht(settings)


@st.cache_data(show_spinner=False)
def _schaetzer(settings):
    return ev.schaetzer_lauf(settings)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in rsd_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title(f"🧭 {X.TITEL}")
st.markdown(X.EINLEITUNG)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gleich-gute-modelle-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Viele Rechenmodelle sind auf denselben Daten gleich gut. Die Demo legt eine Grenze fest, bis zu der ein Modell als gleich gut wie das beste gilt, und zählt, wie viele Modelle dazugehören. Dann lässt sie jedes dieser Modelle die Merkmale nach Wichtigkeit ordnen und vergleicht die Ordnungen.

Gleich gut heißt nicht gleiche Erklärung: Die Ranglisten von Modellen derselben Bauart sind ähnlicher als die von Modellen verschiedener Bauart, und bei zwei fast gleich wichtigen Merkmalen hängt es von der Bauart ab, welches vorn steht. Auch die Gruppe selbst ändert sich, wenn man sie an anderen Prüffällen misst. Die Daten sind erfunden, und ob das im Betrieb nützt, ist nicht gemessen. Der Abschnitt zum Datenwert ist ein eigenes Thema.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/gleich-gute-modelle-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Messung", expanded=True):
    st.markdown(X.SO_FUNKTIONIERT)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Beispielszenario ist hervorgehoben
    st.header("⚙️ Gleich gute Modelle")
    tol = st.select_slider("Toleranz ε (Prozent)", options=list(C.TOL_PROZENT), key="tol_select", help="Relativ zum Fehler des besten Modells: Bei 10 % gehört ein Modell zur Menge, wenn sein Fehler höchstens das 1,1-Fache des besten beträgt. Regler von 2 bis 20 %.")
    hist = st.slider("Historie", 0, C.N_HIST - 1, key="hist_slider", help="Eine von 18 Historien (Daten-Zufalls-Seeds 103 bis 120) mit je 60 Modellen. Gilt für Experiment 1; die Zählungen laufen über alle 18.")
    krit = st.radio("Menge nach", C.KRITERIEN, key="krit_radio", help="Fehler auf 3000 Testzeilen oder auf nur 300 Validierungszeilen: die Menge hängt an der Prüfmenge.")
    wicht = st.radio("Wichtigkeit", C.WICHTIGKEITEN, key="wicht_radio", horizontal=True, help="Shapley (Mittel von |Beitrag| über 30 Zeilen) oder Permutationswichtigkeit.")
    lin = st.toggle("Lineare Klasse im Gitter", key="lin_toggle", help="Ohne die sechs Ridge-Modelle bleiben 54 Modelle; der beste Fehler wird dann unter den übrigen bestimmt.")
    klassen = st.multiselect("Klassen (Experiment 2)", list(C.KLASSEN), key="klassen_multi", help="Welche Klassen in Experiment 2 verglichen werden.")
    st.header("🧪 Datenwert (8 Trainingspunkte)")
    modell = st.selectbox("Modell im Nutzen (Abschnitt a)", C.MODELLE_A, key="modell_select", format_func=lambda k: M.MODELL_NAMEN[k], help="Das Modell, dessen Prüffehler der Nutzen einer Koalition ist.")
    m = st.select_slider("Prüfzeilen m", options=list(C.MS), key="m_select", help="Wie viele Prüfzeilen den Nutzen bestimmen (je 150 bzw. 600 Trainingsmengen vorgerechnet).")
    train = st.slider("Trainingsmenge (Zufalls-Seed)", C.TRAIN_MIN, C.TRAIN_MAX, key="train_slider", help="Eine von 150 Trainingsmengen mit je 8 Punkten.")
    shift = st.radio("Verfälschung eines Labels (b)", C.SHIFTS, key="shift_radio", help="Ein zufälliger Punkt bekommt ein um diesen Betrag verschobenes Label (in ln-Verweilzeit; Rauschbreite etwa 0,5).")
    modell_b = st.radio("Modell (Abschnitte b und c)", C.MODELLE_B, key="modell_b_radio", horizontal=True, format_func=lambda k: M.MODELL_NAMEN[k])
    n_punkte = st.radio("Trainingspunkte (c)", C.N_SCHAETZER, key="n_punkte_radio", horizontal=True, help="12: Aufzählung möglich (4096 Koalitionen). 30: nur der Schätzer (2^30 Koalitionen).")
    k = st.select_slider("Reihenfolgen K (c)", options=list(C.K_WERTE), key="k_select", help="Wie viele Reihenfolgen der Schätzer zieht: K mal N Nutzenabrufe.")
    seed = st.number_input("Zufalls-Seed des Schätzers (c)", 0, C.SEED_MAX, key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"tol_select": int(tol), "hist_slider": int(hist), "krit_radio": krit, "wicht_radio": wicht, "lin_toggle": bool(lin), "klassen_multi": list(klassen), "modell_select": modell,
                   "m_select": int(m), "train_slider": int(train), "shift_radio": shift, "modell_b_radio": modell_b, "n_punkte_radio": int(n_punkte), "k_select": int(k), "seed_input": int(seed)})

s = ev.Settings(int(tol), int(hist), krit, wicht, bool(lin), tuple(klassen), modell, int(m), int(train), shift, modell_b, int(n_punkte), int(k), int(seed))
z_alle = ev.alle_historien(s.tol, ev.kriterium_index(s), ev.wichtigkeit_index(s), s.lin)
wahr = ev.wahrheit_art_spanne()

# --- Kernfragen (live, vor den Experimenten) ------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfragen")
st.markdown("**1. Wie viele Modelle sind gleich gut, und geben sie dieselbe Antwort?**")
kind, text = ev.verdict_gleich_gut(s.tol, s.krit, z_alle)
getattr(st, kind)(text)
st.markdown("**2. Liegt der Unterschied an der Klasse oder an den Einstellungen?**")
if len(s.klassen) == 0:
    st.info("Keine Klasse gewählt: in der Seitenleiste mindestens eine Klasse für Experiment 2 wählen.")
    kl = None
else:
    kl = ev.klasse_stats(s)
    kind, text = ev.verdict_klasse(s.tol, kl, wahr)
    getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Gleich gute Modelle")
h = ev.historie(s)
st.caption(f"Historie {s.hist + 1} von 18: {int(h.aktiv.sum())} Modelle im Gitter, **{int(h.ok.sum())} davon in der Menge** (Toleranz {s.tol} %: Fehler höchstens das {ev.fmt(1 + s.tol / 100)}-Fache des besten Modells, {s.krit}). Jeder Punkt ist ein Modell; "
           f"die Wichtigkeit ist die {s.wicht}-Wichtigkeit.")
c1, c2 = st.columns([3, 2])
with c1:
    st.plotly_chart(build_streuung(h, wahr), width="stretch", key="chart_streuung")
with c2:
    st.plotly_chart(build_klassen_zaehler(z_alle["klassen"]), width="stretch", key="chart_zaehler")
    c2a, c2b = st.columns(2)
    c2a.metric("Rangkorrelation, gleiche Klasse", ev.fmt(h.gleich) if np.isfinite(h.gleich) else "nicht definiert", help=f"{h.n_gleich} Paare in dieser Historie")
    c2b.metric("Rangkorrelation, verschiedene Klassen", ev.fmt(h.verschieden) if np.isfinite(h.verschieden) else "nicht definiert", help=f"{h.n_verschieden} Paare in dieser Historie")
st.plotly_chart(build_paare(h.rho_gleich, h.rho_verschieden), width="stretch", key="chart_paare")
jac, falsch, fehlt = RA.jaccard_je_historie(T.load().R, s.tol / 100, s.lin)
kind, text = ev.verdict_jaccard(s.tol, jac, falsch, fehlt)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Klasse oder Einstellung?")
if kl is None:
    st.info("Keine Klasse gewählt.")
else:
    st.caption(f"Art-Anteil der Wichtigkeit je gewählter Klasse in den Mengen aller 18 Historien (Toleranz {s.tol} %, {s.krit}); Linie: Wahrheit je Funktional der bekannten Funktion μ.")
    st.plotly_chart(build_klassen_art(kl, wahr), width="stretch", key="chart_klassen")
    st.info("Das Netz ist auf μ abgestimmt (bewusst das glatteste brauchbare Netz): dass es die Wahrheit je Funktional trifft, ist wahrscheinlich eine Folge der Abstimmung (ein Gegenexperiment fehlt) und kein Gütezeichen der Klasse; "
            "auch die nicht abgestimmten linearen Modelle treffen sie (gemessen bei 10 % und Shapley-Wichtigkeit); das Funktional ist interventional.")

st.markdown("---")

# --- Datenwert (ohne Zusage) ----------------------------------------------------------------------------------------------------------------------

st.subheader("🧪 Datenwert: der Wert eines Trainingspunkts (ohne Zusage)")
st.caption("„Datenwert“ ist hier das Fachwort nach Ghorbani und Zou (Shapley-Wert über Trainingspunkte), nicht der Messwert aus anderen Demos. " + X.TAB_SATZ)
tab_a, tab_b, tab_c = st.tabs(["a) Prüfmenge und Modell", "b) Findet der Wert den verfälschten Punkt?", "c) Der Schätzer"])

with tab_a:
    pm = _pruefmenge(s)
    v = ev.verteilung_a(s.modell, s.m)
    st.caption(f"Trainingsmenge {s.train} (8 Punkte), {M.MODELL_NAMEN[s.modell]}, zwei unabhängige Prüfmengen A und B mit je {s.m} Zeilen.")
    a1, a2 = st.columns([3, 2])
    with a1:
        st.plotly_chart(build_datenwerte(pm.phi_a, pm.phi_b, "Datenwerte: Prüfmenge A gegen B", "Datenwert"), width="stretch", key="chart_dw_ab")
    with a2:
        st.metric("Rangkorrelation A gegen B (diese Menge)", ev.fmt(pm.rho) if np.isfinite(pm.rho) else "nicht definiert")
        st.metric("Relativer L2-Abstand", ev.fmt(pm.l2))
        st.metric("Gleicher bester Punkt", "ja" if pm.bester_gleich else "nein")
    st.plotly_chart(build_verteilung(v["rho"], v["mean"]), width="stretch", key="chart_dw_verteilung")
    kind, text = ev.verdict_pruefmenge(M.MODELL_NAMEN[s.modell], s.m, v)
    getattr(st, kind)(text)
    st.markdown(f"**Leave-one-out der Trainingspunkte** (A): {pm.loo_gleichstaende} von 8 Werten sind mit einem anderen exakt gleich"
                + (" (**kein Rang**: Gleichstände)." if pm.loo_gleichstaende else ".")
                + (f" Über die 150 Trainingsmengen ist die Rangkorrelation A gegen B im Mittel {ev.fmt(v['loo_mean'])}, in {v['loo_undef']} Mengen nicht definiert." if np.isfinite(v["loo_mean"]) else ""))
    kind, text = ev.verdict_modellwechsel(ev.modellwechsel())
    getattr(st, kind)(text)

with tab_b:
    vf = _verfaelscht(s)
    verfaelscht = C.SHIFT_WERT[s.shift] > 0
    st.caption(f"Trainingsmenge {s.train} (8 Punkte), {M.MODELL_NAMEN[s.modell_b]}, saubere Prüfmenge mit {s.m} Zeilen; Verfälschung: {s.shift}. "
               + (f"Der verfälschte Punkt ist P{vf.c + 1}; sein Datenwert hat Rang {vf.rang} von 8 (1 = niedrigster)." if verfaelscht else f"Ohne Verfälschung (Punkt P{vf.c + 1} nur als Vergleichspunkt der Datenauswahl)."))
    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(build_verfaelscht(vf.phi, vf.loo, vf.residuum, vf.c, verfaelscht), width="stretch", key="chart_dw_falsch")
    with b2:
        st.plotly_chart(build_auswahl(vf.fehler), width="stretch", key="chart_dw_auswahl")
    tz = ev.trefferzahlen(s.shift, s.modell_b, s.m)
    if tz is None:
        st.info("Ohne Verfälschung gibt es keinen Punkt, den der Wert finden könnte. Rechts: auch ohne Verfälschung kann das Weglassen eines Punkts mit niedrigem Datenwert den Fehler senken (nur 8 Punkte).")
    else:
        kind, text = ev.verdict_verfaelscht(s.shift, M.MODELL_NAMEN[s.modell_b], s.m, tz)
        getattr(st, kind)(text)
    az = ev.datenauswahl_zaehlung(s.shift, s.modell_b, s.m)
    if az is not None:
        st.caption(f"Datenauswahl, Mittel über 600 Trainingsmengen ({'ohne Verfälschung' if not verfaelscht else s.shift}, {s.m} Prüfzeilen): alle 8 Punkte {ev.fmt(az['alle'], 3)}, niedrigster Datenwert weg {ev.fmt(az['dw'], 3)}, "
                   f"Zufallspunkt weg {ev.fmt(az['zufall'], 3)}, Orakel (Punkt c weg) {ev.fmt(az['orakel'], 3)}; der niedrigste Datenwert weg ist besser als alle 8 in {ev.pct(az['dw_besser_als_alle'])} der Mengen.")
    st.caption("Prüflabels sind sauber vorausgesetzt; mit verfälschten Prüflabels nicht gemessen.")

with tab_c:
    with st.spinner("Schätzer läuft ..."):
        sl = _schaetzer(s)
    st.caption(f"{s.n_punkte} Trainingspunkte, {M.MODELL_NAMEN[s.modell_b]}, {s.k} Reihenfolgen: {sl.abrufe} Nutzenabrufe statt {sl.abrufe_exakt}"
               + (f" (die Aufzählung wäre mit 2^30 Koalitionen nicht möglich)." if s.n_punkte == 30 else "."))
    st.plotly_chart(build_schaetzer(sl.exakt, sl.lauf1, sl.lauf2, sl.cs), width="stretch", key="chart_dw_schaetzer")
    if s.n_punkte == 12:
        c_a, c_b, c_c = st.columns(3)
        c_a.metric("Schätzer gegen exakt (Rangkorrelation)", ev.fmt(sl.rho_exakt) if np.isfinite(sl.rho_exakt) else "nicht definiert")
        c_b.metric("Zwei Läufe gegeneinander", ev.fmt(sl.rho_laeufe) if np.isfinite(sl.rho_laeufe) else "nicht definiert")
        c_c.metric("Niedrigster Punkt wie exakt", "ja" if sl.niedrigster_gleich else "nein")
    else:
        c_a, c_b = st.columns(2)
        c_a.metric("Verfälschte Punkte unter den zwei niedrigsten", ev.pct(sl.treffer))
        c_b.metric("Zwei Läufe gegeneinander", ev.fmt(sl.rho_laeufe) if np.isfinite(sl.rho_laeufe) else "nicht definiert")
    zz = ev.schaetzer_zaehlung(s.modell_b, s.n_punkte, s.k)
    kind, text = ev.verdict_schaetzer(M.MODELL_NAMEN[s.modell_b], s.k, s.n_punkte, zz, sl.abrufe, sl.abrufe_exakt)
    getattr(st, kind)(text)

st.info(X.REIHENFOLGE_ZEILE)

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(X.GRENZEN)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/gleich-gute-modelle-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Gitter $\mathcal F$ von Modellen, ein Verlust $L$ (mittlerer quadratischer Fehler) und für den Datenwert eine Trainingsmenge aus $N$ Punkten mit einer Prüfmenge. Gesucht sind die Rashomon-Menge, die Übereinstimmung der Wichtigkeiten ihrer Modelle und der Wert $\varphi_i$ jedes Trainingspunkts.

| Symbol | Bedeutung |
|---|---|
| $\mathcal F$ | Gitter von 60 Modellen (Boosting, Random Forest, Netz, linear) |
| $L(f)$ | Fehler des Modells $f$ (MSE gegen y auf Testzeilen oder Validierungszeilen) |
| $\varepsilon$ | relative Toleranz |
| $\mathcal R(\varepsilon)$ | Rashomon-Menge: Modelle mit höchstens $(1+\varepsilon)$ mal dem besten Fehler |
| $I_j(f)$ | Wichtigkeit des Merkmals $j$ im Modell $f$: Mittel von $\lvert \phi_j \rvert$ über 30 Zeilen |
| $\phi_j(x)$ | Beitrag des Merkmals $j$ für die Zeile $x$ (interventionaler Shapley-Wert, $d = 6$ Merkmale) |
| $A$ | Art-Anteil: Wichtigkeit der Art geteilt durch die Summe aus Art und Vorlauf |
| $\rho$ | Rangkorrelation (Spearman, mittlere Ränge bei Gleichstand) |
| $T, V$ | Menge nach Testfehler, Menge nach Validierungsfehler |
| $\eta^2$ | Varianzanteil der Klasse am Art-Anteil innerhalb einer Menge |
| $N$ | Zahl der Trainingspunkte |
| $v(S)$ | Nutzen der Koalition $S$ von Trainingspunkten (minus Prüffehler des auf $S$ trainierten Modells) |
| $\varphi_i$ | Datenwert des Punkts $i$ (Shapley-Wert über Trainingspunkte) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/gleich-gute-modelle-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(X.FORMELN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
