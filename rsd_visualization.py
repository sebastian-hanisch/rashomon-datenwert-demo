"""Plotly-Abbildungen (alle Achsen fest: fixedrange, damit Touch-Scrollen nicht am Diagramm hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go

import rsd_constants as C


def _fest(fig, hoehe=360, **layout):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=50, r=20, t=40, b=50), legend=dict(orientation="h", y=-0.25), **layout)
    return fig


def build_streuung(h, wahr_spanne):
    """Fehler gegen Art-Anteil je Modell, Mitglieder der Menge gefüllt, die übrigen blass; Wahrheit je Funktional der Historie als Linie, Band über 18 Historien."""
    fig = go.Figure()
    fig.add_hrect(y0=wahr_spanne[1], y1=wahr_spanne[2], fillcolor=C.COLOR_TRUTH, opacity=0.10, line_width=0, annotation_text="Wahrheit je Funktional (18 Historien)", annotation_position="top left")
    fig.add_hline(y=h.wahrheit_art, line_dash="dash", line_color=C.COLOR_TRUTH, annotation_text="diese Historie", annotation_position="bottom right")
    for k, name in enumerate(C.KLASSEN):
        sel = h.aktiv & (h.klasse == k)
        if not sel.any():
            continue
        for ok, art_name, op in ((True, "in der Menge", 1.0), (False, "außerhalb", 0.25)):
            m = sel & (h.ok == ok)
            if m.any():
                fig.add_scatter(x=h.fehler[m], y=h.art[m], mode="markers", name=f"{name}, {art_name}", legendgroup=name, showlegend=ok,
                                marker=dict(color=C.COLOR_KLASSE[name], size=9 if ok else 6, opacity=op, line=dict(width=1 if ok else 0, color="white")))
    fig.update_xaxes(title="Fehler (MSE gegen y)")
    fig.update_yaxes(title="Anteil Art / (Art + Vorlauf)")
    fig.update_layout(title="Jedes Modell: Fehler gegen Art-Anteil der Wichtigkeit")
    return _fest(fig)


def build_klassen_zaehler(klassen_zahl):
    fig = go.Figure(go.Bar(x=list(C.KLASSEN), y=klassen_zahl, marker_color=[C.COLOR_KLASSE[k] for k in C.KLASSEN]))
    fig.update_yaxes(title="Modelle in den Mengen (18 Historien)")
    fig.update_layout(title="Welche Klassen stellen die Menge?", showlegend=False)
    return _fest(fig, hoehe=300)


def build_paare(rho_gleich, rho_verschieden):
    """Rangkorrelation je Paar von Modellen der Menge (diese Historie), gleiche Klasse gegen verschiedene Klassen, als Streifen."""
    fig = go.Figure()
    rng = np.random.default_rng(1)
    for name, v, farbe in (("gleiche Klasse", rho_gleich, C.COLOR_KLASSE["Netz"]), ("verschiedene Klassen", rho_verschieden, C.COLOR_KLASSE["Random Forest"])):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        fig.add_scatter(x=v, y=rng.uniform(-0.3, 0.3, len(v)) + (0.5 if name == "gleiche Klasse" else -0.5), mode="markers", name=name, marker=dict(color=farbe, size=5, opacity=0.5))
    fig.update_xaxes(range=[-1.05, 1.05], title="Rangkorrelation (Spearman)")
    fig.update_yaxes(visible=False, range=[-1.2, 1.2])
    fig.update_layout(title="Rangkorrelation der Wichtigkeit je Paar (diese Historie)")
    return _fest(fig, hoehe=280)


def build_klassen_art(st_, wahr):
    """Art-Anteil je gewählter Klasse (Mittel, Balken von kleinstem bis größtem Wert) gegen die Wahrheit je Funktional."""
    fig = go.Figure()
    for k in st_["klassen"]:
        if k not in st_["mean"]:
            continue
        name = C.KLASSEN[k]
        fig.add_bar(x=[name], y=[st_["mean"][k]], marker_color=C.COLOR_KLASSE[name], name=name, showlegend=False,
                    error_y=dict(type="data", symmetric=False, array=[st_["max"][k] - st_["mean"][k]], arrayminus=[st_["mean"][k] - st_["min"][k]]))
    fig.add_hline(y=wahr[0], line_dash="dash", line_color=C.COLOR_TRUTH, annotation_text="Wahrheit je Funktional", annotation_position="top left")
    fig.update_yaxes(range=[0, 1], title="Anteil Art / (Art + Vorlauf)")
    fig.update_layout(title="Art-Anteil je Klasse in der Menge (Mittel, kleinster bis größter Wert)")
    return _fest(fig, hoehe=320)


def build_datenwerte(phi_a, phi_b, titel, ytitel):
    """Datenwerte der 8 Trainingspunkte für zwei unabhängige Prüfmengen A und B."""
    x = [f"P{i + 1}" for i in range(len(phi_a))]
    fig = go.Figure()
    fig.add_bar(x=x, y=phi_a, name="Prüfmenge A", marker_color=C.COLOR_KLASSE["Boosting"])
    fig.add_bar(x=x, y=phi_b, name="Prüfmenge B", marker_color=C.COLOR_KLASSE["Random Forest"])
    fig.update_layout(barmode="group", title=titel, yaxis_title=ytitel)
    return _fest(fig, hoehe=320)


def build_verteilung(rho, mittel):
    """Rangkorrelation zweier Prüfmengen über die Trainingsmengen (vorgerechnet), als Histogramm."""
    v = np.asarray(rho, float)
    v = v[np.isfinite(v)]
    fig = go.Figure(go.Histogram(x=v, xbins=dict(start=-1, end=1.0001, size=0.1), marker_color=C.COLOR_PUNKT))
    fig.add_vline(x=mittel, line_color=C.COLOR_LINE, line_dash="dash", annotation_text=f"Mittel {mittel:.2f}".replace(".", ","))
    fig.update_xaxes(range=[-1.05, 1.05], title="Rangkorrelation der Datenwerte zweier Prüfmengen")
    fig.update_yaxes(title="Trainingsmengen")
    fig.update_layout(title="Verteilung über die Trainingsmengen", showlegend=False)
    return _fest(fig, hoehe=280)


def build_verfaelscht(phi, loo, res, c, verfaelscht):
    """Datenwert, Leave-one-out der Trainingspunkte und Residuum je Punkt; der verfälschte Punkt c ist markiert (bei verfälschter Menge)."""
    x = [f"P{i + 1}" for i in range(len(phi))]
    farben = [C.COLOR_FALSCH if (i == c and verfaelscht) else C.COLOR_PUNKT for i in range(len(phi))]
    fig = go.Figure()
    fig.add_bar(x=x, y=phi, name="Datenwert", marker_color=farben)
    fig.add_scatter(x=x, y=loo, mode="markers", name="Leave-one-out der Trainingspunkte", marker=dict(symbol="diamond", size=10, color=C.COLOR_TRUTH))
    fig.add_scatter(x=x, y=-np.asarray(res), mode="markers", name="minus Residuum ohne Prüfmenge (mein Gegenverfahren)", marker=dict(symbol="x", size=9, color=C.COLOR_KLASSE["Random Forest"]))
    fig.update_layout(title="Datenwerte der 8 Trainingspunkte" + (" (verfälschter Punkt rot)" if verfaelscht else " (ohne Verfälschung)"), yaxis_title="Wert (kleiner = schadet)")
    return _fest(fig, hoehe=340)


def build_auswahl(fehler):
    """Fehler auf 3000 Referenzzeilen nach Weglassen eines Punkts (Datenauswahl)."""
    namen = list(fehler)
    fig = go.Figure(go.Bar(x=namen, y=[fehler[n] for n in namen], marker_color=[C.COLOR_TRUTH if n.startswith("alle") else C.COLOR_PUNKT for n in namen]))
    fig.update_yaxes(title="MSE auf 3000 Referenzzeilen")
    fig.update_layout(title="Datenauswahl: einen Punkt weglassen, auf 7 Punkten neu trainieren", showlegend=False)
    return _fest(fig, hoehe=320)


def build_schaetzer(exakt, e1, e2, cs=()):
    """Schätzer (zwei Läufe) gegen die Aufzählung (nur 12 Punkte) je Punkt; bei 30 Punkten die beiden verfälschten Punkte rot."""
    x = [f"P{i + 1}" for i in range(len(e1))]
    fig = go.Figure()
    if exakt is not None:
        fig.add_bar(x=x, y=exakt, name="Aufzählung (exakt)", marker_color=C.COLOR_TRUTH, opacity=0.35)
    fig.add_scatter(x=x, y=e1, mode="markers", name="Lauf 1", marker=dict(size=9, color=[C.COLOR_FALSCH if i in cs else C.COLOR_KLASSE["Boosting"] for i in range(len(e1))]))
    fig.add_scatter(x=x, y=e2, mode="markers", name="Lauf 2", marker=dict(size=9, symbol="diamond-open", color=C.COLOR_KLASSE["Random Forest"]))
    fig.update_layout(title="Datenwerte: Schätzer gegen Aufzählung" if exakt is not None else "Datenwerte: Schätzer, zwei Läufe (verfälschte Punkte rot)", yaxis_title="Datenwert")
    return _fest(fig, hoehe=340)
