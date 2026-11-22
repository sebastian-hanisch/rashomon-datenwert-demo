"""Feste Texte der App (einmal hier, damit README und App denselben Wortlaut haben; `tests/test_texts.py` vergleicht)."""

TITEL = "Gleich gut, andere Antwort? Rashomon-Menge und der Wert eines Trainingspunkts"

EINLEITUNG = """
Viele Modelle sind auf denselben Daten **gleich gut**, und ihre Erklärungen stimmen nur zum Teil überein: im Mittel ähnlich, bei einzelnen Paaren deutlich verschieden. Die **Rashomon-Menge** (Breiman 2001; Fisher, Rudin, Dominici 2019) ist die Menge der Modelle eines festen Gitters, deren Fehler höchstens um eine **Toleranz** über dem des besten liegt. Diese Demo misst sie auf einem **erfundenen** Vehikel (Container-Verweilzeit, die wahre Funktion μ ist bekannt) an 18 Historien mit je 60 Modellen in vier Klassen: Wie groß ist die Menge, geben ihre Modelle dieselbe Wichtigkeit, liegt der Unterschied an der Klasse, und wie sicher ist die Menge selbst?

Ein eigener Abschnitt **🧪 Datenwert** (ohne Zusage für den Betrieb) stellt dieselbe Frage auf der Datenachse: **Welcher Trainingspunkt nützt, und wie verlässlich ist diese Zahl?** Weiter unten: zwei Experimente (🔬), der Abschnitt **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Wer die Messung zuerst ohne Fachbegriffe verstehen will, öffnet „💬 In einfachen Worten“; wie sie funktioniert, steht im Expander „So funktioniert die Messung“.
"""

SO_FUNKTIONIERT = """
1. **Vehikel:** ein erfundener Generator für Container-Verweilzeiten mit sechs Merkmalen (Art, Kunde, Zoll, Wochenende, Vorlauf und Gewicht; das Gewicht ist reines Rauschen und geht nicht in die wahre Funktion μ ein); Zielgröße ist ln(Verweilzeit). Es gibt keine reale Datenquelle.
2. **Gitter:** 60 Modelle je Historie bei 1000 Trainingszeilen: 24 Boosting, 18 Random Forest, 12 kleine Netze, 6 lineare (Ridge) Modelle. Das Gitter ist vom Erheber festgelegt; es ist **eingefroren**, die App trainiert nie.
3. **Menge:** ein Modell gehört dazu, wenn sein Fehler höchstens (1 + ε) mal so groß ist wie der des besten; der Fehler ist der MSE gegen y auf 3000 Testzeilen oder, als Variante, auf 300 Validierungszeilen.
4. **Wichtigkeit:** Mittel der Beträge der Shapley-Beiträge (interventional, Hintergrund 25 Trainingszeilen) über 30 Zeilen, oder die Permutationswichtigkeit. Gemessen wird die Rangkorrelation zwischen je zwei Modellen der Menge, innerhalb und zwischen Klassen.
5. **Datenwert:** der Shapley-Wert über Trainingspunkte statt über Merkmale; Nutzen einer Koalition ist minus der Fehler des auf ihr trainierten Modells auf einer Prüfmenge. Ein Beispiel mit einer Trainingsmenge aus 8 Punkten rechnet die App live, die Zählungen über 150 bzw. 600 Trainingsmengen sind vorgerechnet.
"""

GRENZEN = """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Ein Vehikel, sechs Merkmale, ein Funktional (interventional)** | Andere Funktionale geben andere Beiträge; hier nicht gemessen. | eigene Demo der Reihe |
| **Festes Gitter von 60 Modellen, vom Erheber festgelegt** | Ein anderer Nachbau des Gitters gab bei enger Toleranz eine andere Größe der Menge (Messung der Planung, hier nicht wiederholt): die Größe dieser Zahl hängt am Gitter, nur die Richtung gilt. | - |
| **Das Netz ist auf μ abgestimmt** | Wahrscheinlich ist deshalb ein Netz nach Testfehler in jeder Historie das beste Modell (nach Validierungsfehler in 14 von 18, sonst Boosting) und bestimmt enge Mengen; dass es die Wahrheit je Funktional trifft, ist wahrscheinlich eine Folge der Abstimmung, ein Gegenexperiment fehlt (ein schwächer abgestimmtes Gitter ist nicht gemessen). Auch die nicht auf μ abgestimmten linearen Modelle treffen sie (bei 10 % und Shapley-Wichtigkeit). | - |
| **Relative Toleranz auf einem verrauschten Ziel** | Der Fehler gegen y enthält die Rauschvarianz; eine Toleranz von 5 % des Testfehlers lässt Modelle zu, deren Fehler gegen μ sehr viel stärker abweicht. | - |
| **n = 1000 Trainingszeilen, nur ein Verlust, Wichtigkeit aus 30 Zeilen** | Andere Trainingsgrößen, andere Verluste und größere Zeilenmengen sind nicht gemessen. | eigene Demo der Reihe |
| **Datenwert: 8 bis 30 Trainingspunkte, saubere Prüflabels, eine Art der Verfälschung** | Verfälschte Prüflabels, Ausreißer in den Merkmalen, Duplikate, Klassifikation, große Mengen und Gradientenverfahren sind nicht gemessen; kein Data Shapley mit Konvergenzkriterium. | - |
| **Gegenverfahren ohne Prüfmenge sind meine Wahl** | Das Residuum im Ridge-Modell auf den übrigen Punkten ist kein Verfahren aus der Literatur. | - |
| **Kein Nutzen im Betrieb** | Dass Erklärungen oder Datenwerte in Logistik, Lager oder Fertigung zu besseren Entscheidungen führen, ist nicht gemessen und wird nicht behauptet. | - |
"""

TAB_SATZ = "Gemessen für dieses Vehikel, 8 bis 30 Trainingspunkte und diese Modelle; keine Aussage über Datenauswahl im Betrieb."

REIHENFOLGE_ZEILE = (
    "Einordnung statt Experiment (Messung der Planung, in dieser Demo **nicht nachgerechnet**; Quelle arXiv 2603.22346, nur Zusammenfassung gelesen, unbegutachtet; das Abstract nennt diese Zahlen nicht, ihre Herkunft ist nicht belegt): "
    "Bei einem Zwilling, der eine exakte Kopie des Vorlaufs ist, kreuzt der Anteil des Zwillings die 0,5-Marke, wenn man die Spalte vorn statt hinten setzt, bei Boosting in 44 % der 32 Modelle; die Mittelung "
    "über vier Modell-Zufalls-Seeds senkt die Streuung über Historien von 0,12 auf 0,03. Bei einem verrauschten Zwilling ändert die Reihenfolge bei Boosting ohne Subsampling nichts (0,02) und die Mittelung nichts "
    "(0,13 gegen 0,14). Die Aufteilung auf Zwillinge selbst gehört nicht in diese Demo."
)

FORMELN = r"""
**Rashomon-Menge, Überlapp, Klassenanteil.** Mit dem besten Fehler $L^* = \min_{g \in \mathcal F} L(g)$ ist

$$\mathcal R(\varepsilon) = \{ f \in \mathcal F : L(f) \le (1 + \varepsilon)\, L^* \}.$$

Für zwei Mengen $T$ und $V$ ist der Überlapp (Jaccard-Index) $J = \lvert T \cap V \rvert / \lvert T \cup V \rvert$. Der Varianzanteil der Klasse an einer Größe $a$ (hier der Art-Anteil) ist $\eta^2 = SS_{\text{zwischen}} / SS_{\text{gesamt}}$ mit den Quadratsummen zwischen den Klassenmitteln und insgesamt.

**Wichtigkeit eines Modells.** Der Beitrag $\phi_j(x)$ ist der interventionale Shapley-Wert des Merkmals $j$ für die Zeile $x$ mit dem Hintergrund $B$ (25 Trainingszeilen), $d = 6$ Merkmale:

$$v_x(S) = \frac{1}{\lvert B \rvert} \sum_{b \in B} f\big(x_S, b_{\bar S}\big), \qquad \phi_j(x) = \sum_{S \subseteq \{1,\dots,d\} \setminus \{j\}} \frac{\lvert S \rvert!\,(d - \lvert S \rvert - 1)!}{d!}\,\big(v_x(S \cup \{j\}) - v_x(S)\big).$$

Die Wichtigkeit ist $I_j = \frac{1}{\lvert Z \rvert} \sum_{x \in Z} \lvert \phi_j(x) \rvert$ über die Zeilen $Z$, der Art-Anteil $A = I_{\text{Art}} / (I_{\text{Art}} + I_{\text{Vorlauf}})$. Die Rangkorrelation zweier Wichtigkeitsvektoren mit mittleren Rängen $r_j$, $r'_j$ ist

$$\rho = \frac{\sum_j (r_j - \bar r)(r'_j - \bar r')}{\sqrt{\sum_j (r_j - \bar r)^2 \,\sum_j (r'_j - \bar r')^2}}.$$

**Datenwert.** Für die Trainingspunkte $N = \{1, \dots, n\}$ und eine Prüfmenge mit $m$ Zeilen ist der Nutzen der Koalition $S$ (das auf $S$ trainierte Modell $\hat f_S$)

$$v(S) = -\frac{1}{m} \sum_{k=1}^{m} \big(y_k - \hat f_S(x_k)\big)^2, \qquad v(\emptyset) = -\frac{1}{m} \sum_{k=1}^{m} \big(y_k - \bar y\big)^2,$$

der Datenwert ist der Shapley-Wert (Koalitionsformel, $2^n$ Koalitionen) und das Leave-one-out der Trainingspunkte die Differenz ohne diesen Punkt:

$$\varphi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{\lvert S \rvert!\,(n - \lvert S \rvert - 1)!}{n!}\,\big(v(S \cup \{i\}) - v(S)\big), \qquad \mathrm{LOO}_i = v(N) - v(N \setminus \{i\}).$$

Der Schätzer zieht $K$ Reihenfolgen $\pi_k$ und mittelt die Zuwächse: $\hat\varphi_i = \frac{1}{K} \sum_{k=1}^{K} \big(v(P_k^i \cup \{i\}) - v(P_k^i)\big)$ mit den Punkten $P_k^i$ vor $i$ in $\pi_k$; er braucht $K \cdot n$ Nutzenabrufe statt $2^n$. Die Summe der Datenwerte ist $v(N) - v(\emptyset)$ (Effizienz). Das Betragsmaß ist der relative Abstand $\lVert \hat\varphi - \varphi \rVert_2 / \lVert \varphi \rVert_2$.

Der Formelblock beschreibt die Messgrößen vollständig; die Modelle des Gitters sind beliebige trainierte Modelle und kein Teil der Formeln.

**Literatur.** Breiman (2001), *Statistical Modeling: The Two Cultures*, Statistical Science 16(3) (gelesen; Rashomon-Effekt). Fisher, Rudin, Dominici (2019), JMLR (arXiv-Fassung, nur Zusammenfassung; Model Class Reliance). Ghorbani, Zou (2019), *Data Shapley* (nur Zusammenfassung). Dong, Rudin (2020), Variable Importance Clouds (nur Zusammenfassung). Hwang u. a. (2026), „Explanation Multiplicity“, NeurIPS-2026-Poster (Posterseite). Preprints aus 2026 sind unbegutachtet.
"""
