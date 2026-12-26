# Gleich gut, andere Antwort? Rashomon-Menge und der Wert eines Trainingspunkts – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-rashomon-datenwert-demo.streamlit.app/)**

Demo der Reihe **Beitrag und Beleg** (Feld „Modelle verstehen“) in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Demo zur Verlässlichkeit eines Beitrags (`erklaerung-verlaesslichkeit-demo`) misst die Streuung einer Erklärung **bei einem festen Modellverfahren**: Neu-Training, Zufall des Erklärers, Zeilenmenge. Diese Demo hebt die Annahme darunter auf: **dass es dieses eine Modell gibt.** Viele Modelle sind auf den Daten gleich gut, und welches man bekommt, hängt an der Klasse, an den Einstellungen und an der Wahl der Prüfdaten. Dieselbe Frage auf der Datenachse stellt ein Abschnitt **Datenwert** (ohne Zusage für den Betrieb): welcher Trainingspunkt nützt? Das ist **maschinelles Lernen als eigenständiges Thema** (Erklärbarkeit und Datenbewertung), mit einer Brücke zur Optimierung: Der Datenwert ist ein Shapley-Wert, also die Aufteilung eines Spiels über Trainingspunkte, und das Leave-one-out der Trainingspunkte ist die Sensitivität einer Entscheidung auf eine Datenzeile.

Vehikel ist ein **erfundener** Generator für Container-Verweilzeiten (kopiert aus `verweilzeit-demo`, wahre Regressionsfunktion μ bekannt, sechs Merkmale: Art, Kunde, Zoll, Wochenende, Vorlauf und Gewicht, wobei das Gewicht reines Rauschen ist und nicht in μ eingeht); die Verfälschung eines Labels im Datenwert-Abschnitt ist ebenfalls selbst gemacht. **Es gibt keine reale Datenquelle.** In den gelesenen Quellen gab es keine Messung, ob Erklärungen von Prognosemodellen oder Datenwerte in Logistik, Lager oder Fertigung zu besseren Entscheidungen führen; was die Zahlen für einen Betrieb heißen, wird hier nicht behauptet.

## Warum dieses Problem

„Die Rashomon-Menge“ ist ohne Prüfdatensatz und Toleranz keine feste Menge, und „der Wert eines Trainingspunkts“ ist ohne Modell und Prüfmenge keine feste Zahl. **Kernfragen:** (1) Wie viele Modelle sind gleich gut, und geben sie dieselbe Antwort? (2) Liegt der Unterschied an der Klasse oder an den Einstellungen? Im Datenwert-Abschnitt zusätzlich: (3) Welcher Trainingspunkt nützt, und wie verlässlich ist diese Zahl? (4) Findet der Wert den verfälschten Punkt, und was kostet das Schätzen?

## Modell

* **Rashomon-Menge** (nach Fisher, Rudin, Dominici 2019 und Dong, Rudin 2020, die auf Breimans Rashomon-Effekt verweisen): die Modelle eines festen Gitters, deren Fehler höchstens um die relative **Toleranz ε** über dem des besten liegt (relative Schwelle wie bei Dong und Rudin; Fisher u. a. setzen eine additive Schwelle an); Fehler ist der MSE gegen y auf **3000 Testzeilen** oder, als Variante, auf **300 Validierungszeilen**. Die Toleranz ist relativ zum Fehler des besten Modells (10 % heißt: höchstens das 1,1-Fache); der Regler der App reicht von 2 bis 20 % in Schritten von 1 %, die Befunde und Tests nennen 5, 10 und 15 %. Zähleinheiten: **Modelle** (60 je Historie), **Historien** (Daten-Zufalls-Seeds 103 bis 120, n = 1000 Trainingszeilen, 18 Stück), **Paare von Modellen**, Trainingsmengen, Reihenfolgen.
* **Gitter** (hier eindeutig festgeschrieben, `tools/rsd_make_rashomon.py`): 24 Boosting (Bäume 100/300, Tiefe 2/3/5, Lernrate 0,05/0,1, Subsampling-Anteil 1,0/0,7), 18 Random Forest (100 Bäume, Merkmalsanteil 0,33/0,5/1, minimale Blattgröße 1/3/10, zwei Zufalls-Seeds), 12 kleine Netze (eine Schicht mit 8/16/32 Einheiten, L2-Regularisierungsstärke 1/3/10, dazu drei weitere Zufalls-Seeds der Standardeinstellung 16 Einheiten, Regularisierungsstärke 3; **auf R² gegen μ abgestimmt**, also bewusst das glatteste brauchbare Netz) und 6 lineare Ridge-Modelle (α 0,1/1/10, je ohne und mit dem Interaktionsterm Art × Vorlauf, einem zusätzlichen Merkmal aus dem Produkt der beiden; die Gitterpositionen 54 bis 56 haben ihn nicht, 57 bis 59 haben ihn).
* **Wichtigkeit:** Shapley (interventional, Hintergrund 25 Trainingszeilen, exakt aus 64 Koalitionen, Mittel von |Beitrag| über 30 Zeilen) oder Permutationswichtigkeit (3 Wiederholungen). **Wahrheit je Funktional:** derselbe Beitrag für die bekannte Funktion μ mit demselben Hintergrund und denselben Zeilen je Historie; der **Art-Anteil** Art / (Art + Vorlauf) ist die Kennzahl (Rang 1 ist keine Kennzahl: Art und Vorlauf liegen in der Wahrheit nahe beieinander, und welches Merkmal bei einem Modell vorn steht, folgt der Klasse und dem Wichtigkeitsmaß, Zählung in den Befunden). Die exakte Rechnung für die Grundgesamtheit des Generators gibt 0,537 (Messung der Demo `erklaerung-verlaesslichkeit-demo`, hier nicht neu gerechnet).
* **Zwei Maße, beide gezeigt:** Spearman-Rangkorrelation (mittlere Ränge bei Gleichstand; „nicht definiert“ bei konstanter Seite, gezählt, nicht als 0 gerechnet) und relativer L2-Abstand. **Beim Datenwert stimmen beide überein** (relativer L2 0,82 / 0,31 / 0,10 bei 10 / 100 / 1000 Prüfzeilen für 1 nächsten Nachbarn): anders als beim Erklärer-Zufall der Schwester-Demo ist das Betragsmaß hier kein Täuscher.
* **Datenwert** (Fachwort nach Ghorbani und Zou 2019; nicht der „Messwert“ aus anderen Demos): Spiel über N Trainingspunkte; Nutzen v(S) = minus mittlerer quadratischer Fehler des auf S trainierten Modells auf einer Prüfmenge, v(leer) = minus MSE der Prognose „Mittel aller Trainingswerte“ (eine Konvention: verschiebt jeden Datenwert um dieselbe Zahl, ändert keine Rangfolge; getestet). Datenwert = exakter Shapley-Wert (Koalitionsformel) oder **Schätzer** aus K Reihenfolgen (K · N Nutzenabrufe; ausdrücklich **kein** Data Shapley mit Konvergenzkriterium). Zweites Maß: **Leave-one-out der Trainingspunkte** (nicht das Leave-one-out der Linienkonvention, bei dem ein Merkmal fehlt). Modelle im Nutzen: 1 nächster Nachbar, 3 nächste Nachbarn, Ridge (α 0,1 / 1 / 10; Dualform), Mittel je Art.
* **Eingefroren.** Die App trainiert nie ein Modell (kein scikit-learn zur Laufzeit): `data/rsd_rashomon.npz` (18 Historien × 60 Modelle × 17 Zahlen) und `data/rsd_datenwert.json` (Zählungen über 150, 600 und 60 bzw. 30 Trainingsmengen). Der Datenwert **einer** Trainingsmenge wird live gerechnet (2^8 Koalitionen, NumPy, höchstens 0,4 Sekunden mit Ridge bei 1000 Prüfzeilen; der Schätzer mit 30 Punkten und 300 Reihenfolgen braucht mit Ridge 1,0 Sekunden und läuft unter einem Spinner; die Zusammenfassung über 18 Historien bei neuer Toleranz 0,9 Sekunden; gemessen auf einer durch andere Läufe belasteten Maschine). Herkunft und Stand: `data/QUELLE.json`.

## Methodik

Seitenleiste mit sechs Beispielszenarien (Gleich gut, 10 %; Enge Menge, 5 %; Menge nach Validierung; Datenwert mit 10 Prüfzeilen; Datenwert mit einem verfälschten Punkt; Datenwert mit Schätzer und 100 Reihenfolgen), zwei Kernfragen mit live berechneten Verdikten vor den Experimenten, dann vier Abschnitte:

1. **Gleich gute Modelle.** Streudiagramm Fehler gegen Art-Anteil je Modell, Menge markiert, Wahrheit je Funktional als Linie; Zählung der Klassen in den Mengen; Rangkorrelation je Paar innerhalb und zwischen Klassen; Verdikt zur Menge selbst (Jaccard von Test- gegen Validierungsmenge).
2. **Klasse oder Einstellung?** Art-Anteil je Klasse in den Mengen aller 18 Historien gegen die Wahrheit je Funktional; Varianzanteil der Klasse (eta²); Rang 1 der Wichtigkeit (insgesamt und nach Klasse).
3. **Datenwert (ohne Zusage), drei Tabs.** *a) Prüfmenge und Modell:* Datenwerte der 8 Trainingspunkte für zwei unabhängige Prüfmengen, Verteilung über 150 Trainingsmengen, Leave-one-out mit Gleichständen („kein Rang“), Wechsel des Modells (15 Paare). *b) Findet der Wert den verfälschten Punkt?* Datenwerte mit markiertem Punkt, Leave-one-out und mein Gegenverfahren ohne Prüfmenge (Residuum), Datenauswahl (Fehler auf 3000 Referenzzeilen nach Weglassen eines Punkts), Zählung über 600 Trainingsmengen. *c) Der Schätzer:* 12 Punkte gegen die Aufzählung, 30 Punkte nur als Schätzer, Kosten K · N gegen 2^N.
4. **Einordnung statt Experiment:** Boosting-Reihenfolge und Zwillinge (Zahlen der Planung, hier nur zitiert, **nicht nachgerechnet**).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für **dieses Vehikel, dieses feste Gitter von 60 Modellen in vier Klassen, n = 1000 Trainingszeilen, interventionales Funktional** (Rashomon) bzw. **8 bis 30 Trainingspunkte, 1 nächsten Nachbarn und Ridge, quadratischen Fehler, eine Art der Verfälschung** (Datenwert). „Spanne“ ist kleinster bis größter Wert über die 18 Historien. Zahlen aus der Planung werden mit Verweis zitiert, hier nicht Gemessenes ist so gekennzeichnet.

| Frage | Befund | Test |
|---|---|---|
| Größe der Menge, Median je Historie von 60 (Spanne), Testfehler | ε = 5 %: 9 (4 bis 21), zusammen 177 Modelle: Boosting 44, Random Forest 0, Netz 128, linear 5; ε = 10 %: 26,5 (13 bis 38), 462: 191 / 39 / 178 / 54; ε = 15 %: 38,5 (30 bis 46), 680: 281 / 111 / 193 / 95. Das beste Modell nach Testfehler ist in 18 von 18 Historien ein Netz (nach Validierungsfehler in 14 von 18; in den übrigen vier, den Historien 2, 9, 14 und 17, ist es Boosting); bei enger Toleranz (5 %) besteht die Menge fast nur aus Netzen und Boosting, in keiner der 18 Historien aus Random-Forest-Modellen (bei 10 % sind es 39 Random-Forest-Modelle) | `test_r1_r2_*`, `test_r2_*` |
| Rangkorrelation der Shapley-Wichtigkeit zwischen je zwei Modellen der Menge (Paare nach Klasse; Mittel je Historie in Klammern) | gleiche Klasse 0,98 (561 Paare) / 0,97 (2038) / 0,95 (3627) und verschiedene Klassen **0,84 (401 Paare; je Historie 0,81, Spanne 0,60 bis 0,96) / 0,85 (4022; 0,86, 0,71 bis 0,96) / 0,84 (9116; 0,84, 0,68 bis 0,92)** bei ε = 5 / 10 / 15 %; kleinster Wert über alle Paare (gleiche und verschiedene Klassen, alle 18 Historien zusammen) 0,60 / 0,31 / 0,20; bei ε = 10 % liegen 535 von 4022 Paaren verschiedener Klassen unter 0,7 (13 %) | `test_r3_*` |
| dasselbe in jeder Historie | zwischen den Klassen kleiner als innerhalb in allen Historien, in denen es beide Paargruppen gibt (9 von 9 bei 5 %, 18 von 18 bei 10 und 15 %) | `test_r3_zwischen_klassen_*` |
| Permutationswichtigkeit, Menge nach Validierungsfehler | Permutation bei 10 %: gleiche Klasse 0,98, verschiedene 0,94; Validierungsmenge: verschiedene Klassen 0,81 / 0,82 / 0,83, gleiche 0,97 / 0,96 / 0,95, kleinster Wert 0,31 / 0,26 / 0,20 | `test_r3_permutations*` |
| Art-Anteil je Klasse in der Menge, Shapley-Wichtigkeit (Wahrheit je Funktional 0,54, Spanne 0,49 bis 0,57; in der Wahrheit hat die Art in 17 von 18 Historien die größte Wichtigkeit aller sechs Merkmale) | ε = 10 %: Boosting 0,37, Random Forest 0,37, Netz 0,53, linear 0,53 (ε = 15 %: 0,36 / 0,35 / 0,53 / 0,53); **Netz und linear treffen die Wahrheit je Funktional (das Netz ist auf μ abgestimmt; von den sechs linearen Modellen haben drei den Interaktionsterm Art × Vorlauf, siehe Zeile „Lineare Modelle“), die Bäume liegen um 0,16 unter dem Netz und um etwa 0,17 unter der Wahrheit (0,54 minus 0,37)** | `test_r4_r5_*`, `test_wahrheit_je_funktional_*` |
| Varianzanteil der Klasse am Art-Anteil innerhalb der Menge (Mittel, Spanne; Historien mit mindestens zwei Klassen) | 0,94 (0,53 bis 1,00; 9 Historien) / 0,87 (0,37 bis 0,99; 18) / 0,85 (0,44 bis 0,97; 18) bei ε = 5 / 10 / 15 % | `test_r4_r5_*` |
| Rang 1 der Wichtigkeit in der 10-%-Menge (Zähleinheit Modelle) | Shapley: Art 225, Vorlauf 230, anderes 7 von 462 Modellen. Die Summe ist fast ausgeglichen, **folgt aber der Klasse** (Art / Vorlauf / anderes): Boosting 16 / 172 / 3, Random Forest 4 / 31 / 4, Netz 161 / 17 / 0, linear 44 / 10 / 0. „Anderes“ ist in allen sieben Fällen Zoll; das Gewicht (reines Rauschen) steht in der Menge nie vorn. Permutationswichtigkeit: Art 176, Vorlauf 286 (Boosting 0 / 191, Random Forest 0 / 39, Netz 156 / 22, linear 20 / 34), die Zählung hängt also auch am Maß. Die Modelle der Menge nennen zusammen fast gleich oft Art und Vorlauf; in der Wahrheit je Funktional steht die Art dagegen in 17 von 18 Historien vorn (Zähleinheit Historien) | `test_r7_*` |
| Lineare Modelle in der Menge | 54 von 108 (18 Historien × 6) in der 10-%-Menge. Die sechs Ridge-Modelle unterscheiden sich in α (0,1 / 1 / 10) und darin, ob sie den Interaktionsterm Art × Vorlauf haben (drei ohne, drei mit): 36 der 54 Modelle in der Menge haben ihn (bei 5 %: 5 von 5; bei 15 %: 53 von 95) | `test_wahrheit_je_funktional_*` |
| **Die Menge selbst hängt am Prüfdatensatz**: Jaccard Test- gegen Validierungsmenge (Mittel, Standardfehler, Spanne; kleiner als 1 in 18 von 18 Historien) | ε = 5 %: 0,35 (0,03; 0,20 bis 0,52), 47 % der Validierungsmenge nicht in der Testmenge, 39 % der Testmenge nicht in der Validierungsmenge (beide Anteile je Historie gerechnet, dann über die 18 Historien gemittelt); 10 %: 0,60 (0,04; 0,29 bis 0,87), 21 % und 25 %; 15 %: 0,76 (0,03; 0,46 bis 0,94), 11 % und 15 %; Median der Validierungsmenge 10,5 / 25 / 37,5 Modelle | `test_r6_*` |
| Datenwert a: Rangkorrelation der Datenwerte zweier unabhängiger Prüfmengen, 150 Trainingsmengen mit 8 Punkten (Mittel; Standardfehler höchstens 0,05) | **1-NN 0,49 / 0,85 / 0,96, Ridge α 1 0,40 / 0,85 / 0,97** bei 10 / 100 / 1000 Prüfzeilen; relativer L2 (Median) 0,82 / 0,31 / 0,10 und 0,87 / 0,29 / 0,11; gleicher bester Punkt in 22 / 59 / 83 % und 19 / 59 / 86 % | `test_d1_*` |
| Leave-one-out der Trainingspunkte, 10 Prüfzeilen | Rangkorrelation A gegen B im Mittel 0,20 (1-NN) und 0,27 (Ridge α 1), in allen sechs Modellen kleiner als beim Datenwert | `test_d1_leave_*` |
| Datenwert a: Wechsel des Modells bei 1000 Prüfzeilen (15 Paare) | Rangkorrelation 0,82 bis 0,95 (die drei Ridge-Paare 0,93, die übrigen zwölf 0,86), gleicher bester Punkt in 39 bis 84 %, gleicher schlechtester Punkt in 84 bis 97 %; nur Trainingsmengen, in denen beide Modelle höchstens 10 % im Fehler auseinander liegen (13 bis 105 von 150): 0,83 bis 0,96 | `test_d2_*` |
| Datenwert b: der verfälschte Punkt hat den niedrigsten Wert; Anteil der 600 Trainingsmengen (ein Label um +2,0, etwa vier mittlere Rauschbreiten, je nach Art zwischen gut zwei und acht; Zufall 12,5 %; Standardfehler 0,02) | 1-NN 0,76 / 0,80 / 0,81, Ridge α 1 0,74 / 0,79 / 0,80 bei 10 / 100 / 1000 Prüfzeilen; Leave-one-out der Trainingspunkte 0,49 / 0,78 / 0,83 und 0,52 / 0,67 / 0,71; mein Gegenverfahren ohne Prüfmenge (größtes Residuum, Ridge α 1 / α 10) 0,72 / 0,73 | `test_d3_*` |
| Datenwert gegen Residuum (gepaarte Differenz je Trainingsmenge, in Standardfehlern) | **vorn ab 100 Prüfzeilen**: 1-NN +0,08 (5,0) und +0,09 (5,6), Ridge +0,07 (4,2) und +0,08 (4,6); bei 10 Prüfzeilen nur +0,03 (1,9) und +0,01 (0,8): nicht unterscheidbar; das Gegenverfahren nutzt keine Prüfzeilen, der Vergleich ist nicht informationsgleich | `test_d3_*`, `test_d4_vorsprung_*` |
| Datenwert b: +1,0, etwa zwei mittlere Rauschbreiten | 1-NN 0,32 / 0,39 / 0,39, Ridge 0,34 / 0,36 / 0,38 gegen Residuum 0,37 (α 10: 0,36): **kein Vorsprung** (Differenzen −0,05 bis +0,02, nie mehr als zwei Standardfehler vor dem Residuum); in vier von zwölf Zellen (2 Modelle × 3 Prüfmengen × 2 Verfälschungen) liegt der Datenwert über zwei Standardfehler vorn, alle bei vier Rauschbreiten und ab 100 Prüfzeilen | `test_d4_*` |
| Datenauswahl (Fehler auf 3000 Referenzzeilen, Mittel über 600 Mengen, +2,0, 100 Prüfzeilen) | 1-NN: alle 8 Punkte 1,41, niedrigster Datenwert weg 0,93, Zufallspunkt weg 1,42, verfälschter Punkt weg (Orakel) 0,95; Ridge: 0,84 / 0,68 / 0,84 / 0,69. Weglassen des niedrigsten Datenwerts ist besser als alle 8 in 99 % (1-NN) bzw. 86 % (Ridge) der Mengen; **auch ohne Verfälschung** hilft es (1-NN 0,93 → 0,80, in 91 % der Mengen), bei nur 8 Punkten | `test_d5_*` |
| Datenwert c: Schätzer bei 12 Punkten (60 Trainingsmengen) | 100 Reihenfolgen (1200 von 4096 Abrufen): Rangkorrelation mit der Aufzählung 0,96 (1-NN) und 0,90 (Ridge); 300 Reihenfolgen 0,98 und 0,95; die Prüfmenge allein (100 Zeilen, A gegen B) kostet 0,87 und 0,84: der Schätzfehler ist bei K = 100 beim 1-NN kleiner (0,96 gegen 0,87), beim Ridge nur knapp (0,90 gegen 0,84, ohne Standardfehler, bei 60 Trainingsmengen nicht als gesichert zu lesen). Ab K = 342 ist Aufzählen billiger (4096 / 12) | `test_d6_*`, `test_teil6_*` |
| Datenwert c: 30 Punkte, zwei um +2,0 verfälscht (30 Trainingsmengen, 100 saubere Prüfzeilen) | Anteil der verfälschten Punkte (zwei je Menge, gemittelt über die 30 Mengen), die unter den zwei niedrigsten Werten liegen: 1-NN 65 % (K = 100) und 68 % (K = 300), Ridge 60 % und 68 % (Zufall 6,7 % der Punkte; Standardfehler eines Anteils aus 30 Mengen etwa 0,09); das ist nicht der Anteil der Mengen, in denen beide dort liegen (diese Zahl ist nicht gemessen, höchstens so groß wie der Punktanteil, Zufall 0,2 %); Gegenverfahren ohne Prüfmenge (die zwei größten Residuen), gleiche Zählung: Ridge α 1 55 %, α 10 50 %, 1-NN 43 % | `test_d7_*` |
| Handbeispiele von Hand (Brüche, Aufzählung aller Ausgänge) | Datenwerte (13/12, 13/6, 25/6, −47/12), der verfälschte Punkt hat den niedrigsten; Schätzer: der verfälschte Punkt allein niedrigster in 11/12 (K = 1) und 143/144 (K = 2) der Ausgänge; Rashomon von Hand (7 Teilmengen, Mengen 2, 3, 6 bei Toleranz 0, 1/100, 1); eta² = 9/10; Jaccard 2/5; Mittelung über Zufalls-Seeds 1/25 + (1/25)/s; drei Punkte: die Prüfmenge dreht die Rangfolge (Spearman −1) | `tests/test_handbeispiele.py` |

**Zweiter Blick auf die Größe der Menge.** Die Größe der Zahlen bei enger Toleranz hängt am Gitter: Ein anderer Nachbau des Gitters (Prüfung der Planung, hier nicht wiederholt) gab bei 5 % einen größeren Jaccard-Wert; nur die Richtung (kleiner als 1 in 18 von 18 Historien) ist belastbar, die Größe steht als Spanne 0,20 bis 0,52 (hier).

## Befunde und Korrekturen

Abweichungen von Plan und Vormessung:

* **Rashomon-Zahlen stimmen mit der Planung überein** (18 Historien, gleiche Modelle, gleiche Zufalls-Seeds): Mengengrößen, Klassenzähler, Rangkorrelationen, Art-Anteile, eta², Jaccard und Rang-1-Zähler sind dieselben Zahlen. Die Datenwert-Zahlen zu Abschnitt b und zum Schätzer bei 12 Punkten ebenso (bis auf eine Stelle bei Ridge, 0,90 statt 0,89 und 0,95 statt 0,94).
* **Datenwert a:** Rangkorrelation **0,49 / 0,85 / 0,96 (1-NN) und 0,40 / 0,85 / 0,97 (Ridge α 1)** statt 0,51 / 0,82 / 0,96 und 0,43 / 0,84 / 0,97 im Plan. Grund: Die Prüfmengen mit 10 und 100 Zeilen sind hier die ersten Zeilen derselben 1000 (genestet), im Plan je Größe eine eigene Ziehung. Die Unterschiede liegen innerhalb von ein bis zwei Standardfehlern.
* **Datenauswahl:** 600 statt 150 Trainingsmengen und eine eigene Referenz aus 3000 Zeilen: 1-NN alle 8 Punkte 1,41 → niedrigster Datenwert weg 0,93 (Plan: 1,349 → 0,908 bei m = 100, andere Referenz), Orakel 0,95; die Richtung ist dieselbe.
* **Schätzer bei 30 Punkten:** hier 60 / 65 % (K = 100) und 68 % (K = 300) der verfälschten Punkte unter den zwei niedrigsten Werten statt 79 bis 84 % in der Planung; Gegenverfahren 55 / 50 / 43 % statt 63 / 70 / 38 %. Der Datenwert liegt weiter vor allen drei Gegenverfahren (1-NN, K = 100: Abstand 0,10 bis 0,22), aber **nicht belegt über zwei Standardfehler** bei 30 Trainingsmengen; die Planzahl 0,84 ist hier nicht reproduziert (andere Trainingsmengen und Zufalls-Seeds, 30 Mengen).
* **Nicht gebaut:** der Regressionstest des V6-Nachbaus (0,33 und 0,71; Zweiklassen-Spielzeug der Koalitionen-Planung, Code liegt dort) und die Rashomon-Auswerter-Regression gegen die drei V1-Dateien (liegen in der Planung); statt der V1-Dateien prüft `tests/test_claims.py` die 18-Historien-Zahlen. Die Permutationswichtigkeit des linearen Modells ist von Hand gerechnet (kein scikit-learn-Modell); die Zahlen bei 10 % (0,98 / 0,94) stimmen mit der Planung überein.
* **Korrekturen nach der Erklärseite (2026-11-20):** Rang 1 nach Klasse und Messart ergänzt (nachgerechnet, `test_r7_*`); „Netz in jeder Historie das beste Modell“ auf den Testfehler bezogen (nach Validierungsfehler ist es in 4 von 18 Historien Boosting) und die Abstimmung als wahrscheinliche, nicht geprüfte Ursache gekennzeichnet; Minima der Rangkorrelation an ε = 10 % gebunden; Interaktionsterm Art × Vorlauf der linearen Modelle erklärt; „Erklärungen gehen auseinander“ abgeschwächt auf „im Mittel ähnlich, bei einzelnen Paaren deutlich verschieden“; Bezug der Toleranz (Prozent des Fehlers des besten Modells), Regler 2 bis 20 % und Verdikt-Schwellen in README und App benannt.
* **Regler:** Prüfzeilen m nur 10 / 100 / 1000 (Plan: „10 bis 1000“, dafür liegen die Zählungen über 150 bzw. 600 Mengen vor); „Zufalls-Seed (Vorschau)“ in Experiment 1 entfällt (nichts würfelt dort); der Tab ist als drei Streamlit-Tabs gebaut.

## Ehrliche Grenzen

Dieselbe Tabelle wie in der App („🚧 Wo die Annahmen enden“):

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

Ausführlicher:

* Die Rashomon-Messung hat **eine** Gitterdefinition und 18 Historien; die Zahlen sind Spannen über Historien, nie Punktzahlen (das Minimum der Rangkorrelation über alle Paare sinkt bei ε = 10 und 15 % mit mehr Historien, von 0,49 bei den ersten neun auf 0,31 bzw. 0,20 bei allen 18; bei 5 % bleibt es 0,60; die Zahlen stammen aus der Planung und sind hier bei 5, 10 und 15 % nachgerechnet, `test_r3_minimum_*`).
* **Verdikt-Schwellen** sind Festlegungen der Demo ohne statistische Herleitung und bestimmen nur die Farbe eines Verdikts: Warnung, wenn die Rangkorrelation zwischen Klassen im Mittel unter 0,9 liegt (Experiment 1), der Jaccard-Wert im Mittel unter 0,8, die Rangkorrelation der Datenwerte unter 0,7 (Erfolg erst ab 0,9); ein Vorsprung vor dem Residuum zählt erst über zwei Standardfehler (`tests/test_verdicts.py`). Keine Zahl der Befunde hängt an ihnen.
* **Datenwert ohne Zusage:** Der Abschnitt ist ein Tab; ob er nach dem Bau reicht, entscheidet der Betreiber. Gemessen für dieses Vehikel, 8 bis 30 Trainingspunkte, diese Modelle; **keine Aussage über Datenauswahl im Betrieb**. Mit nur 8 Punkten sind einige Modelle schlechter als die Prognose „Mittel der Trainingswerte“ (Plan: 1-NN in 95 % der Trainingsmengen; hier nicht neu gezählt).
* Zahlen gemessen unter Windows, Python 3.14, scikit-learn 1.9. Die eingefrorenen Dateien werden auf jeder Plattform gleich gelesen; die Neurechnung ist im Test ein Band (Boosting, Random Forest, linear 1e-6, Netz 1e-2). **Linux-Lauf** (Docker, Python 3.12, frische Installation) am 2026-11-20: grün; das Netz weicht dort bis 4,5e-3 ab (Windows unter 3e-3), darum das weitere Band.
* Die **Einordnung** zu Boosting-Reihenfolge und Zwillingen zitiert eigene Zahlen der Planung (8 Historien × 4 Modell-Zufalls-Seeds, 32 Modelle), in dieser Demo **nicht nachgerechnet**; Anlass ist arXiv 2603.22346 (First-Mover-Bias beim Boosting, unbegutachtet), aus dem die Zahlen nicht stammen: bei einem Zwilling als exakter Kopie des Vorlaufs kreuzt der Anteil des Zwillings die 0,5-Marke, wenn man die Spalte vorn statt hinten setzt, bei Boosting in 44 % der 32 Modelle, und die Mittelung über vier Modell-Zufalls-Seeds senkt die Streuung über Historien (Zwilling hinten) von 0,12 auf 0,03; bei einem verrauschten Zwilling ändern die Reihenfolge 0,02 und die Mittelung nichts (0,13 gegen 0,14). Die Aufteilung auf Zwillinge gehört nicht hierher.
* Kein Intervall, keine Konfidenzaussage; Menschenstudien sind nicht Gegenstand.

## Verifikation

* **Handbeispiele** des Plans (Datenwerte, Schätzer aus allen Ausgängen, Rashomon von Hand, eta², Jaccard, Mittelung über Zufalls-Seeds, Zählungen, Datenwert mit drei Punkten) als exakte Tests (`tests/test_handbeispiele.py`); die Repo-Funktionen laufen auf den Handspielen.
* **Orakel** (anderer Rechenweg): Koalitionsformel gleich alle N! Reihenfolgen (N = 4, 6, 8; 1-NN und Ridge), Effizienz, Schätzer mit allen N! Reihenfolgen gleich exakt, Mittel vieler Läufe mit K = 1 im Band von 4,5 Standardfehlern; Rangkorrelation und eta² gegen scipy; 1-NN und Ridge (Dualform) gegen scikit-learn; lineares Modell gegen die geschlossene Form; Rashomon-Auswerter gegen eine Schleife über alle Paare (`tests/test_oracle_datenwert.py`).
* **Eigenschaften und Randfälle** (Verschiebung von v(leer), Effizienz, Menge wächst mit der Toleranz und enthält das beste Modell, Menge mit einem Modell, alle Datenwerte gleich, N = 1 und 2, K = 1, Reglergrenzen), **Verdikte** (jede Schwelle, jede Zahl im Text), **Claims** (jede Zahl der Tabelle oben), **eingefrorene Daten** (Form, Zählung gegen Live-Rechnung der ersten Trainingsmengen, Neurechnung mit scikit-learn), **Kopie-Tests** (Generator, Zufallsstrom, Rangmaße und Aufzählung gegen Quelltext-Hashes), **Layout**, **App**, **Footer**, **Laufzeit-Importe**, **Texte**.
* Testzahl und Laufzeit: siehe „Tests ausführen“.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: Seitenleiste, Kernfragen, zwei Experimente, Tab Datenwert, 🚧 Grenzen, 📐 Formeln |
| `rsd_constants.py` | Gitter, Toleranzen, Regler-Grenzen, Beispielszenarien, Farben |
| `rsd_generator.py` | Kopie des Generators der Verweilzeit (Funktionen und Konstanten wortgleich) |
| `rsd_rng.py` | Kopie der SplitMix64-Vorlage |
| `rsd_rank.py`, `rsd_exact.py` | Kopien aus `erklaerung-verlaesslichkeit-demo` (Rangmaße; Aufzählung über Merkmale) |
| `rsd_models.py` | Modelle des Nutzens (1-NN, k-NN, Ridge Dualform, Mittel je Art) und Merkmalsmatrix |
| `rsd_datenwert.py` | Nutzen, Koalitionsformel, Leave-one-out, Schätzer, Residuen, Trainings- und Prüfmengen des Tabs |
| `rsd_rashomon.py` | Menge, Rangkorrelation je Paar, eta², Jaccard, Zusammenfassung über Historien |
| `rsd_tables.py` | Lesen der eingefrorenen Daten |
| `rsd_evaluation.py` | Auswertung und alle Verdikte als reine Funktionen |
| `rsd_presets.py` | Permalink (Begrenzen), Beispielszenarien (Schnellstart in der Seitenleiste, aktives hervorgehoben), Zufalls-Seed-Knopf |
| `rsd_texts.py`, `rsd_visualization.py`, `rsd_layout.py` | feste Texte, Plotly-Abbildungen (Achsen fest), fester Kopf |
| `data/` | `rsd_rashomon.npz`, `rsd_datenwert.json`, `QUELLE.json` |
| `tools/rsd_make_rashomon.py`, `tools/rsd_make_datenwert.py` | erzeugen und prüfen die eingefrorenen Daten (`--rechnen`, `--zusammen`, `--check` bzw. `--write`, `--check`) |
| `tests/` | Handbeispiele, Orakel, Eigenschaften, Randfälle, Verdikte, Claims, eingefrorene Daten, Kopien, Presets, Layout, App, Footer, Laufzeit-Importe, Texte |
| `requirements.txt` / `requirements-dev.txt` | Laufzeit (streamlit, numpy, plotly) / plus pytest, scipy, scikit-learn |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |

## 🚧 Bewusst nicht enthalten / nicht gemessen

* Andere Wertfunktionale, KernelSHAP, Streuung von Beiträgen über Neu-Training und Erklärer-Zufall (Schwester-Demo) und die Aufteilung auf Zwillinge: eigene Demos der Reihe, hier nur Verweis.
* Intervalle und ihre Abdeckung; andere Trainingsgrößen als n = 1000 (Rashomon) und 8 bis 30 Punkte (Datenwert); Klassifikation, verfälschte Prüflabels, Ausreißer und Duplikate; Data Shapley mit Konvergenzkriterium, Beta- und Banzhaf-Varianten; Teilordnungen und das Rashomon-Verhältnis; ein schwächer abgestimmtes Netz.
* Nachrechnen der Boosting-Reihenfolge, V6-Regressionstest, Nutzen in Betrieb, Logistik oder Recht, Menschenstudien.

## Quellen

Die Angaben zu den Quellen sind an frei zugänglichen Fassungen der Arbeiten geprüft, mit Ausnahme von Breiman (2001), der nach Fisher u. a. und Dong/Rudin zitiert wird. Die beiden arXiv-Arbeiten 2603.15821 und 2603.22346 sind unbegutachtet.

| Quelle | Verwendung |
|---|---|
| Breiman (2001), „Statistical Modeling: The Two Cultures“, Statistical Science 16(3) | Rashomon-Effekt (zitiert nach Fisher u. a.; selbst nicht gelesen) |
| Fisher, Rudin, Dominici (2019), JMLR 20 | Model Class Reliance: Spanne der Wichtigkeit über gut passende Modelle (Rashomon-Menge dort mit additiver Schwelle gegenüber einem Referenzmodell) |
| Dong, Rudin (2020), arXiv:1901.03209 | Variable Importance Clouds; Rashomon-Menge mit relativer Schwelle (Definition 2.1) |
| Ghorbani, Zou (2019), Data Shapley, ICML (PMLR 97) | Datenwert als Shapley-Wert über Trainingspunkte; dass Punkte mit niedrigem Wert Ausreißer und verfälschte Daten erfassen, ist ein Befund der Autoren, hier an einem kleinen erfundenen Fall nachgerechnet, nicht widerlegt |
| arXiv 2603.15821 (2026), unbegutachtet | Klassifikation: bei Modellen mit gleichen Vorhersagen stimmen die SHAP-Beiträge innerhalb einer Klasse stärker überein als zwischen Klassen; hier auf anderem Vehikel gemessen (Regression, gleich gute statt vorhersagegleiche Modelle), **keine Bestätigung der Quelle** |
| arXiv 2603.22346 (2026), unbegutachtet | First-Mover-Bias beim Boosting: bei korrelierten Merkmalen sammelt sich Wichtigkeit auf einem davon; Anlass der Einordnung, deren Zahlen aus der eigenen Planung stammen |
| Hwang u. a. (2026), „Explanation Multiplicity in SHAP“, NeurIPS 2026 (Track Evaluations and Datasets), arXiv:2601.12654 | Der L2-Abstand kann Instabilität unterschätzen, die rangbasierte Maße zeigen; beim Datenwert stimmen beide Maße hier überein (anderes Objekt, kein Beleg gegen die Quelle) |

**Keine Neuheitsaussage:** Rashomon-Mengen, Datenwert und Boosting-Reihenfolge sind Forschung (Vorbilder: Fisher u. a., Ghorbani/Zou); neu ist nur die nachrechenbare Vorführung mit Zähleinheit, Orakel gegen Aufzählung und bekannter Wahrheit.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite hat **163 Tests**: 11 Handbeispiele, 16 Orakel, 17 zu Eigenschaften und Randfällen, 9 Verdikte, 36 Claims, 9 zu den eingefrorenen Daten, 8 Kopie-Tests, 38 zu Presets und Layout, 8 App-Tests, 2 Footer-Tests, 1 Laufzeit-Import-Test und 8 Text-Tests. Laufzeit lokal (Windows, Python 3.14, seriell): 40 s am 2026-11-20 (am selben Tag 158 s bei durch andere Läufe belasteter Maschine).

Eingefrorene Daten neu erzeugen oder prüfen (scikit-learn nötig für Rashomon; je Historie etwa 30 Sekunden, der Datenwert rund 5 Minuten): `python tools/rsd_make_rashomon.py --rechnen 3 4 ...` und `--zusammen`, `python tools/rsd_make_datenwert.py --write` bzw. `--check`.

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
