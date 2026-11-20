"""Konstanten: Gitter, Toleranzen, Regler-Grenzen, Farben und Beispielszenarien (Presets)."""

N_HIST = 18                                   # Historien der Rashomon-Messung (Daten-Zufalls-Seeds 103 bis 120)
HIST_SEED0 = 103
N_MODELLE = 60                                # 24 Boosting, 18 Random Forest, 12 Netz, 6 linear
KLASSEN = ("Boosting", "Random Forest", "Netz", "linear")
KRITERIEN = ("Testfehler (3000 Zeilen)", "Validierungsfehler (300 Zeilen)")
WICHTIGKEITEN = ("Shapley", "Permutation")
TOL_PROZENT = tuple(range(2, 21))             # Toleranz in Prozent
DEFAULT_TOL = 10
DEFAULT_HIST = 0

# Datenwert
N_PUNKTE = 8
MODELLE_A = ("nn1", "knn3", "ridge0.1", "ridge1", "ridge10", "artmittel")
MODELLE_B = ("nn1", "ridge1")
MS = (10, 100, 1000)                          # Prüfzeilen; für jedes m liegen die Zählungen über viele Trainingsmengen vor
DEFAULT_M = 100
TRAIN_MIN, TRAIN_MAX, DEFAULT_TRAIN = 0, 149, 0
SHIFTS = ("keine", "+1,0 (etwa zwei Rauschbreiten)", "+2,0 (etwa vier Rauschbreiten)")
SHIFT_WERT = {SHIFTS[0]: 0.0, SHIFTS[1]: 1.0, SHIFTS[2]: 2.0}
N_SCHAETZER = (12, 30)
K_WERTE = (10, 30, 100, 300)
DEFAULT_K = 100
SEED_MAX, DEFAULT_SEED = 999999, 5

# Darstellung
COLOR_KLASSE = {"Boosting": "#2F6B65", "Random Forest": "#c9742b", "Netz": "#4c78a8", "linear": "#a05195"}
COLOR_TRUTH = "#222222"
COLOR_LINE = "#b04a4a"
COLOR_FALSCH = "#b04a4a"
COLOR_PUNKT = "#4c78a8"

PRESETS = {
    "Gleich gut, 10 %": {},
    "Enge Menge, 5 %": {"tol": 5},
    "Menge nach Validierung": {"krit": KRITERIEN[1]},
    "Datenwert: 10 Prüfzeilen": {"m": 10},
    "Datenwert: ein verfälschter Punkt": {"shift": SHIFTS[2]},
    "Datenwert: Schätzer, 100 Reihenfolgen": {"n_punkte": 12, "k": 100},
}
PRESET_HELP = {
    "Gleich gut, 10 %": "Voreinstellung: Toleranz 10 % auf dem Testfehler, Historie 1, Shapley-Wichtigkeit, mit linearen Modellen; Datenwert mit 100 Prüfzeilen.",
    "Enge Menge, 5 %": "Toleranz 5 %: die Menge besteht fast nur aus Netzen und Boosting, in keiner der 18 Historien aus Random Forest.",
    "Menge nach Validierung": "Die Menge nach dem Fehler auf nur 300 Validierungszeilen statt 3000 Testzeilen: eine andere Menge gleich guter Modelle.",
    "Datenwert: 10 Prüfzeilen": "Der Wert der Trainingspunkte mit nur 10 Prüfzeilen: zwei unabhängige Prüfmengen geben deutlich verschiedene Rangfolgen.",
    "Datenwert: ein verfälschter Punkt": "Ein Label ist um etwa vier Rauschbreiten verfälscht: hat der verfälschte Punkt den niedrigsten Datenwert?",
    "Datenwert: Schätzer, 100 Reihenfolgen": "12 Trainingspunkte: der Schätzer mit 100 gezogenen Reihenfolgen gegen die Aufzählung aller 4096 Koalitionen.",
}
