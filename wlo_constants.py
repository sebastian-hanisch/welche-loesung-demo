"""Konstanten: Auswahlmöglichkeiten, Standardwerte, Farben und Presets."""

BOTH = "beide"
EXIT_ONLY = "aus"
CONDITIONS = {EXIT_ONLY: "nur Ausfahrt", BOTH: "Ausfahrt und Einfahrt"}

RANDOM = "zufall"
FORWARD = "vorwaerts"
BACKWARD = "rueckwaerts"
REJECTION = "verwerfen"
METHODS = {
    RANDOM: "Neuziehen: zufällige Wahl",
    FORWARD: "Neuziehen: Liste vorwärts",
    BACKWARD: "Neuziehen: Liste rückwärts",
    REJECTION: "Alles neu würfeln (Verwerfen)",
}
RULE_METHODS = {RANDOM: "zufällige Wahl", FORWARD: "Liste vorwärts", BACKWARD: "Liste rückwärts"}   # Experimente 2 und 3
LIST_METHODS = (FORWARD, BACKWARD)

LIST_LABELS = {
    "zeile": "Zeile für Zeile",
    "spalte": "Spalte für Spalte",
    "senken": "erst alle Senken, dann alle Quellen",
    "senken_spalte": "erst alle Senken, dann alle Quellen (spaltenweise)",
    "aussen": "von außen nach innen (ausgesucht)",
    "gemischt": "gemischt (mit Listen-Seed)",
}

N_OPTIONS = (200, 780, 2000, 7800, 20000)
DEFAULT_N = 7800
SEED_MAX = 999999
DEFAULT_SEED = 1
DEFAULT_LIST_SEED = 1
DEFAULT_LIST = "zeile"
TABLE_MIN, TABLE_MAX, DEFAULT_TABLE = 1, 999, 1

COLOR_BAR = "#4c78a8"
COLOR_BAR_2 = "#b279a2"
COLOR_BAND = "rgba(150,150,150,0.22)"
COLOR_FAIR = "#333333"
COLOR_DOT = "#e45756"
COLOR_SINK = "#e45756"          # Kreuzung ohne Ausfahrt
COLOR_SOURCE = "#f2a900"        # Kreuzung ohne Einfahrt
COLOR_NODE = "#9aa5b1"
COLOR_STREET = "#5f6b76"
COLOR_CHANGED = "#4c78a8"
GROUP_COLORS = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#ff9da6", "#9d755d", "#bab0ac")


def _preset(bed=BOTH, verfahren=RANDOM, liste=DEFAULT_LIST, n=DEFAULT_N):
    # Zufalls-Seed 1 und Listen-Seed 1 sind vor dem Rechnen festgelegt, nicht nach dem Ergebnis gewählt.
    return {"bed": bed, "verfahren": verfahren, "liste": liste, "listenseed": DEFAULT_LIST_SEED, "n": n, "seed": DEFAULT_SEED}


DEFAULT_PRESET = "Auch Einfahrt: schief"
PRESETS = {
    "Nur Ausfahrt: alles flach": _preset(bed=EXIT_ONLY),
    DEFAULT_PRESET: _preset(),
    "Liste Zeile für Zeile (nahe am schiefen Rand)": _preset(verfahren=FORWARD, liste="zeile"),
    "Von außen nach innen (ausgesuchte Liste)": _preset(verfahren=FORWARD, liste="aussen"),
    "Zu wenige Ziehungen": _preset(n=200),
    "Kontrolle: alles neu würfeln": _preset(verfahren=REJECTION),
}
PRESET_HELP = {
    "Nur Ausfahrt: alles flach": "Nur Kreuzungen ohne Ausfahrt sind verboten. Zwei benachbarte Kreuzungen können nicht beide ohne Ausfahrt sein.",
    DEFAULT_PRESET: "Auch Kreuzungen ohne Einfahrt sind verboten. Voreinstellung: zufällige Wahl.",
    "Liste Zeile für Zeile (nahe am schiefen Rand)": "Feste Liste, je Kreuzung erst „keine Ausfahrt“, dann „keine Einfahrt“, zeilenweise.",
    "Von außen nach innen (ausgesuchte Liste)": "Diese Liste wurde nach Ansicht der Werte ausgesucht. Sie ist nicht als beste Liste bewiesen.",
    "Zu wenige Ziehungen": "Dieselbe Regel wie in der Voreinstellung, aber nur 200 Ziehungen.",
    "Kontrolle: alles neu würfeln": "Alle zwölf Straßen neu würfeln, bis keine verbotene Kreuzung übrig ist.",
}
