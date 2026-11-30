"""Liest die eingefrorenen Messreihen (wlo_frozen.json, erzeugt von tools/wlo_make_frozen.py) und fasst sie zusammen."""

import functools
import json
import math
import statistics
from pathlib import Path

PATH = Path(__file__).resolve().parent / "wlo_frozen.json"


@functools.lru_cache(maxsize=1)
def data() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def noise(z: int, n: int) -> dict:
    """Faire Stichprobe mit Z Lösungen und N Ziehungen: Grenzen des Abstands und Fehlalarmrate (gemessen)."""
    return data()["rauschen"][f"{z}_{n}"]


def list_samples() -> list[dict]:
    return data()["listen"]["stichproben"]


def list_tv_values() -> list[float]:
    """Abstand je Liste der ersten Stichprobe (Histogramm)."""
    return list_samples()[0]["tv_je_liste"]


def standard_error(values) -> float:
    return statistics.stdev(values) / math.sqrt(len(values))


def sat_summary(n_clauses: int) -> dict:
    """Eine Zeile der 3-SAT-Tabelle aus den Werten je Formel."""
    cell = data()["sat"][str(n_clauses)]
    rows = cell["formeln"]
    diff = [r["listen_median"] - r["zufaellige_wahl"] for r in rows]
    mixed = [r["neu_gemischt"] - r["zufaellige_wahl"] for r in rows]
    greedy = [r["gierig"] - r["zufaellige_wahl"] for r in rows]
    return {
        "klauseln": n_clauses,
        "formeln": len(rows),
        "extremal": sum(r["extremal"] for r in rows),
        "loesungen_median": statistics.median(r["loesungen"] for r in rows),
        "zufaellige_wahl": statistics.mean(r["zufaellige_wahl"] for r in rows),
        "listen_min": statistics.mean(r["listen_min"] for r in rows),
        "listen_median": statistics.mean(r["listen_median"] for r in rows),
        "listen_max": statistics.mean(r["listen_max"] for r in rows),
        "liste_wie_erzeugt": statistics.mean(r["liste_wie_erzeugt"] for r in rows),
        "median_minus_zufall": statistics.mean(diff),
        "median_minus_zufall_se": standard_error(diff),
        "median_liste_schiefer": sum(d > 1e-9 for d in diff),
        "paare_fairer": sum(r["fairer"] for r in rows),
        "paare": len(rows) * cell["listen_je_formel"],
        "formeln_mit_fairerer_liste": sum(r["fairer"] > 0 for r in rows),
        "neu_gemischt_minus_zufall": statistics.mean(mixed),
        "neu_gemischt_minus_zufall_se": standard_error(mixed),
        "max_durch_min_median": statistics.median(r["max_durch_min"] for r in rows),
        "gierig": statistics.mean(r["gierig"] for r in rows),
        "gierig_minus_zufall": statistics.mean(greedy),
        "gierig_minus_zufall_se": standard_error(greedy),
        "gierig_fairer": sum(d < -1e-9 for d in greedy),
    }
