"""Die exakte Ausgabeverteilung des Neuziehens über alle Zustände.

Gilt für beliebige schlechte Ereignisse über n binären Variablen mit gleichen Münzchancen (hier: Straßen; in der Kontrolle: Variablen
einer 3-SAT-Formel). Jedes Ereignis hat `mask` und `bad`. Der Zustand ist eine Zahl mit n Bit.

Einheiten: eingetretene Ereignisse je Zustand, Auswahlregel als Gewichte, Übergang, Massen-Iteration. „Exakt“ heißt hier: alle Zustände,
Gleitkommazahlen, Abbruch, sobald die noch unterwegs befindliche Wahrscheinlichkeit unter `tol` liegt."""

from dataclasses import dataclass

import numpy as np

MAX_ITERATIONS = 200_000


def violation_table(n_vars: int, events) -> np.ndarray:
    """bool-Feld (2^n, Zahl der Ereignisse): ist Ereignis j im Zustand s eingetreten?"""
    states = np.arange(1 << n_vars, dtype=np.int64)
    if not events:
        return np.zeros((len(states), 0), dtype=bool)
    return np.stack([(states & ev.mask) == ev.bad for ev in events], axis=1)


def solutions(viol: np.ndarray) -> np.ndarray:
    """Zustände ohne eingetretenes Ereignis, aufsteigend."""
    return np.flatnonzero(~viol.any(axis=1))


def is_extremal(events, viol: np.ndarray) -> bool:
    """Je zwei Ereignisse mit gemeinsamer Variable können nicht zugleich eintreten (Guo/Jerrum/Liu, Bedingung 5)."""
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            if events[i].mask & events[j].mask and bool(np.any(viol[:, i] & viol[:, j])):
                return False
    return True


def list_weights(viol: np.ndarray, order) -> np.ndarray:
    """Auswahlregel „Liste“: in jedem Zustand das erste eingetretene Ereignis in der Reihenfolge `order` mit Gewicht 1."""
    weights = np.zeros(viol.shape)
    if viol.shape[1] == 0:
        return weights
    order = np.asarray(order)
    first = order[np.argmax(viol[:, order], axis=1)]
    bad = np.flatnonzero(viol.any(axis=1))
    weights[bad, first[bad]] = 1.0
    return weights


def random_weights(viol: np.ndarray) -> np.ndarray:
    """Auswahlregel „zufällige Wahl“: gleichverteilt unter den eingetretenen Ereignissen."""
    counts = viol.sum(axis=1)
    return viol / np.maximum(counts, 1)[:, None]


def submasks(mask: int) -> np.ndarray:
    """Alle Belegungen der Bits in `mask` (2^k Zahlen)."""
    out = np.array([0], dtype=np.int64)
    bit = 1
    while bit <= mask:
        if mask & bit:
            out = np.concatenate([out, out | bit])
        bit <<= 1
    return out


def transitions(events, weights: np.ndarray):
    """Übergänge als (Ausgangszustände, Folgezustände, Wahrscheinlichkeiten): Ereignis j mit Gewicht w wählen, dann seine
    Variablen gleichverteilt neu würfeln."""
    rows, cols, vals = [], [], []
    for j, ev in enumerate(events):
        src = np.flatnonzero(weights[:, j] > 0)
        if not len(src):
            continue
        sub = submasks(ev.mask)
        rows.append(np.repeat(src, len(sub)))
        cols.append(((src[:, None] & ~ev.mask) | sub[None, :]).ravel())
        vals.append(np.repeat(weights[src, j] / len(sub), len(sub)))
    if not rows:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


@dataclass(frozen=True)
class Distribution:
    p: np.ndarray               # Wahrscheinlichkeit je Lösung, in der Folge von `solutions`
    resamplings: float          # erwartete Zahl neu gewürfelter Ereignisse je Ergebnis
    bits: float                 # erwartete Zahl gezogener Werte je Ergebnis, einschließlich der n des Startwurfs


class NoSolution(ValueError):
    """Es gibt keine Belegung ohne eingetretenes Ereignis: Neuziehen und Verwerfen liefen endlos."""


def exact_distribution(n_vars: int, events, weights: np.ndarray, viol: np.ndarray, tol: float = 1e-14) -> Distribution:
    """Massen-Iteration: gleichverteilter Startwurf, dann Schritt für Schritt die Masse der noch verletzten Zustände weiterschieben."""
    n_states = 1 << n_vars
    sol = solutions(viol)
    if not len(sol):
        raise NoSolution("keine Lösung")
    bad = viol.any(axis=1)
    rows, cols, vals = transitions(events, weights)
    degree = np.array([bin(ev.mask).count("1") for ev in events], dtype=float)
    per_state_bits = weights @ degree if len(events) else np.zeros(n_states)
    start = np.full(n_states, 1.0 / n_states)
    total = np.where(bad, 0.0, start)
    mass = np.where(bad, start, 0.0)
    resamplings = bits = 0.0
    for _ in range(MAX_ITERATIONS):
        moving = mass.sum()
        if moving <= tol:
            break
        resamplings += moving
        bits += float(mass @ per_state_bits)
        step = np.bincount(cols, weights=mass[rows] * vals, minlength=n_states)
        total += np.where(bad, 0.0, step)
        mass = np.where(bad, step, 0.0)
    else:
        raise RuntimeError("Massen-Iteration nicht beendet: von einem verletzten Zustand ist keine Lösung erreichbar")
    p = total[sol]
    return Distribution(p / p.sum(), float(resamplings), float(n_vars + bits))


def rejection_distribution(n_vars: int, viol: np.ndarray) -> Distribution:
    """Alles neu würfeln (Verwerfen): gleichverteilt nach Konstruktion; je Ergebnis im Mittel 2^n / Z Würfe von n Werten."""
    sol = solutions(viol)
    if not len(sol):
        raise NoSolution("keine Lösung")
    z = len(sol)
    tries = (1 << n_vars) / z
    return Distribution(np.full(z, 1.0 / z), 0.0, n_vars * tries)
