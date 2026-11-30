"""Gierige Zufallsregel als einfache Alternative, exakt über alle 3^n Teilbelegungen (nur für die eingefrorene Vergleichszeile).

Je Schritt eine noch freie Variable wählen („zufällig“: gleichverteilt; „fest“: im Schritt k die Variable `street_order[k]`), dann
gleichverteilt unter den Werten, die kein schlechtes Ereignis vollständig herstellen. Bleibt kein Wert: von vorn."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Greedy:
    p: np.ndarray       # Verteilung der Ergebnisse auf den Lösungen (bedingt auf Erfolg)
    success: float      # Erfolgswahrscheinlichkeit je Versuch


def greedy_distribution(n_vars: int, events, sol: np.ndarray, street_order=None) -> Greedy:
    """Exakte Ausgabeverteilung. `street_order` = None heißt: die nächste Variable wird gleichverteilt unter den freien gewählt."""
    size = 3 ** n_vars
    pow3 = 3 ** np.arange(n_vars, dtype=np.int64)
    codes = np.arange(size, dtype=np.int64)
    digits = np.stack([(codes // p) % 3 for p in pow3], axis=1).astype(np.int8)     # 0 = frei, 1 = Wert 0, 2 = Wert 1
    level = (digits > 0).sum(axis=1)
    broken = np.zeros(size, dtype=bool)
    for ev in events:
        hit = np.ones(size, dtype=bool)
        for i in range(n_vars):
            if ev.mask >> i & 1:
                hit &= digits[:, i] == 1 + (ev.bad >> i & 1)
        broken |= hit
    prob = np.zeros(size)
    prob[0] = 1.0
    for k in range(n_vars):
        idx = np.flatnonzero((level == k) & (prob > 0))
        variables = range(n_vars) if street_order is None else (street_order[k],)
        for i in variables:
            src = idx[digits[idx, i] == 0]
            low, high = src + pow3[i], src + 2 * pow3[i]
            ok_low, ok_high = ~broken[low], ~broken[high]
            options = ok_low.astype(int) + ok_high
            share = prob[src] / (n_vars - k) if street_order is None else prob[src]
            weight = np.where(options > 0, share / np.maximum(options, 1), 0.0)
            np.add.at(prob, low[ok_low], weight[ok_low])
            np.add.at(prob, high[ok_high], weight[ok_high])
    states = np.arange(1 << n_vars, dtype=np.int64)
    full_code = sum((1 + ((states >> i) & 1)) * pow3[i] for i in range(n_vars))
    out = prob[full_code][sol]
    success = float(out.sum())
    return Greedy(out / success, success)
