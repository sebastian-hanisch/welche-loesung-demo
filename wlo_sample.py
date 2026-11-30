"""Stichproben aus echten Läufen (nicht aus der berechneten Verteilung gezogen, sonst prüfte das Bild nur sich selbst).

Viele Läufe nebeneinander, vektorisiert. Protokoll des Zufalls (SplitMix64, `seed`), damit eine Schleifenfassung dasselbe nachrechnen kann
(tests/test_sample.py):

1. Neuziehen: ein Block von N Werten für die Startwürfe (untere n Bit je Wert). Danach je Runde, für die noch laufenden Ziehungen in
   aufsteigender Nummer: nur bei „zufällige Wahl“ ein Block für die Wahl (Wert mod Zahl der eingetretenen Ereignisse, in aufsteigender
   Ereignisnummer), dann ein Block für die neuen Würfe (die Bits der Maske des gewählten Ereignisses werden übernommen).
2. Alles neu würfeln: Werte in Blöcken; die unteren n Bit sind ein vollständiger Wurf; die ersten N Würfe ohne eingetretenes Ereignis
   zählen, in der Reihenfolge der Folge."""

from dataclasses import dataclass

import numpy as np

from wlo_vecrng import VecSplitMix64

MAX_ROUNDS = 100_000
REJECTION_BLOCK = 1 << 16


@dataclass(frozen=True)
class Sample:
    counts: np.ndarray       # Häufigkeit je Lösung, in der Folge von `solutions`
    mean_bits: float         # gezogene Werte je Ergebnis, einschließlich Startwurf
    mean_resamplings: float  # neu gewürfelte Ereignisse je Ergebnis

    @property
    def n(self) -> int:
        return int(self.counts.sum())


class RoundLimit(RuntimeError):
    """Mindestens eine Ziehung war nach MAX_ROUNDS Neuziehungen nicht fertig."""


def list_choice_table(viol: np.ndarray, order) -> np.ndarray:
    """Je Zustand das nach der Liste gewählte Ereignis, -1 für Lösungen."""
    order = np.asarray(order, dtype=np.int64)
    chosen = np.full(len(viol), -1, dtype=np.int64)
    bad = viol.any(axis=1)
    chosen[bad] = order[np.argmax(viol[bad][:, order], axis=1)]
    return chosen


def violated_choice_table(viol: np.ndarray):
    """Für die zufällige Wahl: Zahl der eingetretenen Ereignisse je Zustand und ihre Nummern, aufsteigend (Rest mit -1 gefüllt)."""
    counts = viol.sum(axis=1).astype(np.int64)
    order = np.argsort(~viol, axis=1, kind="stable")      # eingetretene zuerst, in aufsteigender Nummer
    width = max(int(counts.max()), 1)
    table = np.where(np.arange(width)[None, :] < counts[:, None], order[:, :width], -1)
    return counts, table


def sample_resampling(n_vars: int, events, viol: np.ndarray, sol: np.ndarray, n_draws: int, seed: int, order=None,
                      max_rounds: int = MAX_ROUNDS) -> Sample:
    """N Läufe des Neuziehens. `order` ist die Liste (Ereignisnummern); ohne `order` gilt die zufällige Wahl."""
    if not len(sol):
        raise ValueError("keine Lösung: das Neuziehen liefe endlos")
    rng = VecSplitMix64(seed)
    full = np.uint64((1 << n_vars) - 1)
    state = (rng.block(n_draws) & full).astype(np.int64)
    masks = np.array([ev.mask for ev in events], dtype=np.int64)
    sizes = np.array([bin(ev.mask).count("1") for ev in events], dtype=np.int64)
    bad = viol.any(axis=1)
    if order is not None:
        chosen_of = list_choice_table(viol, order)
    else:
        counts_of, options = violated_choice_table(viol)
    active = np.flatnonzero(bad[state])
    bits = n_draws * n_vars
    resamplings = 0
    rounds = 0
    while len(active):
        if rounds >= max_rounds:
            raise RoundLimit(f"{len(active)} Ziehungen nach {max_rounds} Neuziehungen nicht fertig")
        rounds += 1
        current = state[active]
        if order is not None:
            chosen = chosen_of[current]
        else:
            words = rng.block(len(active))
            pick = (words % counts_of[current].astype(np.uint64)).astype(np.int64)
            chosen = options[current, pick]
        mask = masks[chosen]
        new = (rng.block(len(active)) & full).astype(np.int64)
        current = (current & ~mask) | (new & mask)
        state[active] = current
        bits += int(sizes[chosen].sum())
        resamplings += len(active)
        active = active[bad[current]]
    index = np.searchsorted(sol, state)
    return Sample(np.bincount(index, minlength=len(sol)), bits / n_draws, resamplings / n_draws)


def sample_rejection(n_vars: int, sol: np.ndarray, n_draws: int, seed: int) -> Sample:
    """N Ergebnisse durch „alles neu würfeln“, bis kein Ereignis eingetreten ist."""
    if not len(sol):
        raise ValueError("keine Lösung: alles neu würfeln liefe endlos")
    rng = VecSplitMix64(seed)
    n_states = 1 << n_vars
    full = np.uint64(n_states - 1)
    index_of = np.full(n_states, -1, dtype=np.int64)
    index_of[sol] = np.arange(len(sol))
    found: list[np.ndarray] = []
    have = tries = 0
    while have < n_draws:
        draws = index_of[(rng.block(REJECTION_BLOCK) & full).astype(np.int64)]
        hits = np.flatnonzero(draws >= 0)
        need = n_draws - have
        if len(hits) >= need:
            tries += int(hits[need - 1]) + 1
            found.append(draws[hits[:need]])
            have = n_draws
        else:
            tries += REJECTION_BLOCK
            found.append(draws[hits])
            have += len(hits)
    values = np.concatenate(found)
    return Sample(np.bincount(values, minlength=len(sol)), n_vars * tries / n_draws, 0.0)
