"""Kontrolle jenseits des Netzes: zufällige 3-SAT-Formeln mit 12 Variablen (nur für die eingefrorene Tabelle).

Eine Klausel ist ein schlechtes Ereignis: drei verschiedene Variablen und das eine Wertemuster, das sie verletzt. Klauseln sind
verschieden; behalten werden Formeln mit mindestens zwei Lösungen."""

from dataclasses import dataclass

import wlo_chain as CH
from wlo_rng import SplitMix64

N_VARS = 12
MIN_SOLUTIONS = 2


@dataclass(frozen=True)
class Clause:
    mask: int
    bad: int


def random_formula(n_clauses: int, rng: SplitMix64, n_vars: int = N_VARS, k: int = 3) -> tuple[Clause, ...]:
    """m verschiedene Klauseln: Variablen ohne Zurücklegen, das verletzende Muster je Variable mit gleicher Chance."""
    clauses: list[Clause] = []
    seen: set[tuple[int, int]] = set()
    while len(clauses) < n_clauses:
        pool = list(range(n_vars))
        rng.shuffle(pool)
        mask = sum(1 << v for v in pool[:k])
        bad = sum(1 << v for v in sorted(pool[:k]) if rng.random() < 0.5)
        if (mask, bad) not in seen:
            seen.add((mask, bad))
            clauses.append(Clause(mask, bad))
    return tuple(clauses)


def family(n_clauses: int, count: int, base_seed: int) -> list[tuple[int, tuple[Clause, ...]]]:
    """Die ersten `count` Formeln mit mindestens zwei Lösungen; Zufalls-Seeds base_seed, base_seed + 1, ..."""
    out = []
    seed = base_seed
    while len(out) < count:
        formula = random_formula(n_clauses, SplitMix64(seed))
        if len(CH.solutions(CH.violation_table(N_VARS, formula))) >= MIN_SOLUTIONS:
            out.append((seed, formula))
        seed += 1
    return out
