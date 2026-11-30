"""Symmetrien des 3 x 3-Netzes: Drehen und Spiegeln (8 Abbildungen) und „alle Pfeile umdrehen“.

„Pfeile umdrehen“ tauscht „keine Ausfahrt“ und „keine Einfahrt“ und ist deshalb nur dann eine Symmetrie, wenn beides verboten ist. Die
Lösungen zerfallen unter diesen Abbildungen in Gruppen (Bahnen)."""

import numpy as np

import wlo_instance as I

# (Zeile, Spalte) -> (Zeile, Spalte): Identität, drei Drehungen, vier Spiegelungen
DIHEDRAL = (
    lambda r, c: (r, c), lambda r, c: (c, 2 - r), lambda r, c: (2 - r, 2 - c), lambda r, c: (2 - c, r),
    lambda r, c: (r, 2 - c), lambda r, c: (2 - r, c), lambda r, c: (c, r), lambda r, c: (2 - c, 2 - r),
)


def node_map(transform) -> tuple[int, ...]:
    return tuple(transform(v // 3, v % 3)[0] * 3 + transform(v // 3, v % 3)[1] for v in range(I.NODES))


def street_image(nodes) -> list[tuple[int, bool]]:
    """Je Straße: auf welche Straße sie abgebildet wird und ob sich dabei die Richtung des Bits dreht."""
    index = {edge: e for e, edge in enumerate(I.EDGES)}
    out = []
    for a, b in I.EDGES:
        x, y = nodes[a], nodes[b]
        out.append((index[(min(x, y), max(x, y))], x > y))
    return out


def state_map(transform, reverse: bool = False) -> np.ndarray:
    """Bild jedes der 4096 Zustände unter der Abbildung; bei `reverse` werden danach alle Pfeile umgedreht."""
    states = np.arange(I.N_STATES, dtype=np.int64)
    image = np.zeros(I.N_STATES, dtype=np.int64)
    for e, (target, flipped) in enumerate(street_image(node_map(transform))):
        bit = (states >> e) & 1
        if flipped:
            bit = 1 - bit
        image |= bit << target
    return image ^ (I.N_STATES - 1) if reverse else image


def solution_permutations(sol: np.ndarray, with_reverse: bool, only_reverse: bool = False) -> list[np.ndarray]:
    """Abbildungen als Permutationen der Lösungsnummern. `with_reverse`: auch die acht mit umgedrehten Pfeilen."""
    reverses = (True,) if only_reverse else ((False, True) if with_reverse else (False,))
    out = []
    for transform in DIHEDRAL:
        for rev in reverses:
            image = state_map(transform, rev)[sol]
            index = np.searchsorted(sol, image)
            if np.any(index >= len(sol)) or np.any(sol[np.minimum(index, len(sol) - 1)] != image):
                raise ValueError("die Abbildung führt aus der Lösungsmenge hinaus")
            out.append(index)
    return out


def orbits(sol: np.ndarray, with_reverse: bool) -> np.ndarray:
    """Gruppennummer je Lösung; nummeriert in der Folge des ersten Auftretens."""
    perms = solution_permutations(sol, with_reverse)
    label = np.full(len(sol), -1, dtype=np.int64)
    n_groups = 0
    for k in range(len(sol)):
        if label[k] >= 0:
            continue
        stack = [k]
        label[k] = n_groups
        while stack:
            x = stack.pop()
            for perm in perms:
                y = int(perm[x])
                if label[y] < 0:
                    label[y] = n_groups
                    stack.append(y)
        n_groups += 1
    return label


def invariant(values: np.ndarray, perms, tol: float) -> bool:
    """Bleibt die Verteilung unter jeder dieser Abbildungen gleich (höchstens `tol` auseinander)?"""
    return all(float(np.max(np.abs(values[perm] - values))) <= tol for perm in perms)


def group_spreads(values: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Je Gruppe der Abstand zwischen größtem und kleinstem Wert."""
    return np.array([np.ptp(values[label == g]) for g in range(int(label.max()) + 1)])
