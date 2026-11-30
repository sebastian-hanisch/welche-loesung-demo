"""Symmetrien des Netzes und die Eigenschaften der Verteilung unter Umbenennen und Spiegeln."""

import numpy as np
import pytest

import wlo_chain as CH
import wlo_constants as C
import wlo_evaluation as ev
import wlo_instance as I
import wlo_symmetry as SY
from wlo_rng import SplitMix64


def test_abbildungen_sind_bijektionen_und_pfeilgetreu():
    for transform in SY.DIHEDRAL:
        nodes = SY.node_map(transform)
        assert sorted(nodes) == list(range(9))
        for reverse in (False, True):
            image = SY.state_map(transform, reverse)
            assert len(set(image.tolist())) == 4096
            for state in (0, 5, 1234, 4095):
                expected = {(nodes[b], nodes[a]) if reverse else (nodes[a], nodes[b]) for a, b in I.arrows(state)}
                assert set(I.arrows(int(image[state]))) == expected


def test_neun_gruppen_mit_beiden_verboten_und_50_mit_einem():
    assert sorted(np.bincount(ev.net(C.BOTH).groups).tolist()) == [2, 4, 8, 8, 8, 8, 8, 16, 16]
    assert int(ev.net(C.EXIT_ONLY).groups.max()) + 1 == 50
    # mit nur der Ausfahrt-Bedingung führt „Pfeile umdrehen“ aus der Lösungsmenge hinaus
    with pytest.raises(ValueError, match="hinaus"):
        SY.solution_permutations(ev.net(C.EXIT_ONLY).sol, with_reverse=True)


def _p(method, name="zeile", bed=C.BOTH, seed=1):
    return ev.distribution(bed, ev.RuleSpec(method, name, seed)).p


def test_zufaellige_wahl_ist_in_jeder_gruppe_flach_listen_nicht():
    groups = ev.net(C.BOTH).groups
    assert (SY.group_spreads(_p(C.RANDOM) * 78, groups) < 1e-10).all()
    for name in ("zeile", "spalte", "senken", "senken_spalte", "aussen"):
        assert SY.group_spreads(_p(C.FORWARD, name) * 78, groups).max() > 0.1, name
    assert SY.group_spreads(_p(C.FORWARD, "zeile") * 78, groups).max() == pytest.approx(1.36, abs=0.005)


def test_blockliste_gleich_unter_drehen_und_spiegeln_nicht_beim_umdrehen():
    dihedral, reverse = ev.symmetry_perms(C.BOTH)
    exits_first = _p(C.FORWARD, "senken") * 78
    assert SY.invariant(exits_first, dihedral, 1e-9) and not SY.invariant(exits_first, reverse, 1e-9)
    # „Quellen zuerst“ (= dieselbe Liste rückwärts) ist das Spiegelbild mit umgedrehten Pfeilen
    turned = SY.solution_permutations(ev.net(C.BOTH).sol, with_reverse=True, only_reverse=True)[0]    # Identität, umgedreht
    assert np.abs(_p(C.BACKWARD, "senken")[turned] * 78 - exits_first).max() < 1e-9


def _permutations(index, reverse):
    """Abbildung Nummer `index` aus SY.DIHEDRAL, mit oder ohne umgedrehte Pfeile."""
    if reverse:
        return SY.solution_permutations(ev.net(C.BOTH).sol, with_reverse=True, only_reverse=True)[index]
    return SY.solution_permutations(ev.net(C.BOTH).sol, with_reverse=False)[index]


def test_spaltenliste_ist_die_an_der_diagonale_gespiegelte_zeilenliste():
    row, column = _p(C.FORWARD, "zeile"), _p(C.FORWARD, "spalte")
    assert SY.node_map(SY.DIHEDRAL[6]) == (0, 3, 6, 1, 4, 7, 2, 5, 8)        # Spiegeln an der Diagonale
    assert np.abs(column[_permutations(6, False)] - row).max() < 1e-12
    assert np.abs(column - row).max() * 78 > 0.1


def test_zeilenliste_rueckwaerts_ist_drehung_um_180_grad_plus_pfeile_umdrehen():
    row, backward = _p(C.FORWARD, "zeile"), _p(C.BACKWARD, "zeile")
    assert np.abs(backward[_permutations(2, True)] - row).max() < 1e-12


@pytest.mark.parametrize("seed", range(6))
def test_liste_mitgefuehrt_dann_folgt_die_verteilung_jeder_symmetrie(seed):
    """P_{gL}(g s) = P_L(s) für alle 16 Abbildungen g und gemischte Listen L."""
    sequence = I.mixed_list(5000 + seed)
    events = I.make_events(True)
    viol = ev.net(C.BOTH).viol
    sol = ev.net(C.BOTH).sol

    def solve(seq):
        return CH.exact_distribution(12, events, CH.list_weights(viol, I.order_from_sequence(events, seq)), viol).p

    base = solve(sequence)
    transform = SY.DIHEDRAL[seed % 8]
    reverse = seed % 2 == 1
    nodes = SY.node_map(transform)
    swap = {"aus": "ein", "ein": "aus"}
    moved = [(nodes[v], swap[k] if reverse else k) for v, k in sequence]
    image = np.searchsorted(sol, SY.state_map(transform, reverse)[sol])
    assert np.abs(solve(moved)[image] - base).max() < 1e-12


class _E:
    def __init__(self, mask, bad):
        self.mask, self.bad = mask, bad


def _random_instance(rng, n=6):
    events = []
    for _ in range(3 + rng.below(4)):
        variables = list(range(n))
        rng.shuffle(variables)
        picked = variables[: 2 + rng.below(2)]
        events.append(_E(sum(1 << v for v in picked), sum(1 << v for v in picked if rng.below(2))))
    return events


def test_eigenschaften_auf_zufaelligen_instanzen():
    """Umnummerieren der Variablen und Vertauschen der Werte 0/1 (Ereignisse mit) tauschen die Lösungen mit; die Verteilung summiert
    zu 1, trifft jede Lösung mindestens mit dem Startanteil 2^-n."""
    rng = SplitMix64(2718)
    checked = 0
    while checked < 40:
        events = _random_instance(rng)
        viol = CH.violation_table(6, events)
        sol = CH.solutions(viol)
        if len(sol) < 2:
            continue
        checked += 1
        order = list(range(len(events)))
        rng.shuffle(order)
        permutation = list(range(6))
        rng.shuffle(permutation)
        flip = rng.below(64)

        def move(bits, permutation=permutation):
            return sum(((bits >> v) & 1) << permutation[v] for v in range(6))

        moved = [_E(move(e.mask), move(e.bad) ^ (move(e.mask) & flip)) for e in events]
        moved_viol = CH.violation_table(6, moved)
        for weights_of in (lambda v: CH.list_weights(v, order), CH.random_weights):
            d = CH.exact_distribution(6, events, weights_of(viol), viol)
            e = CH.exact_distribution(6, moved, weights_of(moved_viol), moved_viol)
            assert d.p.sum() == pytest.approx(1.0) and d.p.min() >= 2.0**-6 - 1e-12
            image = np.searchsorted(CH.solutions(moved_viol), [move(int(s)) ^ flip for s in sol])
            assert np.abs(e.p[image] - d.p).max() < 1e-10
