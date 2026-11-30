"""Die vektorisierte Stichprobe gegen eine Schleifenfassung desselben Zufallsprotokolls, dazu Randfälle."""

import numpy as np
import pytest
from conftest import H1, Ev

import wlo_chain as CH
import wlo_instance as I
import wlo_sample as SA
from wlo_rng import SplitMix64


def _loop_resampling(n_vars, events, sol, n_draws, seed, order):
    """Referenz in reinem Python, Wort für Wort nach dem Protokoll im Docstring von wlo_sample."""
    rng = SplitMix64(seed)
    full = (1 << n_vars) - 1
    states = [rng.next_u64() & full for _ in range(n_draws)]
    bits, resamplings = n_draws * n_vars, 0

    def occurred(s):
        return [j for j, ev in enumerate(events) if s & ev.mask == ev.bad]

    active = [i for i in range(n_draws) if occurred(states[i])]
    while active:
        if order is None:
            words = [rng.next_u64() for _ in active]
            chosen = [occurred(states[i])[w % len(occurred(states[i]))] for i, w in zip(active, words)]
        else:
            chosen = [next(j for j in order if j in occurred(states[i])) for i in active]
        fresh = [rng.next_u64() & full for _ in active]
        for i, j, new in zip(active, chosen, fresh):
            states[i] = (states[i] & ~events[j].mask) | (new & events[j].mask)
            bits += bin(events[j].mask).count("1")
            resamplings += 1
        active = [i for i in active if occurred(states[i])]
    index = {int(s): k for k, s in enumerate(sol)}
    counts = [0] * len(sol)
    for s in states:
        counts[index[s]] += 1
    return counts, bits / n_draws, resamplings / n_draws


@pytest.mark.parametrize("order_name", ["zeile", "aussen", None])
@pytest.mark.parametrize("both", [True, False])
def test_vektorisiert_gleich_schleife(both, order_name):
    events = I.make_events(both)
    viol = CH.violation_table(12, events)
    sol = CH.solutions(viol)
    order = None if order_name is None else I.order_from_sequence(events, I.NAMED_LISTS[order_name])
    for seed in (1, 12345):
        got = SA.sample_resampling(12, events, viol, sol, 150, seed, order=order)
        counts, bits, resamplings = _loop_resampling(12, events, sol, 150, seed, order)
        assert list(got.counts) == counts
        assert (got.mean_bits, got.mean_resamplings) == (pytest.approx(bits), pytest.approx(resamplings))
        assert got.n == 150


def test_verwerfen_gleich_schleife():
    events = I.make_events(True)
    sol = CH.solutions(CH.violation_table(12, events))
    got = SA.sample_rejection(12, sol, 300, 5)
    rng = SplitMix64(5)
    index = {int(s): k for k, s in enumerate(sol)}
    counts = [0] * len(sol)
    found = tries = 0
    while found < 300:
        state = rng.next_u64() & 0xFFF
        tries += 1
        if state in index:
            counts[index[state]] += 1
            found += 1
    assert list(got.counts) == counts and got.mean_bits == pytest.approx(12 * tries / 300)


def test_verwerfen_ueber_die_blockgrenze(monkeypatch):
    sol = CH.solutions(CH.violation_table(3, H1))
    whole = SA.sample_rejection(3, sol, 500, 9)
    monkeypatch.setattr(SA, "REJECTION_BLOCK", 7)
    pieces = SA.sample_rejection(3, sol, 500, 9)
    assert list(whole.counts) == list(pieces.counts) and whole.mean_bits == pieces.mean_bits


def test_stichprobe_passt_zur_berechneten_verteilung():
    viol = CH.violation_table(3, H1)
    sol = CH.solutions(viol)
    for order in ((0, 1), (1, 0), None):
        weights = CH.random_weights(viol) if order is None else CH.list_weights(viol, order)
        p = CH.exact_distribution(3, H1, weights, viol).p
        sample = SA.sample_resampling(3, H1, viol, sol, 200_000, 3, order=order)
        z = (sample.counts - 200_000 * p) / np.sqrt(200_000 * p * (1 - p))
        assert np.abs(z).max() < 4.0, order


def test_gleicher_seed_gleiches_ergebnis_anderer_seed_anders():
    events = I.make_events(True)
    viol = CH.violation_table(12, events)
    sol = CH.solutions(viol)
    a, b, c = (SA.sample_resampling(12, events, viol, sol, 500, s) for s in (1, 1, 2))
    assert list(a.counts) == list(b.counts) != list(c.counts)


def test_wahltabellen():
    viol = CH.violation_table(3, H1)
    assert list(SA.list_choice_table(viol, (1, 0))[[0b000, 0b100, 0b010]]) == [1, 0, -1]
    counts, table = SA.violated_choice_table(viol)
    assert counts[0b000] == 2 and list(table[0b000]) == [0, 1]
    assert counts[0b001] == 1 and list(table[0b001]) == [1, -1]


def test_rundengrenze_meldet_sich_sichtbar():
    events = I.make_events(True)
    viol = CH.violation_table(12, events)
    sol = CH.solutions(viol)
    with pytest.raises(SA.RoundLimit, match="nicht fertig"):
        SA.sample_resampling(12, events, viol, sol, 200, 1, max_rounds=1)


def test_randfall_keine_loesung():
    events = (Ev(0b1, 0b0), Ev(0b1, 0b1))
    viol = CH.violation_table(1, events)
    sol = CH.solutions(viol)
    with pytest.raises(ValueError):
        SA.sample_resampling(1, events, viol, sol, 10, 1)
    with pytest.raises(ValueError):
        SA.sample_rejection(1, sol, 10, 1)


def test_randfall_eine_ziehung():
    sol = CH.solutions(CH.violation_table(3, H1))
    assert SA.sample_rejection(3, sol, 1, 1).n == 1
    assert SA.sample_resampling(3, H1, CH.violation_table(3, H1), sol, 1, 1).n == 1
