"""Läufe auf einer Neuziehtabelle: Handbeispiel, Vertauschbarkeit im extremalen Fall, Blocklisten."""

import itertools

import pytest
from conftest import H1, H2

import wlo_instance as I
import wlo_table as TB
from wlo_rng import SplitMix64


def _abc(state):
    return I.bit_string(state, 3)


def test_gleiche_wuerfel_andere_regel_von_hand():
    # Start 000, der nächste Wurf jeder Variable ist 1.
    table = TB.FixedTable([[0, 1], [0, 1], [0, 1]])
    first = TB.run_on_table(H1, table, order=(0, 1))
    second = TB.run_on_table(H1, table, order=(1, 0))
    assert _abc(first.result) == "110" and _abc(second.result) == "011"
    assert first.resampled == (0,) and second.resampled == (1,)
    assert first.steps[0].violated == (0, 1) and first.steps[0].chosen == 0 and first.steps[-1].chosen is None
    assert first.steps[-1].pointers == (1, 1, 0)


def _try(events, table, order):
    try:
        run = TB.run_on_table(events, table, order=order, max_steps=10)
    except TB.TableExhausted:
        return None
    return run.result, run.resampled


def test_extremal_dieselbe_ausgabe_auf_allen_4096_tabellen_der_tiefe_vier():
    different_extremal = different_other = finished = 0
    for bits in itertools.product((0, 1), repeat=12):
        table = TB.FixedTable([bits[0:4], bits[4:8], bits[8:12]])
        a, b = _try(H2, table, (0, 1)), _try(H2, table, (1, 0))
        finished += a is not None
        different_extremal += a != b
        x, y = _try(H1, table, (0, 1)), _try(H1, table, (1, 0))
        different_other += x is not None and y is not None and x[0] != y[0]
    assert finished > 3000 and different_extremal == 0 and different_other > 0


def test_tabelle_ist_deterministisch_und_beliebig_tief():
    a, b = TB.Table(5), TB.Table(5)
    assert [a.word(k) for k in (7, 0, 300)] == [b.word(k) for k in (7, 0, 300)]
    reference = SplitMix64(TB.TABLE_SEED_BASE + 5)
    assert [a.word(k) for k in range(20)] == [reference.next_u64() & 0xFFF for _ in range(20)]
    assert a.value(3, 4) == (a.word(4) >> 3) & 1
    assert [TB.Table(1).word(k) for k in range(5)] != [TB.Table(2).word(k) for k in range(5)]


def test_zeiger_ruecken_nur_fuer_die_strassen_des_ereignisses():
    events = I.make_events(True)
    run = TB.run_on_table(events, TB.Table(3), order=tuple(range(18)))
    for before, after in zip(run.steps, run.steps[1:]):
        mask = events[before.chosen].mask
        assert all(after.pointers[v] == before.pointers[v] + (mask >> v & 1) for v in range(12))
        assert (before.state ^ after.state) & ~mask == 0
    assert run.n_resamplings == len(run.steps) - 1 and not TB.violated_events(events, run.result)


def test_zufaellige_wahl_hat_einen_eigenen_strom_und_ist_reproduzierbar():
    events = I.make_events(True)
    runs = [TB.run_on_table(events, TB.Table(11), chooser=TB.choice_stream(seed, 11)).result for seed in (1, 1)]
    assert runs[0] == runs[1]
    results = {TB.run_on_table(events, TB.Table(11), chooser=TB.choice_stream(seed, 11)).steps for seed in range(40)}
    assert len(results) > 1


@pytest.mark.parametrize("seeds", [(1, 2), (3, 4)])
def test_blocklisten_gleiche_ausgabe_und_gleiche_neuziehungen_je_lauf(seeds):
    events = I.make_events(True)

    def block(seed):
        rng = SplitMix64(seed)
        a, b = list(range(9)), list(range(9))
        rng.shuffle(a)
        rng.shuffle(b)
        return I.order_from_sequence(events, [(v, "aus") for v in a] + [(v, "ein") for v in b])

    first, second = block(seeds[0]), block(seeds[1])
    assert first != second
    for number in range(300):
        table = TB.Table(number)
        x, y = TB.run_on_table(events, table, first), TB.run_on_table(events, table, second)
        assert (x.result, x.resampled) == (y.result, y.resampled), number


def test_zu_kurze_tabelle_meldet_sich():
    with pytest.raises(TB.TableExhausted):
        TB.run_on_table(H1, TB.FixedTable([[0], [0], [0]]), order=(0, 1))


def test_start_ist_schon_loesung():
    run = TB.run_on_table(H1, TB.FixedTable([[1], [1], [1]]), order=(0, 1))
    assert run.n_resamplings == 0 and run.resampled == () and _abc(run.result) == "111"
