"""Die Einheiten der exakten Kette an den Handbeispielen mit drei Schaltern."""

from fractions import Fraction

import numpy as np
import pytest
from conftest import H1, H2, Ev

import wlo_chain as CH
import wlo_instance as I


def _dist(events, order, n=3):
    viol = CH.violation_table(n, events)
    weights = CH.random_weights(viol) if order is None else CH.list_weights(viol, order)
    d = CH.exact_distribution(n, events, weights, viol, tol=1e-16)
    return {I.bit_string(int(s), n): float(p) for s, p in zip(CH.solutions(viol), d.p)}, d


def test_eingetretene_ereignisse_und_loesungen():
    viol = CH.violation_table(3, H1)
    assert [list(map(bool, viol[s])) for s in (0b000, 0b100, 0b001, 0b010)] == [[True, True], [True, False], [False, True], [False, False]]
    # Zustand als Zahl: 0b100 ist c = 1, a = b = 0
    assert sorted(I.bit_string(int(s), 3) for s in CH.solutions(viol)) == ["010", "011", "101", "110", "111"]


def test_auswahlregeln_von_hand():
    viol = CH.violation_table(3, H1)
    assert list(CH.list_weights(viol, (0, 1))[0]) == [1.0, 0.0]
    assert list(CH.list_weights(viol, (1, 0))[0]) == [0.0, 1.0]
    assert list(CH.random_weights(viol)[0]) == [0.5, 0.5]
    assert list(CH.list_weights(viol, (1, 0))[0b100]) == [1.0, 0.0]         # nur Ereignis 0 eingetreten
    assert CH.list_weights(viol, (0, 1))[0b010].sum() == 0                  # Lösung: keine Wahl


def test_teilbelegungen_und_uebergaenge():
    assert sorted(CH.submasks(0b101)) == [0, 1, 4, 5]
    viol = CH.violation_table(3, H1)
    rows, cols, vals = CH.transitions(H1, CH.random_weights(viol))
    for state in np.flatnonzero(viol.any(axis=1)):
        assert vals[rows == state].sum() == pytest.approx(1.0)
        for target in cols[rows == state]:
            changed = int(state) ^ int(target)
            assert any(changed & ~H1[j].mask == 0 for j in np.flatnonzero(viol[state]))


# Von Hand: erwartete Besuche u der verletzten Zustände bei „(a, b) zuerst“: u(000) = 1/8 + u(000)/4, u(001) ebenso,
# u(100) = 1/8 + u(000)/4 + u(100)/4. Eine Lösung bekommt 1/8 plus den Zufluss.
U000 = Fraction(1, 8) / Fraction(3, 4)
U100 = (Fraction(1, 8) + U000 / 4) / Fraction(3, 4)
HAND = {"010": Fraction(1, 8) + U000 / 4, "011": Fraction(1, 8) + U000 / 4, "110": Fraction(1, 8) + U000 / 4 + U100 / 4,
        "101": Fraction(1, 8) + U000 / 4 + U100 / 4, "111": Fraction(1, 8) + U000 / 4 + U100 / 4}


def test_handwerte_h1_alle_drei_regeln():
    assert (U000, U100) == (Fraction(1, 6), Fraction(2, 9))
    assert [HAND[s] for s in ("010", "011", "110", "101", "111")] == [Fraction(1, 6)] * 2 + [Fraction(2, 9)] * 3
    expected = {
        (0, 1): HAND,
        (1, 0): {"010": Fraction(1, 6), "110": Fraction(1, 6), "011": Fraction(2, 9), "101": Fraction(2, 9), "111": Fraction(2, 9)},
        None: {"010": Fraction(1, 6), "011": Fraction(7, 36), "110": Fraction(7, 36), "101": Fraction(2, 9), "111": Fraction(2, 9)},
    }
    for order, values in expected.items():
        got, _ = _dist(H1, order)
        assert got == pytest.approx({k: float(v) for k, v in values.items()}, abs=1e-13), order
    # Abstände 1/15, 1/15 und 2/45
    for order, distance in (((0, 1), 1 / 15), ((1, 0), 1 / 15), (None, 2 / 45)):
        got, _ = _dist(H1, order)
        assert 0.5 * sum(abs(p - 0.2) for p in got.values()) == pytest.approx(distance)
    # Erwartete Neuziehungen bei „(a, b) zuerst“: u(000) + u(001) + u(100)
    assert _dist(H1, (0, 1))[1].resamplings == pytest.approx(float(2 * U000 + U100))


def test_umgedrehte_liste_ist_hier_das_spiegelbild():
    first, _ = _dist(H1, (0, 1))
    second, _ = _dist(H1, (1, 0))
    assert all(first[s] == pytest.approx(second[s[::-1]]) for s in first)


@pytest.mark.parametrize("order", [(0, 1), (1, 0), None])
def test_handwerte_h2_extremal_je_ein_viertel(order):
    got, d = _dist(H2, order)
    assert sorted(got) == ["011", "100", "101", "111"]
    assert list(got.values()) == pytest.approx([0.25] * 4, abs=1e-13)
    # E[Neuziehungen] = Z1/Z0 = 4/4; je Neuziehung zwei Würfe, dazu die drei des Startwurfs
    assert d.resamplings == pytest.approx(1.0) and d.bits == pytest.approx(3 + 2 * 1.0)


def test_extremal_erkannt():
    assert CH.is_extremal(H2, CH.violation_table(3, H2))
    assert not CH.is_extremal(H1, CH.violation_table(3, H1))
    for both, expected in ((False, True), (True, False)):
        events = I.make_events(both)
        assert CH.is_extremal(events, CH.violation_table(12, events)) is expected


def test_abhaengige_paare_die_zugleich_eintreten_koennen():
    events = I.make_events(True)
    viol = CH.violation_table(12, events)
    pairs = [(i, j) for i in range(18) for j in range(i + 1, 18)
             if events[i].mask & events[j].mask and (viol[:, i] & viol[:, j]).any()]
    assert len(pairs) == 24
    for i, j in pairs:
        assert {events[i].kind, events[j].kind} == {"aus", "ein"} and events[i].node != events[j].node
    for street in range(12):                                                 # je Straße zwei
        assert sum(1 for i, j in pairs if events[i].mask & events[j].mask == 1 << street) == 2


def test_randfall_kein_ereignis_und_genau_eine_loesung():
    viol = CH.violation_table(3, ())
    d = CH.exact_distribution(3, (), CH.random_weights(viol), viol)
    assert d.p == pytest.approx([0.125] * 8) and d.resamplings == 0 and d.bits == 3
    # genau eine Lösung: jede Variable muss 1 sein
    events = tuple(Ev(1 << v, 0) for v in range(3))
    got, d = _dist(events, (0, 1, 2))
    assert got == {"111": pytest.approx(1.0)}


def test_randfall_keine_loesung_wird_abgewiesen():
    events = (Ev(0b1, 0b0), Ev(0b1, 0b1))
    viol = CH.violation_table(1, events)
    with pytest.raises(CH.NoSolution):
        CH.exact_distribution(1, events, CH.random_weights(viol), viol)
    with pytest.raises(CH.NoSolution):
        CH.rejection_distribution(1, viol)


def test_baum_hat_keine_senkenfreie_orientierung():
    # Pfad mit zwei Kanten (ein Baum): jede Orientierung hat eine Senke
    events = (Ev(0b01, 0b01), Ev(0b11, 0b10), Ev(0b10, 0b00))
    viol = CH.violation_table(2, events)
    assert len(CH.solutions(viol)) == 0


def test_verwerfen_ist_gleichverteilt_und_kostet_n_mal_zustaende_durch_loesungen():
    viol = CH.violation_table(3, H1)
    d = CH.rejection_distribution(3, viol)
    assert d.p == pytest.approx([0.2] * 5) and d.bits == pytest.approx(3 * 8 / 5) and d.resamplings == 0


def test_iterationsgrenze_meldet_sich_statt_still_abzubrechen(monkeypatch):
    monkeypatch.setattr(CH, "MAX_ITERATIONS", 3)
    viol = CH.violation_table(3, H1)
    with pytest.raises(RuntimeError, match="nicht beendet"):
        CH.exact_distribution(3, H1, CH.random_weights(viol), viol)
