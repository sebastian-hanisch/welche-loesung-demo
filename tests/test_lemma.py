"""Gilt auf dem 3 x 3-Netz die Bedingung des Lokalitätslemmas? Nachgerechnet für den Satz im Abschnitt „Wo die Annahmen enden“.

Geprüft werden (a) die übliche unsymmetrische Form (gibt es x_i in (0, 1) mit Pr(A_i) <= x_i * Produkt (1 - x_j) über die Nachbarn?),
(b) die symmetrische Form e * p * (d + 1) <= 1 und (c) Shearers Bedingung (das Unabhängigkeitspolynom ist für jede Teilmenge der
Ereignisse positiv). Jeweils für den Abhängigkeitsgraphen (gemeinsame Straße) und den Konfliktgraphen (gemeinsame Straße mit
widersprechenden Werten)."""

import math

import pytest

import wlo_evaluation as ev
import wlo_instance as I


def neighbourhoods(events, conflict_only):
    out = []
    for i, a in enumerate(events):
        out.append([j for j, b in enumerate(events) if j != i and a.mask & b.mask
                    and (not conflict_only or (a.bad & b.mask) != (b.bad & a.mask))])
    return out


def smallest_x(probabilities, neighbours):
    """Kleinste Lösung von x = p / Produkt(1 - x_j) durch monotone Iteration von 0 aus; None, wenn sie (0, 1) verlässt."""
    x = [0.0] * len(probabilities)
    for _ in range(100_000):
        old = x[:]
        for a in range(len(x)):
            x[a] = probabilities[a] / math.prod(1 - x[b] for b in neighbours[a])
            if x[a] >= 1:
                return None
        if max(abs(u - v) for u, v in zip(x, old)) < 1e-14:
            return x
    raise AssertionError("nicht entschieden")


def smallest_polynomial(probabilities, neighbours):
    """Kleinster Wert des Unabhängigkeitspolynoms über alle Teilmengen: Z(S) = Z(S - a) - p_a * Z(S - a - Nachbarn(a))."""
    closed = [sum(1 << b for b in neighbours[a]) | (1 << a) for a in range(len(probabilities))]
    value = [1.0] * (1 << len(probabilities))
    for s in range(1, 1 << len(probabilities)):
        a = s.bit_length() - 1
        value[s] = value[s ^ (1 << a)] - probabilities[a] * value[s & ~closed[a]]
    return min(value), value[-1]


def test_positive_gegenfaelle_damit_die_pruefung_ja_sagen_kann():
    assert smallest_x([0.2, 0.2], [[1], [0]]) is not None
    # zwei Ereignisse mit p = 0,2: 1 - 0,4 = 0,6 > 0
    assert smallest_polynomial([0.2, 0.2], [[1], [0]])[0] == pytest.approx(0.6)
    assert smallest_x([0.6, 0.6], [[1], [0]]) is None and smallest_polynomial([0.6, 0.6], [[1], [0]])[0] < 0


@pytest.mark.parametrize("conflict_only", [False, True])
@pytest.mark.parametrize("both,shearer_holds,e_form", [(False, True, 3.40), (True, False, 6.80)])
def test_bedingung_des_lemmas_auf_dem_netz(both, shearer_holds, e_form, conflict_only):
    events = I.make_events(both)
    probabilities = [0.5 ** bin(e.mask).count("1") for e in events]
    neighbours = neighbourhoods(events, conflict_only)
    assert smallest_x(probabilities, neighbours) is None                       # übliche Form: keine zulässigen x
    smallest, whole = smallest_polynomial(probabilities, neighbours)
    assert (smallest > 1e-9) is shearer_holds and abs(smallest) > 1e-3          # deutlich auf einer Seite der Null
    degree = max(len(n) for n in neighbourhoods(events, False))
    assert round(math.e * max(probabilities) * (degree + 1), 2) == e_form       # symmetrische Form: weit über 1
    if not both:
        assert neighbourhoods(events, True) == neighbourhoods(events, False)


def test_der_satz_auf_der_seite_nennt_genau_das():
    text = ev.limits_markdown()
    assert "Auf diesem Netz ist die übliche Form der Bedingung nicht erfüllt" in text
    assert "ist mit nur der Ausfahrt-Bedingung erfüllt, mit beiden Verboten nicht" in text and "höchstens" in text
