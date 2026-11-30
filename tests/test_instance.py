"""Netz, Ereignisse und benannte Listen gegen Handrechnung."""

import itertools

import pytest

import wlo_instance as I


def test_zwoelf_strassen_in_fester_nummerierung():
    assert I.EDGES == ((0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (3, 6), (4, 5), (4, 7), (5, 8), (6, 7), (7, 8))
    assert I.N_STREETS == 12 and I.N_STATES == 4096


def test_ereignis_an_der_ecke_von_hand():
    # Kreuzung 0 liegt an den Straßen 0 (0-1) und 1 (0-3), beide Male als kleinere Nummer.
    # Ohne Ausfahrt: beide Pfeile zeigen zur 0, also 1->0 und 3->0, Bits 1 und 1.
    sink = I.node_event(0, I.NO_EXIT)
    assert sink.mask == 0b11 and sink.bad == 0b11
    source = I.node_event(0, I.NO_ENTRY)
    assert source.mask == 0b11 and source.bad == 0b00
    with pytest.raises(ValueError):
        I.node_event(0, "quer")


def test_ereignisse_gegen_die_definition_ueber_die_pfeile():
    for state in range(I.N_STATES):
        arrows = I.arrows(state)
        for ev in I.make_events(True):
            degree = sum(1 for a, b in arrows if (a if ev.kind == I.NO_EXIT else b) == ev.node)
            assert (state & ev.mask == ev.bad) == (degree == 0)


def test_zahl_und_folge_der_ereignisse():
    assert [e.key for e in I.make_events(False)] == [(v, "aus") for v in range(9)]
    both = I.make_events(True)
    assert len(both) == 18 and both[0].key == (0, "aus") and both[1].key == (0, "ein") and both[17].key == (8, "ein")
    assert sorted(bin(e.mask).count("1") for e in I.make_events(False)) == [2, 2, 2, 2, 3, 3, 3, 3, 4]


def test_bitfolge_beginnt_mit_strasse_null():
    assert I.bit_string(0b1, 3) == "100" and I.bit_string(0b110, 3) == "011"


@pytest.mark.parametrize("name", list(I.NAMED_LISTS))
def test_jede_benannte_liste_enthaelt_alle_18_ereignisse_einmal(name):
    assert sorted(I.NAMED_LISTS[name]) == sorted(itertools.product(range(9), ("aus", "ein")))


def test_listen_von_hand():
    assert I.ROW_LIST[:4] == ((0, "aus"), (0, "ein"), (1, "aus"), (1, "ein"))
    assert [v for v, _ in I.COLUMN_LIST[::2]] == [0, 3, 6, 1, 4, 7, 2, 5, 8]
    assert [k for _, k in I.EXITS_FIRST_LIST] == ["aus"] * 9 + ["ein"] * 9
    # zweite Blockliste: dieselben Blöcke, in jedem spaltenweise
    assert [k for _, k in I.EXITS_FIRST_COLUMN_LIST] == ["aus"] * 9 + ["ein"] * 9
    assert [v for v, _ in I.EXITS_FIRST_COLUMN_LIST] == [0, 3, 6, 1, 4, 7, 2, 5, 8] * 2


def test_von_aussen_nach_innen_ist_die_eingefrorene_folge():
    nodes = [v for v, _ in I.OUTSIDE_IN_LIST]
    assert nodes == [8, 8, 6, 6, 2, 2, 0, 0, 7, 7, 5, 5, 3, 3, 1, 1, 4, 4]
    assert [k for _, k in I.OUTSIDE_IN_LIST] == ["ein", "aus"] * 9          # je „keine Einfahrt“ vor „keine Ausfahrt“
    assert set(nodes[:8]) == {0, 2, 6, 8} and set(nodes[8:16]) == {1, 3, 5, 7} and set(nodes[16:]) == {4}


def test_gemischte_liste_haengt_nur_am_listen_seed():
    assert I.mixed_list(7) == I.mixed_list(7) != I.mixed_list(8)
    assert sorted(I.mixed_list(7)) == sorted(I.ROW_LIST)
    assert I.list_sequence("gemischt", 7) == I.mixed_list(7)
    assert I.list_sequence("zeile", 7) == I.ROW_LIST


def test_bei_nur_ausfahrt_fallen_die_einfahrt_eintraege_weg():
    events = I.make_events(False)
    assert I.order_from_sequence(events, I.OUTSIDE_IN_LIST) == (8, 6, 2, 0, 7, 5, 3, 1, 4)
    assert I.order_from_sequence(events, I.EXITS_FIRST_LIST) == I.order_from_sequence(events, I.ROW_LIST) == tuple(range(9))
    with pytest.raises(ValueError):
        I.order_from_sequence(events, I.ROW_LIST[:5])
