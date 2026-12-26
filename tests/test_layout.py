"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

`aktives_preset` vergleicht jeden wirkenden Regler aus SETTING_SPECS mit dem Preset. Ausgeblendete Regler (Liste, Listen-Seed) wirken
nicht und heben die Markierung nicht auf; sobald sie sichtbar sind, muss jede Änderung sie aufheben."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import wlo_constants as C
import wlo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
TITEL = "🔎 Welche Lösung bekommt man?"


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _markiert(at) -> list:
    return [name for name, typ in _typen(at).items() if typ == "primary"]


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value == TITEL


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    assert _markiert(_app()) == [C.DEFAULT_PRESET]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert _markiert(at) == [name]
    at.run()
    assert _markiert(at) == [name]


def _alle_regler_sichtbar() -> AppTest:
    at = _app()
    at.sidebar.selectbox(key="verfahren_select").set_value(C.FORWARD).run()
    at.sidebar.selectbox(key="liste_select").set_value("gemischt").run()
    return at


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _alle_regler_sichtbar()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS), schluessel


def _anderer_wert(state_key, current):
    spec = P.SETTING_SPECS[state_key]
    if state_key == "liste_select":
        return "spalte"          # zu dieser Liste gibt es kein Preset
    if spec.options:
        return next(o for o in spec.options if o != current)
    return spec.hi if current != spec.hi else spec.lo


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_wirkenden_reglers_hebt_die_hervorhebung_auf(state_key):
    # Ausgangspunkt, von dem eine einzelne Änderung im Allgemeinen auf kein anderes Preset führt
    base = "Von außen nach innen (ausgesuchte Liste)"
    at = _app()
    at.sidebar.button(key=f"preset_{base}").click().run()
    assert _markiert(at) == [base]
    if state_key == "listenseed_input":
        at.sidebar.selectbox(key="liste_select").set_value("gemischt").run()
        assert not _markiert(at)
    regler = _regler(at, state_key)
    new_value = _anderer_wert(state_key, regler.value)
    regler.set_value(new_value).run()
    assert not at.exception
    assert base not in _markiert(at)
    # Ist jetzt ein anderes Preset markiert, entsprechen die Regler genau diesem Preset (nur „Auch Einfahrt: schief“ ist erreichbar:
    # ohne Liste zählt die gewählte Liste nicht).
    assert _markiert(at) == ([C.DEFAULT_PRESET] if (state_key, new_value) == ("verfahren_select", C.RANDOM) else [])
    at.sidebar.button(key=f"preset_{base}").click().run()
    assert _markiert(at) == [base]


def test_ausgeblendete_liste_hebt_die_markierung_nicht_auf():
    at = _app()
    at.sidebar.selectbox(key="verfahren_select").set_value(C.FORWARD).run()
    at.sidebar.selectbox(key="liste_select").set_value("spalte").run()
    at.sidebar.selectbox(key="verfahren_select").set_value(C.RANDOM).run()
    assert not at.exception
    assert _markiert(at) == [C.DEFAULT_PRESET]
    # die gewählte Liste bleibt erhalten und kommt beim Zurückschalten wieder
    at.sidebar.selectbox(key="verfahren_select").set_value(C.FORWARD).run()
    assert at.sidebar.selectbox(key="liste_select").value == "spalte"


def test_zufallsknopf_aendert_den_zufalls_seed():
    at = _app()
    before = at.sidebar.number_input(key="seed_input").value
    next(b for b in at.sidebar.button if b.label == "🎲 Neuer Zufalls-Seed").click().run()
    assert not at.exception and at.sidebar.number_input(key="seed_input").value != before


def test_reihenfolge_der_abschnitte_auf_der_seite():
    at = _app()
    headings = [h.value for h in at.main.subheader]
    assert headings == ["🔬 Nur die Liste umsortiert", "🔬 Dieselben Würfel, andere Regel", "🔬 Wer wird bevorzugt?",
                        "🚧 Wo die Annahmen enden"]
    assert [e.label for e in at.main.expander][:2] == ["💬 In einfachen Worten", "So funktioniert das Neuziehen"]
    assert [e.label for e in at.main.expander][-1] == "📐 Mathematische Formulierung"
    assert not at.tabs
