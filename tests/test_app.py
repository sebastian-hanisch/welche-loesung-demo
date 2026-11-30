"""AppTest über alle Presets, die Ränder aller Regler, die Wähler der Experimente, den Permalink und den PDF-Knopf."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import wlo_constants as C
import wlo_evaluation as ev

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _run(at: AppTest) -> AppTest:
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _fresh_app(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for key, value in query.items():
        at.query_params[key] = value
    return _run(at)


def _texts(at) -> str:
    return " ".join(x.value for group in (at.markdown, at.success, at.info, at.warning, at.error, at.caption) for x in group)


def _metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_app_laedt_ohne_fehler_und_zeigt_die_voreinstellung():
    at = _fresh_app()
    assert not at.error
    assert _metric(at, "Lösungen") == "78" and _metric(at, "Abstand (berechnet)") == "0,096"
    text = _texts(at)
    assert "Wie kommt man an das heran, was der Zufall zusagt, und wie weit reicht die Zusage? Und was legt die Zusage nicht fest?" in text
    assert "„Neu würfeln, bis es passt“" in text and "„Gleiche Chancen, ungleiche Teams“" in text
    assert "keine Verkehrsplanung" in text
    # welche Zusage gemeint ist, steht vor den Ergebnissen; die Hinweise zur gierigen Regel und zu „fairer“ stehen auf der Seite
    assert "Die Zusage stammt hier von Moser und Tardos" in text and "Auf dem Netz dieser Seite ist die übliche Bedingung nicht erfüllt" in text
    assert "„Fairer“ und „schiefer“ vergleichen allein diesen Abstand" in text and ev.greedy_caption(C.BOTH) in text


def test_hinweis_zur_gierigen_regel_folgt_der_bedingung():
    at = _fresh_app(bed=C.EXIT_ONLY)
    assert ev.greedy_caption(C.EXIT_ONLY) in _texts(at) and ev.greedy_caption(C.BOTH) not in _texts(at)
    assert "Ob sie fairer ist als das Neuziehen" not in _texts(at)


EXPECTED_PRESET_METRICS = {
    "Nur Ausfahrt: alles flach": ("352", "0,000"),
    C.DEFAULT_PRESET: ("78", "0,096"),
    "Liste Zeile für Zeile (nahe am schiefen Rand)": ("78", "0,171"),
    "Von außen nach innen (ausgesuchte Liste)": ("78", "0,067"),
    "Zu wenige Ziehungen": ("78", "0,096"),
    "Kontrolle: alles neu würfeln": ("78", "0,000"),
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click()
    _run(at)
    assert not at.error
    assert (_metric(at, "Lösungen"), _metric(at, "Abstand (berechnet)")) == EXPECTED_PRESET_METRICS[name]
    p = C.PRESETS[name]
    analysis = ev.analyse(ev.Settings(bed=p["bed"], method=p["verfahren"], list_name=p["liste"], list_seed=p["listenseed"], n=p["n"],
                                      seed=p["seed"]))
    expected = ev.verdict_experiment1(analysis)[1]
    assert expected in [x.value for x in (*at.success, *at.info, *at.warning)]


def test_ausgesuchte_liste_ist_gekennzeichnet_und_sink_popping_nur_bei_einem_verbot():
    at = _fresh_app(verfahren="vorwaerts", liste="aussen")
    assert "nach Ansicht der Werte ausgesucht" in _texts(at) and "Sink-Popping** von Cohn" not in _texts(at)
    at.sidebar.radio(key="bed_select").set_value(C.EXIT_ONLY)
    _run(at)
    assert "Sink-Popping** von Cohn, Pemantle und Propp" in _texts(at)


def test_alle_verfahren_listen_und_bedingungen():
    at = _fresh_app()
    for bed in C.CONDITIONS:
        at.sidebar.radio(key="bed_select").set_value(bed)
        for method in C.METHODS:
            at.sidebar.selectbox(key="verfahren_select").set_value(method)
            _run(at)
            assert not at.error, (bed, method, [e.value for e in at.error])
        at.sidebar.selectbox(key="verfahren_select").set_value(C.BACKWARD)
        _run(at)
        for name in ("zeile", "spalte", "senken", "aussen", "gemischt"):
            at.sidebar.selectbox(key="liste_select").set_value(name)
            _run(at)
            assert not at.error


@pytest.mark.parametrize("n", C.N_OPTIONS)
def test_jede_ziehungszahl_mit_beiden_bedingungen(n):
    at = _fresh_app(n=str(n))
    assert at.sidebar.select_slider(key="n_select").value == n
    at.sidebar.radio(key="bed_select").set_value(C.EXIT_ONLY)
    _run(at)


@pytest.mark.parametrize("edge", [0, C.SEED_MAX])
def test_zufalls_seed_und_listen_seed_an_den_raendern(edge):
    at = _fresh_app(verfahren="vorwaerts", liste="gemischt", seed=str(edge), listenseed=str(edge))
    assert at.sidebar.number_input(key="seed_input").value == edge
    assert at.sidebar.number_input(key="listenseed_input").value == edge


@pytest.mark.parametrize("rank_bed", [(1, C.BOTH), (78, C.BOTH), (1, C.EXIT_ONLY), (352, C.EXIT_ONLY)])
def test_loesung_ansehen_erste_und_letzte(rank_bed):
    rank, bed = rank_bed
    at = _fresh_app(bed=bed)
    at.selectbox(key=f"rank_{bed}").set_value(rank)
    _run(at)
    assert at.selectbox(key=f"rank_{bed}").value == rank


@pytest.mark.parametrize("group_bed", [(1, C.BOTH), (9, C.BOTH), (50, C.EXIT_ONLY)])
def test_gruppe_ansehen(group_bed):
    group, bed = group_bed
    at = _fresh_app(bed=bed)
    at.selectbox(key=f"group_{bed}").set_value(group)
    _run(at)


@pytest.mark.parametrize("prefix", ["x2_r1", "x2_r2", "x3_r1", "x3_r2"])
def test_jeder_waehler_der_experimente(prefix):
    at = _fresh_app()
    for method in C.RULE_METHODS:
        at.selectbox(key=f"{prefix}_method").set_value(method)
        _run(at)
        assert not at.error
    at.selectbox(key=f"{prefix}_method").set_value(C.FORWARD)
    _run(at)
    for name in ("senken", "gemischt"):
        at.selectbox(key=f"{prefix}_list").set_value(name)
        _run(at)
    at.number_input(key=f"{prefix}_listseed").set_value(C.SEED_MAX)
    _run(at)
    at.selectbox(key=f"{prefix}_method").set_value(C.RANDOM)
    _run(at)
    at.selectbox(key=f"{prefix}_method").set_value(C.BACKWARD)
    _run(at)
    # ausgeblendete Wähler behalten ihren Wert
    assert at.selectbox(key=f"{prefix}_list").value == "gemischt"
    assert at.number_input(key=f"{prefix}_listseed").value == C.SEED_MAX


def test_experiment_2_voreinstellung_und_zweimal_dieselbe_regel():
    at = _fresh_app()
    assert any("Gleich weit von fair" in w.value for w in at.warning)
    at.selectbox(key="x2_r2_list").set_value("zeile")
    _run(at)
    assert any("Beide Male dieselbe Regel" in i.value for i in at.info)
    at.sidebar.radio(key="bed_select").set_value(C.EXIT_ONLY)
    _run(at)
    assert any("Hier ändert die Regel nichts" in s.value for s in at.success)


@pytest.mark.parametrize("table", [C.TABLE_MIN, 2, C.TABLE_MAX])
def test_experiment_3_tabelle_und_schritte(table):
    at = _fresh_app()
    at.number_input(key="x3_table").set_value(table)
    _run(at)
    sliders = [s for s in at.slider if s.label.startswith("Schritt")]
    if sliders:
        assert sliders[0].value == sliders[0].max
        sliders[0].set_value(0)
        _run(at)


def test_experiment_3_ohne_neuziehung_hat_keinen_schrittregler():
    solutions = {int(s) for s in ev.net(C.BOTH).sol}
    table = next(t for t in range(1, 1000) if ev.TB.Table(t).word(0) in solutions)
    at = _fresh_app()
    at.number_input(key="x3_table").set_value(table)
    _run(at)
    assert not [s for s in at.slider if s.label.startswith("Schritt")]
    assert any("schon eine Lösung" in i.value for i in at.info)


def test_permalink_uebernimmt_werte_und_verwirft_ungueltige():
    at = _fresh_app(bed="aus", verfahren="rueckwaerts", liste="spalte", n="2000", seed="42")
    assert at.sidebar.radio(key="bed_select").value == C.EXIT_ONLY
    assert at.sidebar.selectbox(key="verfahren_select").value == C.BACKWARD
    assert at.sidebar.selectbox(key="liste_select").value == "spalte"
    assert at.sidebar.select_slider(key="n_select").value == 2000 and at.sidebar.number_input(key="seed_input").value == 42
    broken = _fresh_app(bed="quer", verfahren="nix", liste="??", n="123", seed="abc", listenseed="-5")
    assert broken.sidebar.radio(key="bed_select").value == C.BOTH
    assert broken.sidebar.selectbox(key="verfahren_select").value == C.RANDOM
    assert broken.sidebar.select_slider(key="n_select").value == C.DEFAULT_N
    assert broken.sidebar.number_input(key="seed_input").value == C.DEFAULT_SEED
    clamped = _fresh_app(seed=str(10**9), verfahren="vorwaerts", liste="gemischt", listenseed="-5")
    assert clamped.sidebar.number_input(key="seed_input").value == C.SEED_MAX
    assert clamped.sidebar.number_input(key="listenseed_input").value == 0


def test_adresszeile_spiegelt_die_einstellung():
    at = _fresh_app()
    at.sidebar.radio(key="bed_select").set_value(C.EXIT_ONLY)
    _run(at)
    value = at.query_params["bed"]
    assert (value[0] if isinstance(value, list) else value) == "aus"


def test_pdf_knopf_erzeugt_download():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_make").click()
    _run(at)
    assert len(at.get("download_button")) == 1
    at.sidebar.number_input(key="seed_input").set_value(2)
    _run(at)
    assert not at.get("download_button")          # veralteter Bericht wird nicht mehr angeboten


def test_jeder_knopf_ohne_fehler():
    labels = [b.label for b in _fresh_app().button]
    assert len(labels) >= len(C.PRESETS) + 2
    for index in range(len(labels)):
        at = _fresh_app()
        at.button[index].click()
        _run(at)


@pytest.mark.parametrize("problem,mark", [("NoSolution", "Das Neuziehen liefe endlos"), ("RoundLimit", "nach 100 000 Neuziehungen nicht fertig")])
def test_sichtbare_meldung_statt_absturz(monkeypatch, problem, mark):
    """Auf diesem Netz nicht erreichbar; die Meldung wird mit einer Ersatzfunktion ausgelöst."""
    import wlo_chain
    import wlo_sample
    error = {"NoSolution": wlo_chain.NoSolution, "RoundLimit": wlo_sample.RoundLimit}[problem]

    def fail(settings):
        raise error("Test")

    monkeypatch.setattr(ev, "analyse", fail)
    import streamlit as st
    st.cache_data.clear()
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
        at.run()
        assert not at.exception, [str(e) for e in at.exception]
        assert len(at.error) == 1 and mark in at.error[0].value and not at.metric
    finally:
        st.cache_data.clear()
