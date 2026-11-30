"""Presets: vollständig, gültig, und jedes zeigt mit den festen Zufalls-Seeds, was sein Name verspricht."""

import pytest

import wlo_constants as C
import wlo_evaluation as ev
import wlo_presets as P
import wlo_stats as ST


def settings_of(name):
    p = C.PRESETS[name]
    return ev.Settings(bed=p["bed"], method=p["verfahren"], list_name=p["liste"], list_seed=p["listenseed"], n=p["n"], seed=p["seed"])


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP) and len(C.PRESETS) == 6
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]
        for key, state_key in P.PRESET_KEYS.items():
            assert P.SETTING_SPECS[state_key].caster(preset[key]) == preset[key]


def test_zufalls_seed_und_listen_seed_sind_in_jedem_preset_eins():
    assert all(p["seed"] == 1 and p["listenseed"] == 1 for p in C.PRESETS.values())


def test_standard_preset_ist_die_standardeinstellung():
    assert settings_of(C.DEFAULT_PRESET) == ev.Settings()
    assert all(P.SETTING_SPECS[state].default == C.PRESETS[C.DEFAULT_PRESET][key] for key, state in P.PRESET_KEYS.items())
    assert C.DEFAULT_N > 2026 > 0          # über der größten hier berechneten nötigen Zahl (beste gefundene Liste, siehe Test claims)


# Verdikt, das jedes Preset mit seinen Seeds zeigt: (Stichwort im Text, Art)
EXPECTED = {
    "Nur Ausfahrt: alles flach": ("Kein Unterschied", "success"),
    C.DEFAULT_PRESET: ("Mit diesen", "warning"),
    "Liste Zeile für Zeile (nahe am schiefen Rand)": ("Mit diesen", "warning"),
    "Von außen nach innen (ausgesuchte Liste)": ("Mit diesen", "warning"),
    "Zu wenige Ziehungen": ("hier nicht nachgewiesen", "warning"),
    "Kontrolle: alles neu würfeln": ("Fair nach Konstruktion", "success"),
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_was_es_verspricht(name):
    mark, kind = EXPECTED[name]
    got_kind, text = ev.verdict_experiment1(ev.analyse(settings_of(name)))
    assert got_kind == kind and mark in text, text


def test_presets_halten_ihr_versprechen_ueber_die_rechnung():
    random_tv = ST.tv(ev.distribution(C.BOTH, ev.RuleSpec(C.RANDOM)).p)
    flat = ev.analyse(settings_of("Nur Ausfahrt: alles flach"))
    assert flat.fair and flat.extremal
    row = ev.analyse(settings_of("Liste Zeile für Zeile (nahe am schiefen Rand)"))
    assert row.tv > 0.17 and 250 < row.needed < 270
    outside = ev.analyse(settings_of("Von außen nach innen (ausgesuchte Liste)"))
    assert outside.tv < random_tv and 1750 < outside.needed < 1870
    random_p = ev.distribution(C.BOTH, ev.RuleSpec(C.RANDOM)).p
    assert ev.list_note(C.BOTH, outside.p, random_p).startswith("Im Abstand fairer als die zufällige Wahl")
    few = ev.analyse(settings_of("Zu wenige Ziehungen"))
    assert few.settings.n == 200 < few.needed and few.settings.method == C.RANDOM and few.power < 0.15
    assert 830 < ev.analyse(settings_of(C.DEFAULT_PRESET)).needed < 860
