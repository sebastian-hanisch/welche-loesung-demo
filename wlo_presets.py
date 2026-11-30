"""Permalink (Begrenzen), Presets, Zufalls-Seed-Knopf und das KEPT-Muster für ausblendbare Regler."""

import random
from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

import wlo_constants as C
import wlo_instance as I


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


def _choice(options):
    def cast(value):
        value = str(value)
        if value not in options:
            raise ValueError(value)
        return value
    return cast


def _int_choice(options):
    def cast(value):
        value = int(value)
        if value not in options:
            raise ValueError(value)
        return value
    return cast


SETTING_SPECS = {
    "bed_select": SettingSpec("bed", _choice(tuple(C.CONDITIONS)), C.BOTH, options=tuple(C.CONDITIONS)),
    "verfahren_select": SettingSpec("verfahren", _choice(tuple(C.METHODS)), C.RANDOM, options=tuple(C.METHODS)),
    "liste_select": SettingSpec("liste", _choice(I.LIST_NAMES), C.DEFAULT_LIST, options=I.LIST_NAMES),
    "listenseed_input": SettingSpec("listenseed", int, C.DEFAULT_LIST_SEED, 0, C.SEED_MAX),
    "n_select": SettingSpec("n", _int_choice(C.N_OPTIONS), C.DEFAULT_N, options=C.N_OPTIONS),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"bed": "bed_select", "verfahren": "verfahren_select", "liste": "liste_select", "listenseed": "listenseed_input",
               "n": "n_select", "seed": "seed_input"}
# Ausblendbare Regler: Streamlit löscht ihren Zustand, sobald sie nicht gezeichnet werden; der zuletzt gewählte Wert bleibt hier.
KEPT = {key: f"_kept_{key}" for key in ("liste_select", "listenseed_input")}


def current_value(state_key):
    """Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in KEPT:
        return st.session_state.get(state_key, st.session_state.get(KEPT[state_key], spec.default))
    return st.session_state.get(state_key, spec.default)


def relevant(state_key, method, list_name) -> bool:
    """Wirkt der Regler unter den aktuellen Einstellungen? Liste nur bei „Liste …“, Listen-Seed nur bei „gemischt“."""
    if state_key == "liste_select":
        return method in C.LIST_METHODS
    if state_key == "listenseed_input":
        return method in C.LIST_METHODS and list_name == I.MIXED
    return True


def init_session_state_defaults():
    """Standardwerte nur für Regler, die in jedem Lauf gezeichnet werden."""
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Unmittelbar vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def keep(state_key):
    """Nach dem Zeichnen: den gewählten Wert merken."""
    st.session_state[KEPT[state_key]] = st.session_state[state_key]


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, Ungültiges verwerfen, Zahlen auf die Grenzen begrenzen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = C.PRESETS[name][key]
            st.session_state.pop(state_key, None)       # der Regler nimmt den Wert aus KEPT, sobald er gezeichnet wird
        else:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte den aktuellen Einstellungen entsprechen, sonst None.

    Verglichen wird jeder Regler aus SETTING_SPECS, der unter den aktuellen Einstellungen wirkt (ein ausgeblendeter Regler ändert
    nichts und hebt die Markierung deshalb nicht auf)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    method, list_name = current_value("verfahren_select"), current_value("liste_select")
    for name, preset in C.PRESETS.items():
        if all(current_value(state_key) == preset[preset_key_of[state_key]]
               for state_key in SETTING_SPECS if relevant(state_key, method, list_name)):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
