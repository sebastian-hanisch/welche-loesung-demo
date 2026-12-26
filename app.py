"""Welche Lösung bekommt man? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Neuziehen verletzter Bedingungen (Moser-Tardos) auf einem ausgedachten Straßennetz: nicht ob eine Lösung gefunden wird, sondern welche
wie oft herauskommt.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import numpy as np
import pandas as pd
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import wlo_constants as C
import wlo_evaluation as ev
import wlo_frozen as F
import wlo_instance as I
import wlo_stats as ST
from wlo_chain import NoSolution
from wlo_layout import dunkles_design, kopf_css
from wlo_pdf_export import build_pdf
from wlo_presets import (
    SETTING_SPECS,
    bounds,
    current_value,
    init_session_state_defaults,
    keep,
    load_permalink_settings,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
)
from wlo_sample import RoundLimit
from wlo_visualization import build_groups, build_histogram, build_main, build_network, build_two_rules

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Welche Lösung bekommt man? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=64)
def _analysis(settings: ev.Settings):
    return ev.analyse(settings)


def _de(x, digits=3):
    return ev.de(x, digits)


def _kept_value(key, default):
    """Zustand eines ausblendbaren Reglers im Hauptbereich, vor dem Zeichnen gesetzt (KEPT-Muster)."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"_kept_{key}", default)


def rule_picker(prefix: str, title: str, default: ev.RuleSpec) -> ev.RuleSpec:
    """Auswahlregel und Liste eines Experiments (eigene Wähler, unabhängig von der Seitenleiste)."""
    st.markdown(f"**{title}**")
    method_key, list_key, seed_key = f"{prefix}_method", f"{prefix}_list", f"{prefix}_listseed"
    if method_key not in st.session_state:
        st.session_state[method_key] = default.method
    method = st.selectbox(f"{title}: Auswahlregel", list(C.RULE_METHODS), format_func=C.RULE_METHODS.get, key=method_key)
    list_name, list_seed = default.list_name, default.list_seed
    if method in C.LIST_METHODS:
        _kept_value(list_key, default.list_name)
        list_name = st.selectbox(f"{title}: Liste", list(I.LIST_NAMES), format_func=C.LIST_LABELS.get, key=list_key)
        st.session_state[f"_kept_{list_key}"] = list_name
        if list_name == I.MIXED:
            _kept_value(seed_key, default.list_seed)
            list_seed = int(st.number_input(f"{title}: Listen-Seed", 0, C.SEED_MAX, step=1, key=seed_key))
            st.session_state[f"_kept_{seed_key}"] = list_seed
    return ev.RuleSpec(method, list_name, list_seed)


def network_legend(bed: str) -> str:
    text = "Rot: Kreuzung ohne Ausfahrt (Senke)."
    if bed == C.BOTH:
        text += " Gelb: ohne Einfahrt (Quelle)."
    return text


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in wlo_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔎 Welche Lösung bekommt man?")
st.markdown(
    """
In dieser Reihe geht es um zwei Fragen: **Wie kommt man an das heran, was der Zufall zusagt, und wie weit reicht die Zusage? Und was legt die Zusage nicht fest?**
Die Zusage stammt hier von Moser und Tardos: Unter der Bedingung des **Lokalitätslemmas** (grob: jedes verbotene Ereignis ist selten und hängt nur mit wenigen anderen zusammen) bleibt die mittlere Zahl der Neuziehungen unter einer Schranke. Wie oft welche Lösung herauskommt, legt sie nicht fest. Auf dem Netz dieser Seite ist die übliche Bedingung nicht erfüllt; wie oft jede Lösung kommt, rechnet die Seite selbst aus.
Die Seite „Neu würfeln, bis es passt“ dieser Reihe fragt, ob das Neuziehen eine Lösung findet. Hier geht es darum, **welche** wie oft herauskommt, an einem kleinen Straßennetz mit zwölf Einbahnstraßen. Das Netz ist ein ausgedachtes **Bild**, keine Verkehrsplanung.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/welche-loesung-bekommt-man-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Zwölf Straßen eines kleinen Netzes bekommen per Münzwurf eine Richtung. Verletzt eine Kreuzung eine Regel, würfelt man nur ihre Straßen neu, bis alles passt. Die Seite fragt nicht, ob man ein gültiges Ergebnis findet, sondern wie oft jedes herauskommt.

Ist nur verboten, dass aus einer Kreuzung keine Straße hinausführt, kommt jedes gültige Ergebnis gleich oft. Darf außerdem keine Kreuzung ohne Zufahrt sein, sind manche häufiger als andere, und das hängt auch daran, welche verletzte Stelle man zuerst repariert. Alles neu zu würfeln wäre gerecht, kostet aber viel mehr Würfe. Das Netz ist ausgedacht, die Häufigkeiten sind dafür berechnet.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/welche-loesung-bekommt-man-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Neuziehen", expanded=True):
    st.markdown(
        """
1. **Würfeln:** jede Straße bekommt mit gleichen Chancen eine der beiden Richtungen.
2. **Neuziehen** (Verfahren von Moser und Tardos): Solange eine verbotene Stelle da ist (ein **schlechtes Ereignis**, hier eine Kreuzung ohne Ausfahrt oder ohne Einfahrt), wählt man **eine** davon und würfelt **nur ihre** Straßen neu.
3. **Welche** man wählt, sagt die **Auswahlregel**: **zufällige Wahl** (gleichverteilt unter den eingetretenen, in jedem Schritt neu), **Liste vorwärts** (die erste eingetretene in einer festen Reihenfolge) oder **Liste rückwärts** (dieselbe Liste von hinten).
4. Zum Vergleich: **alles neu würfeln (Verwerfen, englisch rejection sampling)**, bis nichts Verbotenes mehr da ist.

**Fair** heißt auf dieser Seite: **jede Lösung kommt gleich oft,** also mit Wahrscheinlichkeit 1/Z (Z = Zahl der Lösungen). Der **Abstand** zur Gleichverteilung (Totalvariationsabstand) ist der Anteil der Wahrscheinlichkeitsmasse, der anders verteilt werden müsste. „Fairer“ und „schiefer“ vergleichen allein diesen Abstand; bei der seltensten Lösung kann es andersherum sein.

**Ein Beispiel mit drei Schaltern a, b, c.** Verboten sind „a = 0 und b = 0“ und „b = 0 und c = 0“. Bei a = b = c = 0 sind beide Verbote verletzt. Es gibt fünf Lösungen, und die Regel entscheidet, wie oft jede kommt:
        """
    )
    small_rules = (("Liste: erst (a, b)", (0, 1)), ("Liste: erst (b, c)", (1, 0)), ("zufällige Wahl", None))
    st.markdown(ev.small_example_table(small_rules))
    st.markdown(
        "Jede Lösung hat zuerst denselben Startanteil 1/8. Was darüber hinausgeht, kommt aus den Reparaturen. "
        "Dreht man die Liste um, bleibt der Abstand gleich, aber statt 011 kommt jetzt 110 seltener."
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Netz**")
    bed = st.radio("Bedingung", list(C.CONDITIONS), format_func=C.CONDITIONS.get, key="bed_select",
                   help="Was an keiner Kreuzung vorkommen darf: keine Ausfahrt, oder zusätzlich keine Einfahrt.")
    st.markdown("**Verfahren**")
    method = st.selectbox("Verfahren", list(C.METHODS), format_func=C.METHODS.get, key="verfahren_select")
    if method in C.LIST_METHODS:
        seed_widget("liste_select")
        list_name = st.selectbox("Liste", list(SETTING_SPECS["liste_select"].options), format_func=C.LIST_LABELS.get, key="liste_select",
                                 help="„Von außen nach innen“ wurde nach Ansicht der Werte ausgesucht. Rückwärts gelesen heißt sie von innen nach außen.")
        keep("liste_select")
        if list_name == I.MIXED:
            seed_widget("listenseed_input")
            st.number_input("Listen-Seed", *bounds("listenseed_input"), step=1, key="listenseed_input",
                            help="Mischt alle 18 Ereignisse. Bei nur einer Bedingung fallen die Einträge „keine Einfahrt“ weg.")
            keep("listenseed_input")
    list_name = current_value("liste_select")
    list_seed = int(current_value("listenseed_input"))
    st.markdown("**Stichprobe**")
    n_draws = st.select_slider("Ziehungen", options=list(C.N_OPTIONS), key="n_select",
                               help="So viele Ergebnisse werden mit echten Läufen erzeugt.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"bed_select": bed, "verfahren_select": method, "liste_select": list_name, "listenseed_input": list_seed,
                   "n_select": int(n_draws), "seed_input": int(seed)})

settings = ev.Settings(bed=bed, method=method, list_name=list_name, list_seed=list_seed, n=int(n_draws), seed=int(seed))
try:
    a = _analysis(settings)
except (NoSolution, RoundLimit) as problem:
    kind, text = ev.verdict_no_solution() if isinstance(problem, NoSolution) else ev.verdict_round_limit()
    getattr(st, kind)(text)
    st.stop()
nt = ev.net(bed)
order = ST.display_order(a.p, nt.keys)

# --- Hauptbild (Experiment 1) -----------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Wie oft kommt welche Lösung? Eine Bedingung mehr")
st.markdown(f"**Bedingung: {C.CONDITIONS[bed]}**, {ev.rule_label(settings.spec)}, "
            f"{ev.thousands(a.settings.n)} Ziehungen. Wechseln Sie in der Seitenleiste die Bedingung.")
row1 = st.columns(4)
row1[0].metric("Lösungen", f"{a.z}", help=f"Von {ev.thousands(I.N_STATES)} möglichen Zuständen.")
row1[1].metric("Abstand (berechnet)", _de(a.tv), help="Totalvariationsabstand zur Gleichverteilung, aus allen Zuständen gerechnet.")
row1[2].metric("Häufigste Lösung", f"{_de(a.max_ratio, 2)}-mal fair")
row1[3].metric("Seltenste Lösung", f"{_de(a.min_ratio, 2)}-mal fair")
row2 = st.columns(4)
row2[0].metric("Test: p-Wert", ev.p_text(a.p_value), help="Chi-Quadrat-Anpassungstest gegen die Gleichverteilung über alle Lösungen. Er schlägt bei p unter 0,01 an.")
row2[1].metric("Nötige Ziehungen", "entfällt" if a.fair else f"etwa {ev.thousands(ev.rounded_draws(a.needed, a.settings.n))}",
               help="Für 80 % Trefferchance des Tests (Näherung). Bei berechnet fairer Verteilung gibt es nichts nachzuweisen.")
row2[2].metric("Gezogene Richtungen je Lösung", _de(a.bits, 1), help="Münzwürfe für Richtungen im Mittel, einschließlich der 12 des Startwurfs (berechnet); ohne den Zufall für die Wahl des Ereignisses.")
row2[3].metric("Zum Vergleich: alles neu würfeln", _de(ev.rejection_bits(bed), 1), help="Gezogene Richtungen je Lösung, 12 je Versuch.")
if not a.fair and a.settings.method in C.LIST_METHODS:
    st.caption(ev.list_note(bed, a.p, ev.distribution(bed, ev.RuleSpec(C.RANDOM)).p))
if a.settings.method in C.LIST_METHODS and a.settings.list_name == "aussen":
    st.caption("Die Liste „von außen nach innen“ wurde nach Ansicht der Werte ausgesucht. Sie ist nicht als beste Liste bewiesen.")

kind, text = ev.verdict_experiment1(a)
getattr(st, kind)(text)

rank_key = f"rank_{bed}"
chart_col, net_col = st.columns([3, 1])
with net_col:
    rank = st.selectbox("Lösung ansehen", list(range(1, a.z + 1)), format_func=lambda k: f"Rang {k}", key=rank_key,
                        help="Rang 1 ist die Lösung mit der größten berechneten Wahrscheinlichkeit; bei Gleichstand entscheidet die Bitfolge.")
    index = int(order[rank - 1])
    st.plotly_chart(build_network(int(nt.sol[index]), nt.events), width="stretch", key="net_main")
    st.caption(f"Berechnet {_de(float(a.p[index]) * a.z, 3)}-mal fair; gezogen {int(a.counts[index])}-mal "
               f"(fair im Mittel {_de(a.settings.n / a.z, 1)}).")
with chart_col:
    band = ST.noise_band(a.settings.n, a.z)
    st.plotly_chart(build_main(a.p, a.counts, order, a.settings.n, band, rank), width="stretch", key="main_chart")
    st.caption(f"Balken: berechnete Häufigkeit. Punkte: gezogen. Sortiert wird nach der berechneten Wahrscheinlichkeit, nie nach der "
               f"gezogenen Häufigkeit. Das graue Band ({band[0]} bis {band[1]}) gilt **punktweise**: Jede einzelne Lösung liegt bei fairer "
               "Ziehung mit mindestens 99 % darin. Einzelne Punkte außerhalb gibt es deshalb auch bei fairer Ziehung.")

if st.button("📄 PDF-Bericht erstellen", key="pdf_make"):
    st.session_state["pdf"] = (settings, build_pdf(a))
if "pdf" in st.session_state and st.session_state["pdf"][0] == settings:
    st.download_button("⬇️ PDF herunterladen", data=st.session_state["pdf"][1], file_name="welche-loesung.pdf", mime="application/pdf",
                       key="pdf_download")

kind, text = ev.verdict_trap(a)
getattr(st, kind)(text)

if bed == C.EXIT_ONLY:
    st.markdown(
        "Mit nur der Ausfahrt-Bedingung ist das ein bekanntes Verfahren, das **Sink-Popping** von Cohn, Pemantle und Propp: Es zieht "
        "senkenfreie Orientierungen gleichverteilt (hier zitiert nach Guo, Jerrum und Liu, §4.1). In der Darstellung bei Guo, Jerrum "
        "und Liu werden alle Senken zugleich neu gewürfelt; dass auch jede Einzelfolge dasselbe liefert, folgt aus der "
        "Vertauschbarkeit (siehe 📐)."
    )

st.markdown("**Vergleich auf diesem Netz** (Abstand berechnet; Aufwand: gezogene Richtungen je Lösung, ohne das Prüfen und ohne den "
            "Zufall für die Auswahl)")
st.dataframe(pd.DataFrame([{"Verfahren": r["verfahren"], "Abstand": _de(r["tv"]), "Gezogene Richtungen je Lösung": r["aufwand"]}
                           for r in ev.comparison_rows(settings)]), hide_index=True, width="stretch")
st.caption(ev.greedy_caption(bed))

st.markdown("---")

# --- Experiment 2 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Nur die Liste umsortiert")
st.markdown("Zwei Auswahlregeln unter der Bedingung aus der Seitenleiste. Das Verfahren der Seitenleiste wirkt hier nicht. "
            "Dass die Regel festlegt, was eine Zusage offenlässt, zeigt auch die Seite „Gleiche Chancen, ungleiche Teams“ dieser Reihe.")
c1, c2 = st.columns(2)
with c1:
    spec1 = rule_picker("x2_r1", "Regel 1", ev.RuleSpec(C.FORWARD, "zeile"))
with c2:
    spec2 = rule_picker("x2_r2", "Regel 2", ev.RuleSpec(C.FORWARD, "spalte"))
d1, d2 = ev.distribution(bed, spec1), ev.distribution(bed, spec2)
random_p = ev.distribution(bed, ev.RuleSpec(C.RANDOM)).p
random_tv = ST.tv(random_p)
kind, text = ev.verdict_experiment2(bed, spec1, spec2, d1.p, d2.p)
getattr(st, kind)(text)
for number, spec, d in ((1, spec1, d1), (2, spec2, d2)):
    if spec.method in C.LIST_METHODS:
        st.markdown(f"Regel {number}: {ev.list_note(bed, d.p, random_p)}")
st.markdown(f"Dieselbe Lösung: größtes Verhältnis Regel 1 / Regel 2 = **{_de(ev.largest_ratio(d1.p, d2.p), 2)}**.")
st.plotly_chart(build_two_rules(d1.p, d2.p, ST.display_order(d1.p, nt.keys), ev.rule_label(spec1), ev.rule_label(spec2)),
                width="stretch", key="x2_bars")
if bed == C.BOTH:
    sample = F.list_samples()[0]
    marks = [(f"Regel 1 ({_de(ST.tv(d1.p))})", ST.tv(d1.p), C.COLOR_BAR, "solid"),
             (f"Regel 2 ({_de(ST.tv(d2.p))})", ST.tv(d2.p), C.COLOR_BAR_2, "dash"),
             (f"zufällige Wahl ({_de(random_tv)})", random_tv, C.COLOR_DOT, "dot"),
             ("fair (0)", 0.0, C.COLOR_FAIR, "solid")]
    st.plotly_chart(build_histogram(F.list_tv_values(), marks), width="stretch", key="x2_hist")
    st.caption(f"Grau: eine Stichprobe von {ev.thousands(sample['zahl'])} Listen, alle 18 Ereignisse gemischt (vorab gerechnet). "
               f"Abstand zwischen {_de(sample['min'])} und {_de(sample['max'])}, Median {_de(sample['median'])}. Die Spanne gilt für "
               "diese Stichprobe, nicht für alle Listen.")

st.markdown("**Kontrolle jenseits des Netzes: zufällige 3-SAT-Formeln mit 12 Variablen** (vorab gerechnet)")
sat_rows = [F.sat_summary(m) for m in (12, 24, 36)]
st.dataframe(pd.DataFrame([{
    "Klauseln": r["klauseln"],
    "Lösungen (Median)": int(round(r["loesungen_median"])),
    "zufällige Wahl": _de(r["zufaellige_wahl"]),
    "Listen: kleinste / mittlere / größte": f"{_de(r['listen_min'])} / {_de(r['listen_median'])} / {_de(r['listen_max'])}",
    "Listen fairer als zufällige Wahl": f"{ev.thousands(r['paare_fairer'])} von {ev.thousands(r['paare'])}",
} for r in sat_rows]), hide_index=True, width="stretch")
st.caption(ev.sat_sentence(sat_rows))

st.markdown("---")

# --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Dieselben Würfel, andere Regel")
st.markdown("Jede Straße hat eine **feste Folge von Würfen** (Neuziehtabelle). Muss eine Regel eine Straße neu würfeln, nimmt sie den "
            "nächsten Wurf dieser Straße. Beide Regeln sehen dieselbe Tabelle; die zufällige Wahl hat für ihre Wahl einen eigenen Strom "
            "aus dem Zufalls-Seed.")
c1, c2, c3 = st.columns([2, 2, 1])
with c1:
    rule_a = rule_picker("x3_r1", "Regel 1", ev.RuleSpec(C.FORWARD, "zeile"))
with c2:
    rule_b = rule_picker("x3_r2", "Regel 2", ev.RuleSpec(C.BACKWARD, "zeile"))
with c3:
    if "x3_table" not in st.session_state:
        st.session_state["x3_table"] = C.DEFAULT_TABLE
    table_number = int(st.number_input("Tabellen-Nummer", C.TABLE_MIN, C.TABLE_MAX, step=1, key="x3_table"))
run_a = ev.table_run(bed, rule_a, table_number, settings.seed)
run_b = ev.table_run(bed, rule_b, table_number, settings.seed)
kind, text = ev.verdict_experiment3(bed, rule_a, rule_b, run_a, run_b)
getattr(st, kind)(text)
longest = max(run_a.n_resamplings, run_b.n_resamplings)
step = 0
if longest > 0:
    step_key = f"x3_step_{bed}_{table_number}_{rule_a.canonical()}_{rule_b.canonical()}_{settings.seed}"
    if step_key not in st.session_state:
        st.session_state[step_key] = longest
    step = st.slider("Schritt (Zahl der Neuziehungen bis hierher)", 0, longest, key=step_key)
columns = st.columns(2)
for column, number, rule, run in ((columns[0], 1, rule_a, run_a), (columns[1], 2, rule_b, run_b)):
    with column:
        here = min(step, run.n_resamplings)
        now = run.steps[here]
        changed = nt.events[run.steps[here - 1].chosen].mask if here > 0 else 0
        st.markdown(f"**Regel {number}:** {ev.rule_label(rule)}")
        st.plotly_chart(build_network(now.state, nt.events, now.chosen, changed), width="stretch", key=f"x3_net_{number}")
        st.markdown(ev.step_text(nt.events, run, here))
st.caption(network_legend(bed) + " Ring: wird als Nächstes neu gewürfelt. Blau: eben neu gewürfelt.")
with st.expander("Würfeltabelle ansehen"):
    st.dataframe(pd.DataFrame(ev.table_rows(run_a, run_b, table_number, step)), hide_index=True, width="stretch")
    st.caption("Je Straße (zwischen zwei Kreuzungen) die Folge ihrer Würfe; der Pfeil gibt die Richtung an. ① zeigt den Wurf, der bei "
               "Regel 1 im gewählten Schritt gilt, ② den bei Regel 2.")
st.markdown(ev.dice_sentence())
st.dataframe(pd.DataFrame(ev.dice_rows()), hide_index=True, width="stretch")

st.markdown("---")

# --- Experiment 4 -------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wer wird bevorzugt?")
symmetries = "Drehen, Spiegeln und „alle Pfeile umdrehen“" if bed == C.BOTH else "Drehen und Spiegeln"
group_order = ev.group_order(bed)
st.markdown(f"Die {a.z} Lösungen zerfallen unter {symmetries} in **{len(group_order)} Gruppen**. Gezeigt ist die Regel aus der "
            f"Seitenleiste: {ev.rule_label(settings.spec)}. **Jede Lösung hat denselben Startanteil. Jede Schiefe kommt aus den "
            "Reparaturen.**")
kind, text = ev.verdict_experiment4(bed, a.p)
getattr(st, kind)(text)
c1, c2 = st.columns([3, 1])
with c2:
    group_position = st.selectbox("Gruppe ansehen", list(range(1, len(group_order) + 1)), format_func=lambda k: f"Gruppe {k}",
                                  key=f"group_{bed}")
    members = np.flatnonzero(nt.groups == group_order[group_position - 1])
    example = min(members, key=lambda i: nt.keys[i])
    st.plotly_chart(build_network(int(nt.sol[example]), nt.events, height=220), width="stretch", key="net_group")
    st.caption(ev.group_text(a.p, members))
with c1:
    st.plotly_chart(build_groups(a.p, nt.groups, group_order, group_position), width="stretch", key="group_chart")
    st.caption("Die Gruppen stehen für alle Regeln in derselben Folge: nach ihrem Mittel bei zufälliger Wahl. Warum eine Gruppe vorn "
               "liegt, erklärt diese Seite nicht.")

st.markdown("---")

# --- Kernfragen ---------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfragen")
for question, (kind, text) in (
    ("Ist die gewählte Ausgabe fair?", ev.question_fair(a)),
    ("Ändert die Liste etwas?", ev.question_list(bed)),
    ("Reichen die Ziehungen, um es zu sehen?", ev.question_enough(a)),
    ("Was kostet es, fair zu sein?", ev.question_cost(a)),
):
    st.markdown(f"**{question}**")
    getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen ------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(ev.limits_markdown())

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/welche-loesung-bekommt-man-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind das Netz, die schlechten Ereignisse und eine Auswahlregel; gesucht ist die Wahrscheinlichkeit, mit der jede Lösung herauskommt.

| Symbol | Bedeutung |
|---|---|
| $n = 12$ | Zahl der Straßen; ein Zustand $s$ legt jede Richtung fest ($2^{12} = 4096$ Zustände) |
| $A_j$ | schlechtes Ereignis $j$ (Kreuzung ohne Ausfahrt oder ohne Einfahrt); es hängt an $k_j$ Straßen $\mathrm{var}(A_j)$ |
| $V(s)$, $B$, $Z$ | in $s$ eingetretene Ereignisse; Zustände mit mindestens einem; Zahl der Lösungen |
| $w_j(s)$ | Wahrscheinlichkeit, mit der die Auswahlregel in $s$ das Ereignis $A_j$ wählt |
| $u(s)$ | erwartete Zahl der Besuche eines verletzten Zustands $s$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/welche-loesung-bekommt-man-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind das Netz, die schlechten Ereignisse und eine Auswahlregel; gesucht ist die Wahrscheinlichkeit, mit der jede Lösung herauskommt.

| Symbol | Bedeutung |
|---|---|
| $n = 12$ | Zahl der Straßen; ein Zustand $s$ legt jede Richtung fest ($2^{12} = 4096$ Zustände) |
| $A_j$ | schlechtes Ereignis $j$ (Kreuzung ohne Ausfahrt oder ohne Einfahrt); es hängt an $k_j$ Straßen $\mathrm{var}(A_j)$ |
| $V(s)$, $B$, $Z$ | in $s$ eingetretene Ereignisse; Zustände mit mindestens einem; Zahl der Lösungen |
| $w_j(s)$ | Wahrscheinlichkeit, mit der die Auswahlregel in $s$ das Ereignis $A_j$ wählt |
| $u(s)$ | erwartete Zahl der Besuche eines verletzten Zustands $s$ |

**Ein Neuziehschritt.** Von $s \in B$ nach $t$:

$$Q(s,t) = \sum_{j \in V(s)} w_j(s)\, 2^{-k_j}\, \mathbf{1}\big[\, t = s \text{ außerhalb von } \mathrm{var}(A_j) \big]$$

Der Startwurf ist gleichverteilt. Für die Besuche der verletzten Zustände gilt

$$u(t) = 2^{-n} + \sum_{s \in B} u(s)\, Q(s,t) \qquad (t \in B)$$

und jede Lösung $z$ bekommt ihren Startanteil plus den Zufluss aus den Reparaturen:

$$P(z) = 2^{-n} + \sum_{s \in B} u(s)\, Q(s,z)$$

Die Seite rechnet das über alle Zustände in Gleitkommazahlen (Massen-Iteration, bis weniger als $10^{-14}$ Wahrscheinlichkeit unterwegs ist). Der Abstand zur Gleichverteilung ist

$$\mathrm{TV} = \tfrac{1}{2} \sum_{z} \Big\lvert P(z) - \tfrac{1}{Z} \Big\rvert$$

**Wann ist das Neuziehen gleichverteilt?** Bedingung 5 bei Guo, Jerrum und Liu („extremal“): Haben zwei Ereignisse eine gemeinsame Straße, können sie nicht zugleich eintreten. Satz 8 dort: Gilt das und hält die Fassung an, die alle eingetretenen Ereignisse **zugleich** neu würfelt, so ist die Ausgabe die Produktverteilung der Variablen, bedingt darauf, dass kein Ereignis eingetreten ist; bei gleichen Münzchancen also gleichverteilt auf den Lösungen. Dass jede Einzelfolge dasselbe liefert, folgt aus einer einfachen Überlegung (nicht aus dem Satz): Zwei gleichzeitig eingetretene Ereignisse haben dann keine gemeinsame Straße, das eine neu zu würfeln lässt das andere bestehen, die Schritte vertauschen.

**Aufwand im extremalen Fall.** Satz 13 dort: Die erwartete Zahl neu gewürfelter Ereignisse ist $\sum_j q_j / q_\emptyset$, mit $q_j$ der Wahrscheinlichkeit, dass genau $A_j$ eintritt, und $q_\emptyset$, dass keines eintritt. Für die Senken ist das Satz 15: $Z_{1} / Z_{0}$ (Zustände mit genau einer Senke durch senkenfreie Zustände), auf diesem Netz

$$\frac{Z_1}{Z_0} = \frac{1601}{352} \approx 4{,}548$$

**Der Test.** Aus $N$ Ziehungen mit Häufigkeiten $h_z$:

$$X^2 = \sum_{z} \frac{(h_z - N/Z)^2}{N/Z}$$

Unter Gleichverteilung ist $X^2$ näherungsweise Chi-Quadrat-verteilt mit $Z - 1$ Freiheitsgraden; der Test schlägt bei $p < 0{,}01$ an. Ziehen die Läufe mit Wahrscheinlichkeiten $P(z)$, ist

$$E\,[X^2] = (Z - 1) + (N - 1)\, D, \qquad D = Z \sum_{z} P(z)^2 - 1$$

Die nötige Ziehungszahl für 80 % Trefferchance wird mit der nichtzentralen Chi-Quadrat-Verteilung (Nichtzentralität $N D$) genähert; sie wächst etwa wie $1/D$.

**Quellen.** Guo, Jerrum, Liu: Uniform Sampling Through the Lovász Local Lemma, arXiv:1611.01647v4 (gelesen: Algorithmus 1, Bedingung 5, Sätze 8 und 13, §4.1 mit Algorithmus 3 und Satz 15, Stellen der Einleitung). Das Neuziehverfahren und die Schranke für die Zahl der Neuziehungen stammen von Moser und Tardos, Sink-Popping von Cohn, Pemantle und Propp; beide Originale sind hier nicht gelesen und nach Guo, Jerrum und Liu zitiert.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
