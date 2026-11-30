"""PDF-Export und die Abbildungen: sie zeigen die Größen, die sie zeigen sollen, und alle Achsen sind gesperrt."""

import numpy as np
import pytest

import wlo_constants as C
import wlo_evaluation as ev
import wlo_instance as I
import wlo_pdf_export as PDF
import wlo_stats as ST
import wlo_visualization as V


def _settings(name):
    p = C.PRESETS[name]
    return ev.Settings(bed=p["bed"], method=p["verfahren"], list_name=p["liste"], list_seed=p["listenseed"], n=p["n"], seed=p["seed"])


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_pdf_je_preset(name):
    a = ev.analyse(_settings(name))
    data = PDF.build_pdf(a)
    assert data.startswith(b"%PDF") and len(data) > 1000
    text = " ".join(PDF.latin1(line) for line in PDF.report_lines(a))
    assert f"Lösungen: {a.z}" in text and ev.de(a.tv, 4) in text and "**" not in text and "?" not in text.replace("Welche", "")


def test_latin1_ersetzt_alles_was_die_kernschrift_nicht_kennt():
    assert PDF.latin1("„a“ – b → c ≤ d **e**") == '"a" - b -> c <= d e'
    for label in list(C.LIST_LABELS.values()) + list(C.METHODS.values()):
        assert "?" not in PDF.latin1(label)


def _locked(fig):
    axes = [v for k, v in fig.to_plotly_json()["layout"].items() if k.startswith(("xaxis", "yaxis"))]
    assert axes and all(axis.get("fixedrange") for axis in axes)


def test_hauptbild_balken_in_der_festen_folge_und_punkte_dazu():
    a = ev.analyse(ev.Settings())
    order = ST.display_order(a.p, ev.net(C.BOTH).keys)
    fig = V.build_main(a.p, a.counts, order, a.settings.n, ST.noise_band(a.settings.n, a.z), 3)
    bars = next(t for t in fig.data if t.type == "bar")
    assert list(bars.y) == sorted(bars.y, reverse=True) and len(bars.y) == 78
    assert sum(bars.y) == pytest.approx(7800, abs=0.2)
    dots = next(t for t in fig.data if t.name == "gezogen")
    assert list(dots.y) == list(a.counts[order]) and sum(dots.y) == 7800
    band = next(t for t in fig.data if "punktweise" in (t.name or ""))
    assert (min(band.y), max(band.y)) == ST.noise_band(7800, 78)
    _locked(fig)


def test_netz_zeigt_zwoelf_pfeile_und_markiert_verbote():
    events = I.make_events(True)
    state = 0                                   # alle Pfeile von der kleineren zur größeren Nummer
    fig = V.build_network(state, events, next_event=0, changed_mask=0b1)
    assert len(fig.layout.annotations) == 12
    colors = list(fig.data[0].marker.color)
    assert colors[0] == C.COLOR_SOURCE and colors[8] == C.COLOR_SINK and colors[4] == C.COLOR_NODE
    # Pfeil der Straße 0 zeigt von Kreuzung 0 nach Kreuzung 1 (nach rechts)
    first = fig.layout.annotations[0]
    assert first.x > first.ax and first.y == first.ay and first.arrowwidth == 4
    _locked(fig)


def test_weitere_abbildungen():
    nt = ev.net(C.BOTH)
    p1 = ev.distribution(C.BOTH, ev.RuleSpec(C.FORWARD, "zeile")).p
    p2 = ev.distribution(C.BOTH, ev.RuleSpec(C.FORWARD, "spalte")).p
    two = V.build_two_rules(p1, p2, ST.display_order(p1, nt.keys), "a", "b")
    assert len(two.data) == 2 and list(two.data[0].y) == sorted(two.data[0].y, reverse=True)
    hist = V.build_histogram(ev.F.list_tv_values(), [("a", 0.1, "red", "solid")])
    assert sum(hist.data[0].y) == 3000
    groups = V.build_groups(p1, nt.groups, ev.group_order(C.BOTH), 2)
    assert sum(len(t.y) for t in groups.data) == 78 and len(groups.data) == 9
    assert np.isclose(sum(sum(t.y) for t in groups.data), 78, atol=0.01)
    for fig in (two, hist, groups):
        _locked(fig)


def test_wuerfeltabelle_zeigt_pfeile_und_zeiger():
    a = ev.table_run(C.BOTH, ev.RuleSpec(C.FORWARD, "zeile"), 1, 1)
    b = ev.table_run(C.BOTH, ev.RuleSpec(C.BACKWARD, "zeile"), 1, 1)
    rows = ev.table_rows(a, b, 1, 0)
    assert len(rows) == 12 and all("①②" in row["Wurf 1"] for row in rows)
    assert rows[0]["Wurf 1"][0] in "→←" and rows[1]["Wurf 1"][0] in "↓↑"
    assert [ev.street_arrow(0, 0), ev.street_arrow(0, 1), ev.street_arrow(1, 0), ev.street_arrow(1, 1)] == ["→", "←", "↓", "↑"]
    last = ev.table_rows(a, b, 1, max(a.n_resamplings, b.n_resamplings))
    assert sum("①" in cell for row in last for cell in row.values()) == 12
    assert "Lösung** nach" in ev.step_text(ev.net(C.BOTH).events, a, a.n_resamplings)
