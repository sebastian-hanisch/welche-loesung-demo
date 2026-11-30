"""Jede Aussage eines Verdikts über das Reglerraster: passt der Text zu den berechneten Größen, fehlt kein Fall?"""

import math

import numpy as np
import pytest

import wlo_constants as C
import wlo_evaluation as ev
import wlo_stats as ST
from wlo_rng import SplitMix64

SPECS = [ev.RuleSpec(C.RANDOM), ev.RuleSpec(C.REJECTION)] + [
    ev.RuleSpec(method, name, seed)
    for method in C.LIST_METHODS
    for name, seed in (("zeile", 1), ("spalte", 1), ("senken", 1), ("senken_spalte", 1), ("aussen", 1), ("gemischt", 1), ("gemischt", 7),
                       ("gemischt", 100005))
]
RULES = [s for s in SPECS if s.method != C.REJECTION]


def _case(a: ev.Analysis) -> int:
    """Die Fälle aus den berechneten Größen, unabhängig von den Texten bestimmt."""
    if a.fair and not a.rejected:
        return 1 if a.settings.method == C.REJECTION else 2
    if a.fair:
        return 3
    if a.rejected:
        return 4
    return 5 if a.settings.n < a.needed else 6


MARKS = {1: "Fair nach Konstruktion", 2: "Kein Unterschied", 3: "Fehlalarm", 4: "Mit diesen", 5: "hier nicht nachgewiesen",
         6: "in diesem Lauf nicht nachgewiesen"}


def check(settings):
    a = ev.analyse(settings)
    kind, text = ev.verdict_experiment1(a)
    case = _case(a)
    assert [k for k, mark in MARKS.items() if mark in text] == [case], (settings, case, text)
    assert kind == {1: "success", 2: "success", 3: "info", 4: "warning", 5: "warning", 6: "warning"}[case]
    assert a.fair == (np.abs(a.p * a.z - 1).max() < 1e-9)
    assert a.rejected == (a.p_value < 0.01)
    assert a.counts.sum() == settings.n and len(a.counts) == a.z == (352 if settings.bed == C.EXIT_ONLY else 78)
    if settings.bed == C.EXIT_ONLY or settings.method == C.REJECTION:
        assert a.fair and a.tv < 1e-9 and math.isinf(a.needed)
    else:
        assert not a.fair and a.tv > 0.06
        assert (settings.n >= a.needed) == (a.power >= 0.8 - 1e-6)
    if "mit gemeinsamer Straße nicht zugleich eintreten" in text:
        assert a.extremal
    plain = text.replace("\u00a0", " ")
    assert "etwa 100 %" not in plain and "etwa 0 %" not in plain
    if case == 5:      # die genannte nötige Zahl liegt über der gewählten, und die Trefferchance liest sich nicht als erreicht
        shown = int(plain.split("braucht der Test etwa ")[1].split(" Ziehungen")[0].replace(" ", ""))
        assert shown > settings.n and "sie etwa 80 %" not in plain, (settings, text)
    cost = ev.question_cost(a)[1]
    random_fair = ST.is_fair(ev.distribution(settings.bed, ev.RuleSpec(C.RANDOM)).p)
    resampling_fair = random_fair if settings.method == C.REJECTION else a.fair
    assert cost.startswith("**Hier ist auch das Neuziehen exakt fair") == resampling_fair
    assert ("ist hier aber nicht fair" in cost) == (not resampling_fair)
    trap = ev.verdict_trap(a)[1]
    assert ("innerhalb der 97,5-%-Grenze" in trap) == (a.sample_tv <= a.fair_q975)
    assert ("größer als bei fairer Ziehung" in trap) == (a.sample_tv > a.fair_q975)
    for question in (ev.question_fair(a), ev.question_enough(a), ev.question_cost(a)):
        assert question[0] in ("success", "info", "warning") and question[1]
    assert ev.question_fair(a)[1].startswith("**Ja") == a.fair
    assert ev.question_enough(a)[1].startswith("**Nein") == (not a.fair and settings.n < a.needed)
    cost_factor = ev.rejection_bits(settings.bed) / (a.bits if settings.method != C.REJECTION else 1)
    assert cost_factor > 5 or settings.method == C.REJECTION
    return case


@pytest.mark.parametrize("bed", list(C.CONDITIONS))
def test_alle_regeln_und_ziehungszahlen(bed):
    seen = set()
    for spec in SPECS:
        for n in C.N_OPTIONS:
            seen.add(check(ev.Settings(bed=bed, method=spec.method, list_name=spec.list_name, list_seed=spec.list_seed, n=n, seed=1)))
    assert seen <= set(MARKS)


def test_zufaellige_reglerstellungen_mit_vielen_zufalls_seeds():
    rng = SplitMix64(99)
    seen = set()
    for _ in range(250):
        spec = SPECS[rng.below(len(SPECS))]
        bed = (C.BOTH, C.EXIT_ONLY)[rng.below(2)]
        settings = ev.Settings(bed=bed, method=spec.method, list_name=spec.list_name, list_seed=spec.list_seed,
                               n=C.N_OPTIONS[rng.below(3)], seed=rng.below(C.SEED_MAX + 1))
        seen.add(check(settings))
    assert {1, 2, 4, 5} <= seen          # die häufigen Fälle kommen im Raster wirklich vor


def test_experiment_2_ueber_alle_regelpaare():
    seen = set()
    for bed in C.CONDITIONS:
        for s1 in RULES:
            for s2 in RULES:
                p1, p2 = ev.distribution(bed, s1).p, ev.distribution(bed, s2).p
                kind, text = ev.verdict_experiment2(bed, s1, s2, p1, p2)
                assert kind != "error", (bed, s1, s2)
                same = np.abs(p1 - p2).max() * len(p1) <= 1e-9
                if bed == C.EXIT_ONLY:
                    assert same and "ändert die Regel nichts" in text
                    seen.add("ausfahrt")
                elif same:
                    if s1.canonical() == s2.canonical():
                        assert "Beide Male dieselbe Regel" in text
                        seen.add("selbe")
                    else:
                        assert "dieselbe Verteilung" in text
                        seen.add("gleich")
                elif abs(ST.tv(p1) - ST.tv(p2)) <= 1e-9:
                    assert "Gleich weit von fair" in text
                    top1, top2 = (set(np.flatnonzero(p >= p.max() - 1e-11)) for p in (p1, p2))
                    assert ("häufigsten Lösungen sind nicht dieselben" in text) == (top1 != top2)
                    seen.add("abstand")
                else:
                    assert "Regel 1 liegt bei" in text
                    seen.add("sonst")
        random_p = ev.distribution(bed, ev.RuleSpec(C.RANDOM)).p
        random_tv = ST.tv(random_p)
        for s in RULES:
            p = ev.distribution(bed, s).p
            t = ST.tv(p)
            note = ev.list_note(bed, p, random_p)
            assert note.startswith("So weit") == (abs(t - random_tv) <= 1e-9)
            assert note.startswith("Im Abstand fairer") == (t < random_tv - 1e-9)
            assert note.startswith("Im Abstand schiefer") == (t > random_tv + 1e-9)
            assert ("seltenste Lösung kommt aber seltener" in note) == (t < random_tv - 1e-9 and p.min() * len(p) < random_p.min() * len(p) - 1e-9)
    assert seen == {"ausfahrt", "selbe", "gleich", "abstand", "sonst"}


@pytest.mark.parametrize("bed", list(C.CONDITIONS))
def test_hinweis_zur_gierigen_regel_passt_zu_den_gerechneten_werten(bed):
    text = ev.greedy_caption(bed)
    key = "nur_ausfahrt" if bed == C.EXIT_ONLY else "beide"
    values = np.array(ev.F.data()["strassenfolgen"][key]["tv_je_folge"])
    fixed = [ev.F.data()["gierig"][key][k]["tv"] for k in ("strassen_der_reihe_nach", "strassen_rueckwaerts")]
    street = ev.F.data()["gierig"][key]["zufaellige_strasse"]["tv"]
    random_tv = ST.tv(ev.distribution(bed, ev.RuleSpec(C.RANDOM)).p)
    assert f"zwischen {ev.de(values.min())} und {ev.de(values.max())}" in text
    if bed == C.EXIT_ONLY:       # das Neuziehen ist fair: keine gierige Variante darf als fairer erscheinen
        assert random_tv < 1e-9 < min(values.min(), street, *fixed)
        assert "Das Neuziehen ist hier exakt fair" in text and "kleiner" not in text
    else:
        assert (values > random_tv).all() and "In allen 3 000 festen Folgen" in text.replace("\u00a0", " ")
        assert street < random_tv and f"({ev.de(street)}) ist ihr Abstand kleiner" in text


def test_experiment_3_ueber_tabellen_und_regeln():
    seen = set()
    pairs = [(ev.RuleSpec(C.FORWARD, "zeile"), ev.RuleSpec(C.BACKWARD, "zeile")), (ev.RuleSpec(C.RANDOM), ev.RuleSpec(C.FORWARD, "aussen")),
             (ev.RuleSpec(C.RANDOM), ev.RuleSpec(C.RANDOM, "spalte")), (ev.RuleSpec(C.FORWARD, "senken"), ev.RuleSpec(C.FORWARD, "gemischt", 7))]
    for bed in C.CONDITIONS:
        for s1, s2 in pairs:
            for table in range(1, 80):
                a, b = ev.table_run(bed, s1, table, 1), ev.table_run(bed, s2, table, 1)
                kind, text = ev.verdict_experiment3(bed, s1, s2, a, b)
                assert kind != "error", (bed, s1, s2, table)
                if a.n_resamplings == 0:
                    assert b.n_resamplings == 0 and "schon eine Lösung" in text
                    seen.add("start")
                elif s1.canonical() == s2.canonical():
                    assert a == b and "Zweimal dieselbe Regel" in text
                    seen.add("selbe")
                elif bed == C.EXIT_ONLY:
                    assert (a.result, a.resampled) == (b.result, b.resampled) and "Das muss so sein" in text
                    seen.add("ausfahrt")
                else:
                    assert ("andere Lösung" in text) == (a.result != b.result)
                    assert ("dieselbe Lösung" in text) == (a.result == b.result)
                    seen.add("verschieden" if a.result != b.result else "gleich")
    assert {"selbe", "ausfahrt", "verschieden", "gleich"} <= seen


def test_experiment_3_fall_startwurf_ist_loesung_kommt_vor():
    solutions = {int(s) for s in ev.net(C.BOTH).sol}
    table = next(t for t in range(1, 1000) if ev.TB.Table(t).word(0) in solutions)
    a = ev.table_run(C.BOTH, ev.RuleSpec(C.FORWARD, "zeile"), table, 1)
    assert a.n_resamplings == 0 and "schon eine Lösung" in ev.verdict_experiment3(C.BOTH, ev.RuleSpec(C.FORWARD), ev.RuleSpec(C.RANDOM), a, a)[1]


def test_experiment_4_klasse_passt_zur_verteilung():
    seen = set()
    for bed in C.CONDITIONS:
        for spec in SPECS + [ev.RuleSpec(C.FORWARD, "gemischt", s) for s in range(20, 32)]:
            p = ev.distribution(bed, spec).p
            kind = ev.symmetry_class(bed, p)
            text = ev.verdict_experiment4(bed, p)[1]
            seen.add(kind)
            z = len(p)
            groups = ev.net(bed).groups
            flat = np.ptp(p) * z <= 1e-9
            within = all(np.ptp(p[groups == g]) * z <= 1e-9 for g in range(int(groups.max()) + 1))
            assert (kind == "flach") == flat
            if not flat:
                assert (kind == "gruppen") == within, (bed, spec)
            if bed == C.EXIT_ONLY or spec.method == C.REJECTION:
                assert kind == "flach" and "Alle Lösungen gleich häufig" in text
            elif spec.method == C.RANDOM:
                assert kind == "gruppen" and "Unterschiede liegen zwischen den Gruppen" in text
            elif spec.list_name in ("senken", "senken_spalte"):          # rückwärts kommen die Quellen zuerst: Text nur aus p
                assert kind == "blockartig" and "beim Umdrehen aller Pfeile nicht" in text
                assert "Senken" not in text and "alle Kreuzungen gleich" not in text
            else:
                assert kind == "geteilt" and "teilt Gruppen auf" in text
    assert seen == {"flach", "gruppen", "blockartig", "geteilt"}


def test_gruppenfolge_ist_fuer_alle_regeln_dieselbe_und_nach_dem_zufallsmittel():
    order = ev.group_order(C.BOTH)
    p = ev.distribution(C.BOTH, ev.RuleSpec(C.RANDOM)).p
    groups = ev.net(C.BOTH).groups
    means = [p[groups == g].mean() for g in order]
    assert sorted(order) == list(range(9)) and all(a >= b - 1e-11 for a, b in zip(means, means[1:]))
    assert sorted(ev.group_order(C.EXIT_ONLY)) == list(range(50))
