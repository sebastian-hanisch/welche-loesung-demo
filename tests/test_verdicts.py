"""Jedes Verdikt an von Hand gesetzten Eingaben: jeder Zweig, jede Zahl im Text."""

import dataclasses
import math

import numpy as np
import pytest

import wlo_constants as C
import wlo_evaluation as ev
import wlo_table as TB


def _analysis(**changes):
    base = ev.Analysis(
        settings=ev.Settings(bed=C.BOTH, method=C.RANDOM, n=780), z=78, extremal=False, p=np.full(78, 1 / 78), counts=np.full(78, 10),
        tv=0.0962, max_ratio=1.819, min_ratio=0.695, fair=False, bits=31.2, resamplings=8.25, sample_bits=31.0, statistic=100.0,
        p_value=0.04, rejected=False, needed=844.3, power=0.76, false_alarm=0.0104, sample_tv=0.15, fair_sample_tv=0.1243,
        fair_q975=0.146)
    settings = {k: changes.pop(k) for k in ("method", "n", "bed") if k in changes}
    return dataclasses.replace(base, settings=dataclasses.replace(base.settings, **settings), **changes)


def test_verdikt_1_verwerfen_ohne_alarm():
    kind, text = ev.verdict_experiment1(_analysis(method=C.REJECTION, fair=True, rejected=False))
    assert kind == "success" and text == "**Fair nach Konstruktion.** Was zackt, ist Rauschen."


def test_verdikt_2_neuziehen_berechnet_fair():
    kind, text = ev.verdict_experiment1(_analysis(bed=C.EXIT_ONLY, fair=True, extremal=True, z=352))
    assert kind == "success" and "Jede der 352 Lösungen" in text and "mit gemeinsamer Straße nicht zugleich eintreten" in text
    # ohne „extremal“ steht der Klammersatz nicht da
    assert "gemeinsamer Straße" not in ev.verdict_experiment1(_analysis(fair=True, extremal=False))[1]


def test_verdikt_3_fehlalarm_geht_vor_fuer_jedes_verfahren():
    for method in (C.RANDOM, C.FORWARD, C.REJECTION):
        kind, text = ev.verdict_experiment1(_analysis(method=method, fair=True, rejected=True, z=352, n=200, false_alarm=0.0139))
        assert kind == "info" and "Fehlalarm" in text and "352 Lösungen und 200 Ziehungen" in text and "1,4 von 100" in text


def test_verdikt_4_schief_und_test_schlaegt_an():
    kind, text = ev.verdict_experiment1(_analysis(rejected=True, n=7800, power=0.99999))
    assert kind == "warning" and "Abstand 0,096" in text and "7 800" in text and "über 99,9 %" in text
    assert "etwa 9 %" in ev.verdict_experiment1(_analysis(rejected=True, n=200, power=0.087))[1]


def test_verdikt_5_zu_wenige_ziehungen():
    kind, text = ev.verdict_experiment1(_analysis(n=780, needed=844.3, power=0.76))
    assert kind == "warning" and "hier nicht nachgewiesen" in text and "etwa 840 Ziehungen" in text and "etwa 76 %" in text
    assert "Nicht nachgewiesen heißt nicht fair." in text


def test_verdikt_6_grenze_ist_die_noetige_zahl():
    at_limit = ev.verdict_experiment1(_analysis(n=2000, needed=2000.0, power=0.8))[1]
    assert "in diesem Lauf nicht nachgewiesen" in at_limit and "etwa 20 % ohne Nachweis" in at_limit
    below = ev.verdict_experiment1(_analysis(n=2000, needed=2000.5, power=0.7999))[1]
    assert "in diesem Lauf" not in below and "Für 80 %" in below
    far = ev.verdict_experiment1(_analysis(n=20000, needed=844.3, power=0.9999999))[1]
    assert "über 99,9 %" in far and "weniger als 0,1 % ohne Nachweis" in far and "20 % ohne" not in far


def test_verdikt_7_keine_loesung():
    kind, text = ev.verdict_no_solution()
    assert kind == "error" and "Das Neuziehen liefe endlos" in text


def test_falle_beide_seiten_der_grenze_inklusive():
    kind, text = ev.verdict_trap(_analysis(sample_tv=0.146, fair_q975=0.146))
    assert kind == "info" and "beobachtet 0,146" in text and "im Mittel 0,124" in text and "innerhalb der 97,5-%-Grenze" in text
    above = ev.verdict_trap(_analysis(sample_tv=0.1461, fair_q975=0.146))[1]
    assert "größer als bei fairer Ziehung üblich" in above and "Maßgeblich für das Urteil bleibt der Test." in above


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------


FLAT = np.full(4, 0.25)
SKEW = np.array([0.4, 0.3, 0.2, 0.1])
MIRROR = SKEW[::-1]
OTHER = np.array([0.31, 0.27, 0.22, 0.20])
ROW, COLUMN = ev.RuleSpec(C.FORWARD, "zeile"), ev.RuleSpec(C.FORWARD, "spalte")


def test_exp2_nur_ausfahrt_geht_vor():
    assert ev.verdict_experiment2(C.EXIT_ONLY, ROW, ROW, FLAT, FLAT) == ("success", "**Hier ändert die Regel nichts:** beide Regeln, dieselbe Verteilung.")
    assert ev.verdict_experiment2(C.EXIT_ONLY, ROW, COLUMN, FLAT, SKEW)[0] == "error"


def test_exp2_gleiche_verteilung():
    assert ev.verdict_experiment2(C.BOTH, ROW, ev.RuleSpec(C.FORWARD, "zeile", 99), SKEW, SKEW)[1] == "**Beide Male dieselbe Regel.**"
    text = ev.verdict_experiment2(C.BOTH, ROW, COLUMN, SKEW, SKEW)[1]
    assert "Zwei verschiedene Listen, dieselbe Verteilung" in text
    assert "Zwei verschiedene Regeln" in ev.verdict_experiment2(C.BOTH, ev.RuleSpec(C.RANDOM), COLUMN, SKEW, SKEW)[1]


def test_exp2_gleicher_abstand_andere_verteilung():
    kind, text = ev.verdict_experiment2(C.BOTH, ROW, COLUMN, SKEW, MIRROR)
    assert kind == "warning" and "Gleich weit von fair (0,2000)" in text and "häufigsten Lösungen sind nicht dieselben" in text
    same_top = np.array([0.4, 0.2, 0.3, 0.1])
    assert "häufigsten" not in ev.verdict_experiment2(C.BOTH, ROW, COLUMN, SKEW, same_top)[1]


def test_exp2_sonst_beide_abstaende():
    assert ev.verdict_experiment2(C.BOTH, ROW, COLUMN, SKEW, OTHER)[1].startswith("**Regel 1 liegt bei 0,2000, Regel 2 bei 0,0800**")


def test_exp2_zusatzzeile_drei_faelle_und_schwelle():
    nearly = np.array([0.35, 0.25, 0.25, 0.15])                       # Abstand 0,1
    assert ev.list_note(C.BOTH, nearly, nearly[::-1] + np.array([-5e-10, 0, 0, 5e-10])) == "So weit von fair wie die zufällige Wahl."
    assert ev.list_note(C.BOTH, SKEW, nearly).startswith("Im Abstand schiefer als die zufällige Wahl (0,2000 > 0,1000)")
    fairer = ev.list_note(C.BOTH, nearly, SKEW)
    assert fairer.startswith("Im Abstand fairer als die zufällige Wahl (0,1000 < 0,2000;") and "von den gemischten Listen" in fairer
    assert "seltener" not in fairer                                   # seltenste Lösung 0,6 gegen 0,4: kommt öfter
    assert ev.list_note(C.EXIT_ONLY, FLAT, FLAT) == "So weit von fair wie die zufällige Wahl."


def test_exp2_im_abstand_fairer_aber_seltenste_loesung_seltener():
    rule = np.array([0.30, 0.30, 0.30, 0.10])                         # Abstand 0,15, seltenste 0,4-mal fair
    other = np.array([0.40, 0.40, 0.12, 0.08])                        # Abstand 0,30, seltenste 0,32-mal fair
    assert "seltener" not in ev.list_note(C.BOTH, rule, other)
    worse = np.array([0.40, 0.30, 0.18, 0.12])                        # Abstand 0,20, seltenste 0,48-mal fair
    note = ev.list_note(C.BOTH, rule, worse)
    assert note.startswith("Im Abstand fairer") and "seltenste Lösung kommt aber seltener (0,400- gegen 0,480-mal fair)" in note


def test_exp2_listen_seed_7_ist_nur_im_abstand_fairer():
    random_p = ev.distribution(C.BOTH, ev.RuleSpec(C.RANDOM)).p
    note = ev.list_note(C.BOTH, ev.distribution(C.BOTH, ev.RuleSpec(C.FORWARD, "gemischt", 7)).p, random_p)
    assert note.startswith("Im Abstand fairer") and "(0,512- gegen 0,695-mal fair)" in note
    outside = ev.list_note(C.BOTH, ev.distribution(C.BOTH, ev.RuleSpec(C.FORWARD, "aussen")).p, random_p)
    assert outside.startswith("Im Abstand fairer") and "aber seltener" not in outside


def test_exp2_groesstes_verhaeltnis():
    assert ev.largest_ratio(SKEW, MIRROR) == 4.0


# --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------------


def _run(result, resampled, steps=None):
    chain = [TB.Step(0, (0,) * 12, (j,), j) for j in resampled]
    return TB.Run(tuple(chain + [TB.Step(result, (0,) * 12, (), None)]))


def test_exp3_alle_faelle_in_ihrem_vorrang():
    fresh = _run(7, ())
    assert "schon eine Lösung" in ev.verdict_experiment3(C.BOTH, ROW, ROW, fresh, fresh)[1]
    a, b, c = _run(5, (1, 2)), _run(5, (2, 1)), _run(6, (3,))
    assert "Zweimal dieselbe Regel" in ev.verdict_experiment3(C.BOTH, ROW, ev.RuleSpec(C.FORWARD, "zeile", 5), a, a)[1]
    assert "Das muss so sein" in ev.verdict_experiment3(C.EXIT_ONLY, ROW, COLUMN, a, b)[1]
    assert ev.verdict_experiment3(C.EXIT_ONLY, ROW, COLUMN, a, c)[0] == "error"
    assert ev.verdict_experiment3(C.EXIT_ONLY, ROW, COLUMN, a, _run(5, (1, 3)))[0] == "error"      # gleiche Lösung, andere Neuziehungen
    assert ev.verdict_experiment3(C.BOTH, ROW, COLUMN, a, c) == ("warning", "**Gleiche Würfel, andere Lösung.**")
    assert "Das sagt nichts über die Verteilung" in ev.verdict_experiment3(C.BOTH, ROW, COLUMN, a, b)[1]


def test_regel_ohne_liste_vergisst_listenname_und_seed():
    assert ev.RuleSpec(C.RANDOM, "spalte", 9).canonical() == ev.RuleSpec(C.RANDOM)
    assert ev.RuleSpec(C.FORWARD, "spalte", 9).canonical() == ev.RuleSpec(C.FORWARD, "spalte")
    assert ev.RuleSpec(C.FORWARD, "gemischt", 9).canonical() == ev.RuleSpec(C.FORWARD, "gemischt", 9)
    assert ev.rule_label(ev.RuleSpec(C.BACKWARD, "gemischt", 9)) == "Liste rückwärts: gemischt (Listen-Seed 9)"


# --- Kernfragen ------------------------------------------------------------------------------------------------------------------------------


def test_kernfrage_fair():
    assert ev.question_fair(_analysis(fair=True))[0] == "success"
    kind, text = ev.question_fair(_analysis())
    assert kind == "warning" and "0,096" in text and "1,82-mal" in text and "0,69-mal" in text


def test_kernfrage_liste():
    assert ev.question_list(C.EXIT_ONLY)[0] == "success"
    assert ev.question_list(C.BOTH)[0] == "warning"


def test_kernfrage_ziehungen_grenze_inklusive():
    assert "nichts zu sehen" in ev.question_enough(_analysis(fair=True, needed=math.inf))[1]
    kind, text = ev.question_enough(_analysis(n=2000, needed=2000.0, power=0.8))
    assert kind == "success" and "alle Lösungen kennt" in text
    kind, text = ev.question_enough(_analysis(n=780))
    assert kind == "warning" and "etwa 840" in text


def test_kernfrage_kosten():
    text = ev.question_cost(_analysis(bits=31.2))[1]
    assert "630,2" in text and "31,2" in text and "Faktor 20" in text and "mit der gewählten Regel" in text
    assert "ist hier aber nicht fair" in text and "weder das Prüfen noch der Zufall für die Auswahl" in text
    rejected = ev.question_cost(_analysis(method=C.REJECTION, bits=630.2, fair=True))[1]
    assert "mit zufälliger Wahl" in rejected and "ist hier aber nicht fair" in rejected      # Verwerfen fair, das Neuziehen nicht


@pytest.mark.parametrize("method", [C.RANDOM, C.FORWARD, C.REJECTION])
def test_kernfrage_kosten_nennt_das_faire_neuziehen_bei_nur_ausfahrt(method):
    text = ev.question_cost(ev.analyse(ev.Settings(bed=C.EXIT_ONLY, method=method, n=200)))[1]
    assert text.startswith("**Hier ist auch das Neuziehen exakt fair.**") and "nicht fair" not in text
    assert "23,3" in text and "alles neu würfeln 139,6" in text and "Faktor 6" in text


# --- Rundung: kein Text darf der gewählten Ziehungszahl oder der Grenze widersprechen -----------------------------------------------------


def test_noetige_zahl_knapp_ueber_der_gewaehlten():
    a = ev.analyse(ev.Settings(bed=C.BOTH, method=C.BACKWARD, list_name="gemischt", list_seed=32, n=780, seed=2))
    assert 780 < a.needed < 785 and not a.rejected and a.power < 0.8
    verdict = ev.verdict_experiment1(a)[1].replace("\u00a0", " ")
    assert "etwa 790 Ziehungen; bei 780 ist sie knapp unter 80 %" in verdict
    assert "etwa 790 Ziehungen, nicht 780" in ev.question_enough(a)[1]


def test_trefferchance_knapp_unter_eins_wird_nicht_hundert_prozent():
    a = ev.analyse(ev.Settings(bed=C.BOTH, method=C.FORWARD, list_name="senken", n=780, seed=204))
    assert 0.995 < a.power <= 0.999 and not a.rejected
    verdict = ev.verdict_experiment1(a)[1].replace("\u00a0", " ")
    assert "ist über 99 %; dieser Lauf gehört zu den übrigen weniger als 1 % ohne Nachweis" in verdict
    assert "100 %" not in verdict and "etwa 0 %" not in verdict


def test_gerundete_noetige_zahl_liegt_auf_derselben_seite_wie_die_ungerundete():
    for n in C.N_OPTIONS:
        for needed in np.linspace(0.9 * n, 1.1 * n, 4001):
            shown = ev.rounded_draws(float(needed), n)
            assert (shown > n) == (needed > n) or (needed <= n and shown <= n), (n, needed, shown)


def test_texte_der_trefferchance_ueber_den_ganzen_bereich():
    for power in np.linspace(0.01, 1.0, 99001):
        text, miss = ev.power_text(float(power)), ev.miss_text(float(power))
        assert text.replace("\u00a0", " ") not in ("etwa 100 %", "etwa 0 %") and miss.replace("\u00a0", " ") not in ("etwa 100 %", "etwa 0 %")
        if power < 0.8:
            assert text.replace("\u00a0", " ") != "etwa 80 %", power


def test_zahlen_auf_deutsch_und_rundung():
    assert ev.de(0.12345) == "0,123" and ev.thousands(40320) == "40 320" and ev.percent(0.619) == "62 %"
    assert [ev.rounded_draws(x) for x in (257.2, 844.3, 1809.4, 7.4)] == [260, 840, 1800, 7]
    assert [ev.rounded_draws(782.8, n) for n in (200, 780, 2000)] == [780, 790, 780]
    assert ev.p_text(0.00001) == "unter 0,0001" and ev.p_text(0.5) == "0,5000"
    assert ev.fraction_text(7 / 36) == "7/36"
