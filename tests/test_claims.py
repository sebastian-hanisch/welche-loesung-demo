"""Jede Zahl der README: hier aus Rechnung oder eingefrorener Datei gebildet und im Wortlaut der README wiedergefunden.

`present(...)` baut die Zeichenfolge aus den berechneten Werten; steht sie nicht in der README, stimmt README oder Rechnung nicht mehr."""

import math
from pathlib import Path

import numpy as np
import pytest

import wlo_constants as C
import wlo_evaluation as ev
import wlo_frozen as F
import wlo_instance as I
import wlo_stats as ST
import wlo_symmetry as SY

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace(" ", " ")
DATA = F.data()


def present(*snippets):
    for snippet in snippets:
        assert snippet.replace(" ", " ") in README, snippet


def de(x, digits=3):
    return ev.de(x, digits)


def num(n):
    return ev.thousands(n).replace(" ", " ")


def dist(name=None, backward=False, bed=C.BOTH, seed=1):
    spec = ev.RuleSpec(C.RANDOM) if name is None else ev.RuleSpec(C.BACKWARD if backward else C.FORWARD, name, seed)
    return ev.distribution(bed, spec)


RANDOM_TV = ST.tv(dist().p)


def test_kernaussage_und_spannen():
    first, second, third = F.list_samples()
    present(f"zwischen {de(first['min'])} und {de(first['max'])} (Median {de(first['median'])}), die zufällige Wahl liegt bei {de(RANDOM_TV)}",
            f"waren {first['fairer_als_zufaellig']}, {second['fairer_als_zufaellig']} und {third['fairer_als_zufaellig']} Listen im "
            "Abstand fairer",
            f"Listen von {de(DATA['suche']['fairste']['tv'])} bis {de(DATA['suche']['schiefste']['tv'])}")
    assert all(s["fairer_als_zufaellig"] < 30 for s in F.list_samples())          # weniger als 1 von 100
    for label, s in zip(("erste", "zweite", "dritte"), F.list_samples()):
        present(f"| {label} | {de(s['min'])} / {de(s['median'])} / {de(s['max'])} | {s['fairer_als_zufaellig']} |")
    assert de(DATA["listen"]["tv_zufaellige_wahl"]) == de(RANDOM_TV)


def test_extremaler_fall():
    nt = ev.net(C.EXIT_ONLY)
    for spec in (ev.RuleSpec(C.RANDOM), ev.RuleSpec(C.FORWARD, "zeile"), ev.RuleSpec(C.BACKWARD, "zeile"), ev.RuleSpec(C.FORWARD, "spalte"),
                 ev.RuleSpec(C.FORWARD, "aussen"), ev.RuleSpec(C.BACKWARD, "aussen"), ev.RuleSpec(C.FORWARD, "gemischt", 1)):
        d = ev.distribution(C.EXIT_ONLY, spec)
        assert ST.is_fair(d.p) and de(d.resamplings) == "4,548" and de(d.bits, 2) == "23,27"
    assert (nt.z, ev.net(C.BOTH).z) == (352, 78) and nt.extremal and not ev.net(C.BOTH).extremal
    assert 1601 / 352 == pytest.approx(dist(bed=C.EXIT_ONLY).resamplings, rel=1e-11)
    present("(352 Lösungen)", "4,548 neu gewürfelte Ereignisse", "(= 1601/352", "23,27 gezogene Richtungen", "24 abhängige Paare",
            "9 bzw. 18 Ereignisse, 352 bzw. 78 Lösungen")


@pytest.mark.parametrize("label,name,backward", [
    ("zufällige Wahl", None, False),
    ("Zeile für Zeile, vorwärts (ebenso rückwärts und Spalte für Spalte)", "zeile", False),
    ("erst alle Senken, dann alle Quellen", "senken", False),
    ("von außen nach innen (ausgesucht), vorwärts", "aussen", False),
    ("dieselbe rückwärts (von innen nach außen)", "aussen", True),
])
def test_regeltabelle(label, name, backward):
    d = dist(name, backward)
    present(f"| {label} | {de(ST.tv(d.p))} | {de(ST.max_ratio(d.p))} | {de(ST.min_ratio(d.p))} | {de(d.bits, 2)} | "
            f"{round(ST.needed_draws(d.p))} |")


def test_regeltabelle_tauschsuche_und_verwerfen():
    for key, label in (("fairste", "fairste Liste der Tauschsuche"), ("schiefste", "schiefste Liste der Tauschsuche")):
        s = DATA["suche"][key]
        present(f"| {label} | {de(s['tv'])} | {de(s['max_ratio'])} | {de(s['min_ratio'])} | – | {round(s['noetige_ziehungen'])} |")
    present(f"| alles neu würfeln | 0 | 1 | 1 | {de(ev.rejection_bits(C.BOTH), 1)} | – |")


def test_ebenso_rueckwaerts_und_spalte():
    row = dist("zeile").p
    for other in (dist("zeile", True).p, dist("spalte").p):
        assert (ST.tv(other), ST.max_ratio(other), ST.min_ratio(other)) == pytest.approx(
            (ST.tv(row), ST.max_ratio(row), ST.min_ratio(row)), abs=1e-10)
        assert np.abs(other - row).max() * 78 > 0.1
        assert ST.needed_draws(other) == pytest.approx(ST.needed_draws(row))


def test_nicht_in_jedem_mass_fairer():
    random_p, row, outside = dist().p, dist("zeile").p, dist("aussen").p
    assert ST.max_ratio(random_p) > ST.max_ratio(row)
    assert ST.tv(outside) < ST.tv(random_p) and ST.max_ratio(outside) < ST.max_ratio(random_p)
    assert ST.min_ratio(outside) > ST.min_ratio(random_p) and ST.divergence(outside) < ST.divergence(random_p)
    present(f"kommt {de(ST.max_ratio(random_p))}-mal so oft wie fair, bei „Zeile für Zeile“ {de(ST.max_ratio(row))}-mal",
            f"({de(ST.divergence(outside))} gegen {de(ST.divergence(random_p))})")


def test_kleinerer_abstand_ist_nicht_in_jedem_mass_fairer():
    samples = F.list_samples()
    total = sum(s["fairer_als_zufaellig"] for s in samples)
    rarer, commoner, chi = (sum(s["fairer_davon"][k] for s in samples)
                            for k in ("seltenste_seltener", "haeufigste_haeufiger", "chi_groesser"))
    assert commoner == 0 and 0 < rarer < total
    present(f"bei {rarer} dieser {total} kommt dafür die seltenste Lösung seltener",
            f"Von den {total} gemischten Listen der drei Stichproben mit kleinerem Abstand als die zufällige Wahl haben {rarer} eine "
            f"seltenere seltenste Lösung, {chi} den größeren Chi-Quadrat-Abstand und keine eine häufigere häufigste")
    # das Beispiel der Seite: Listen-Seed 7 liegt im Abstand knapp darunter, die seltenste Lösung kommt deutlich seltener
    seven, random_p = dist("gemischt", seed=7).p, dist().p
    assert ST.tv(seven) < ST.tv(random_p) and ST.min_ratio(seven) < ST.min_ratio(random_p)


def test_feste_strassenfolgen_der_gierigen_regel():
    both, single = DATA["strassenfolgen"]["beide"], DATA["strassenfolgen"]["nur_ausfahrt"]
    present(f"In {num(both['folgen'])} zufällig gezogenen festen Straßenfolgen lag ihr Abstand mit beiden Verboten zwischen "
            f"{de(both['min'])} und {de(both['max'])} (Median {de(both['median'])}), mit nur der Ausfahrt-Bedingung zwischen "
            f"{de(single['min'])} und {de(single['max'])} (Median {de(single['median'])})")
    values = np.array(both["tv_je_folge"])
    largest_list = max(s["max"] for s in F.list_samples())
    assert (values > RANDOM_TV).all() and min(single["tv_je_folge"]) > 0
    present(f"alle {num(len(values))} lagen mit beiden Verboten über der zufälligen Wahl ({de(RANDOM_TV)})",
            f"{num((values <= largest_list).sum())} von ihnen nicht über der schiefsten Liste der Stichproben ({de(largest_list)})")
    assert 0 < (values <= largest_list).sum() < len(values)        # „schiefer als jede Liste“ gilt nicht für jede feste Folge
    caption = ev.greedy_caption(C.BOTH).replace("\u00a0", " ")
    assert "eine von vielen festen Straßenfolgen" in caption
    line = (f"in {num(both['folgen'])} zufällig gezogenen festen Folgen lag sie mit beiden Verboten zwischen {de(both['min'])} und "
            f"{de(both['max'])}, mit nur der Ausfahrt-Bedingung zwischen {de(single['min'])} und {de(single['max'])}")
    assert line in ev.limits_markdown().replace("\u00a0", " ")


def test_lemma_sagt_existenz_und_moser_tardos_die_neuziehungen():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    limits = ev.limits_markdown()
    assert "**Lokalitätslemma** sagt unter seiner Bedingung, **dass es eine Lösung gibt**" in limits
    assert "Moser und Tardos zeigen dazu, wie viele Neuziehungen" in limits
    present("Das Lokalitätslemma sagt unter seiner Bedingung, dass es eine Lösung gibt; die Schranke für die mittlere Zahl der "
            "Neuziehungen stammt von Moser und Tardos")
    assert "Die Zusage stammt hier von Moser und Tardos" in app
    for text in (app, limits, README):
        assert "wie viele Neuziehungen im Mittel **höchstens** nötig sind, nicht welche" not in text
        assert "sagt unter seiner Bedingung nur eine Obergrenze" not in text


def test_zeile_nahe_am_schiefen_rand_und_dieselbe_loesung():
    a, b, c = (s["ueber_017"] for s in F.list_samples())
    present(f"Über 0,17 lagen {a}, {b} und {c} von je 3 000")
    assert ST.tv(dist("zeile").p) > 0.17
    assert (np.array(F.list_tv_values()) > ST.tv(dist("zeile").p)).sum() < 30
    first = F.list_samples()[0]
    present(f"bis zum {de(first['gleiche_loesung_max_durch_min_groesstes'], 2)}-Fachen",
            f"(Median über die 78 Lösungen: {de(first['gleiche_loesung_max_durch_min_median'], 2)})")


def test_listenfamilien():
    families = DATA["familien"]
    for key, label, count in (("ecken_randmitten_mitte", "Ecken, Randmitten, Mitte (von außen nach innen), Senke vor Quelle", "576, alle"),
                              ("randmitten_ecken_mitte", "Randmitten, Ecken, Mitte", "576, alle"),
                              ("mitte_randmitten_ecken", "Mitte, Randmitten, Ecken (von innen nach außen)", "576, alle")):
        f = families[key]
        assert f["zahl"] == 576
        present(f"| {label} | {count} | {de(f['min'])} / {de(f['median'])} / {de(f['max'])} | {f['fairer_als_zufaellig']} |")
    f = families["mitte_zuletzt"]
    assert f["zahl"] == 40320 == math.factorial(8)
    present(f"| 40 320, alle | {de(f['min'])} / {de(f['median'])} / {de(f['max'])} | {num(f['fairer_als_zufaellig'])} "
            f"({de(100 * f['fairer_als_zufaellig'] / f['zahl'], 1)} %) |")
    f = families["knotenweise_gemischt"]
    present(f"| 1 000, Stichprobe | {de(f['min'])} / {de(f['median'])} / {de(f['max'])} | {f['fairer_als_zufaellig']} |")
    present(f"liegt der Abstand bei {de(families['mitte_zuletzt_rest_zeilenweise'])}")
    assert families["mitte_zuletzt_rest_zeilenweise"] > RANDOM_TV
    present("100000, 200000 und 300000")


def test_blocklisten():
    b = DATA["familien"]["blocklisten"]
    assert b["groesste_abweichung"] < 1e-12 and b["verschiedene_laeufe"] == [0, 0, 0]
    assert (b["listen"], b["paare"], b["tabellen_je_paar"]) == (200, 3, 10000)
    present("200 gemischte Blocklisten", "drei Listenpaare in je 10 000 Tabellen")
    assert np.abs(dist("senken").p - dist("senken_spalte").p).max() < 1e-12


def test_gestoerte_listen_und_neu_gemischt():
    for key, label in (("zeile", "Zeile für Zeile"), ("senken", "erst alle Senken"), ("aussen", "von außen nach innen"),
                       ("gemischt_1", "gemischt, Listen-Seed 1"), ("gemischt_7", "gemischt, Listen-Seed 7")):
        values = DATA["stoerung"][key]
        present(f"| {label} | " + " | ".join(de(values[e]) for e in ("0.0", "0.1", "0.25", "0.5")) + " |")
    assert all(v < RANDOM_TV for e, v in DATA["stoerung"]["aussen"].items() if e != "1.0")
    assert DATA["stoerung"]["gemischt_7"]["0.25"] < DATA["stoerung"]["gemischt_7"]["0.0"] < RANDOM_TV
    assert DATA["stoerung"]["gemischt_7"]["0.5"] > DATA["stoerung"]["gemischt_7"]["0.25"]          # bei 0,5 steigt er wieder
    present("(geprüft bis ε = 0,25; bei 0,5 steigt er wieder)", "bei den geprüften ε bis 0,5 im Abstand unter der zufälligen Wahl")
    present(f"({de(ST.tv(dist('gemischt', seed=7).p), 4)} gegen {de(RANDOM_TV, 4)})")
    first = F.list_samples()[0]
    a, b = first["je_ziehung_neu_gemischt_haelften"]
    present(f"Abstand {de(first['je_ziehung_neu_gemischt_tv'], 4)} (die zwei Hälften der Stichprobe: {de(a, 4)} und {de(b, 4)})")
    assert max(a, b, first["je_ziehung_neu_gemischt_tv"]) < RANDOM_TV


def test_wuerfeltabellen():
    both, single = DATA["wuerfel"]["beide"], DATA["wuerfel"]["nur_ausfahrt"]
    for key, label in (("rueckwaerts", "Zeile für Zeile rückwärts"), ("gemischt_1", "gemischte Liste, Listen-Seed 1"),
                       ("gemischt_7", "gemischte Liste, Listen-Seed 7"), ("zufaellig", "zufällige Wahl (Zufalls-Seed 1)")):
        present(f"| {label} | {de(both['andere_loesung'][key] / 100, 1)} % | {de(both['andere_neuziehungen'][key] / 100, 1)} % |")
        assert single["andere_loesung"][key] == single["andere_neuziehungen"][key] == 0
        share = both["andere_loesung"][key] / both["tabellen"]
        assert math.sqrt(share * (1 - share) / both["tabellen"]) <= 0.005 + 1e-9
    assert "62 %" in ev.dice_sentence() and "0,5 Prozentpunkte" in ev.dice_sentence()


def test_gruppen():
    assert sorted(np.bincount(ev.net(C.BOTH).groups).tolist()) == [2, 4, 8, 8, 8, 8, 8, 16, 16]
    present("in 9 Gruppen (2, 4, 8, 8, 8, 8, 8, 16, 16 Lösungen)", "in 50.",
            f"Spannen bis zum {de(float(SY.group_spreads(dist('zeile').p * 78, ev.net(C.BOTH).groups).max()), 2)}-Fachen")


def test_stichprobe_allein_taeuscht():
    guete = DATA["guete"]
    for n in (200, 780, 7800):
        key = f"stichproben_tv_mittel_{n}"
        present(f"| {num(n)} | {de(ST.fair_expected_tv(78, n))} | {de(guete['zufaellig'][key])} | {de(guete['zeile'][key])} |")
    assert ST.fair_expected_tv(78, 780) > RANDOM_TV
    present(f"im Median {de(F.noise(78, 780)['max_durch_min_median'], 2)} bei 780 und {de(F.noise(78, 7800)['max_durch_min_median'], 2)} bei 7 800")
    cell = F.noise(78, 7800)
    present(f"im Mittel {de(cell['balken_ausserhalb_mittel'], 2)} gezogene Häufigkeiten (in der Abbildung die Punkte) außerhalb, in "
            f"{de(100 * cell['mindestens_ein_balken_ausserhalb'], 0)} % der Stichproben mindestens eine")
    for z, text in ((78, "78 Lösungen {} bis {} %"), (352, "352 Lösungen {} bis {} %")):
        rates = [100 * F.noise(z, n)["fehlalarm"] for n in C.N_OPTIONS]
        present(text.format(de(min(rates), 1), de(max(rates), 1)))
    assert max(C.N_OPTIONS, key=lambda n: F.noise(352, n)["fehlalarm"]) == 200


def test_trefferchance():
    guete = DATA["guete"]
    order = ("zufaellig", "zeile", "aussen")
    played = [de(100 * guete[k]["nachgespielt_200"], 1) for k in order]
    approx = [de(100 * guete[k]["naeherung_200"], 1) for k in order]
    present(f"in {played[0]} % (zufällige Wahl), {played[1]} % („Zeile für Zeile“) und {played[2]} % („von außen nach innen“)",
            f"nennt {approx[0]} %, {approx[1]} % und {approx[2]} %")
    at_needed = [100 * g["nachgespielt_noetig"] for g in guete.values()]
    present(f"in {round(min(at_needed))} bis {round(max(at_needed))} % der Stichproben (vier Regeln)")
    for name, key in (("zeile", "zeile"), ("senken", "senken"), ("aussen", "aussen")):
        assert guete[key]["noetige_ziehungen"] == pytest.approx(ST.needed_draws(dist(name).p), rel=1e-6)


def test_voreinstellung_liegt_ueber_jeder_hier_gerechneten_noetigen_zahl():
    assert C.DEFAULT_N > DATA["suche"]["fairste"]["noetige_ziehungen"] > 2000


def test_sat_tabelle():
    rows = [F.sat_summary(m) for m in (12, 24, 36)]
    assert [r["extremal"] for r in rows] == [0, 0, 0] and sum(r["formeln"] for r in rows) == 120

    def line(label, cell):
        present(f"| {label} | " + " | ".join(cell(r) for r in rows) + " |")

    def signed(value, digits):
        return ("+" if value > 0 else "−") + de(abs(value), digits)

    line("Lösungen (Median)", lambda r: de(r["loesungen_median"], 1).removesuffix(",0"))
    line("zufällige Wahl", lambda r: de(r["zufaellige_wahl"]))
    line("je Formel kleinste / mittlere (Median) / größte Liste",
         lambda r: f"{de(r['listen_min'])} / {de(r['listen_median'])} / {de(r['listen_max'])}")
    line("mittlere Liste minus zufällige Wahl (gepaart, Standardfehler)",
         lambda r: f"{signed(r['median_minus_zufall'], 3)} ± {de(r['median_minus_zufall_se'])}")
    line("Formeln, deren mittlere Liste schiefer ist als die zufällige Wahl", lambda r: f"{r['median_liste_schiefer']} von 40")
    line("Paare aus Formel und Liste, in denen die Liste fairer ist", lambda r: f"{r['paare_fairer']} von {num(r['paare'])}")
    line("Formeln mit mindestens einer faireren unter 200 Listen", lambda r: f"{r['formeln_mit_fairerer_liste']} von 40")
    line("Liste je Ziehung neu gemischt minus zufällige Wahl",
         lambda r: f"{signed(r['neu_gemischt_minus_zufall'], 4)} ± {de(r['neu_gemischt_minus_zufall_se'], 4)}")
    line("dieselbe Lösung zwischen 200 Listen, größtes Verhältnis (Median der Formeln)", lambda r: de(r["max_durch_min_median"], 1))
    line("gierige Regel (nächste Variable zufällig) minus zufällige Wahl",
         lambda r: f"{signed(r['gierig_minus_zufall'], 3)} ± {de(r['gierig_minus_zufall_se'])}")
    line("gierige Regel (nächste Variable zufällig) fairer als die zufällige Wahl", lambda r: f"{r['gierig_fairer']} von 40")
    assert abs(rows[1]["gierig_minus_zufall"]) < 2 * rows[1]["gierig_minus_zufall_se"]        # bei 24 nicht trennbar
    for r in (rows[0], rows[2]):
        assert abs(r["gierig_minus_zufall"]) > 2 * r["gierig_minus_zufall_se"]
    assert all(r["neu_gemischt_minus_zufall"] < -2 * r["neu_gemischt_minus_zufall_se"] for r in rows)
    sentence = ev.sat_sentence(rows)
    assert "in jeder der 120 Formeln" in sentence and "nicht jede Liste" in sentence and "1 967 von 24 000" in sentence


def test_einfache_alternativen():
    exit_bits = dist(bed=C.EXIT_ONLY).bits
    present(f"{de(ev.rejection_bits(C.BOTH), 1)} gegen {de(dist().bits, 2)} mit beiden Verboten (Faktor {de(ev.rejection_bits(C.BOTH) / dist().bits, 0)})",
            f"{de(ev.rejection_bits(C.EXIT_ONLY), 1)} gegen {de(exit_bits, 2)} mit einem (Faktor {de(ev.rejection_bits(C.EXIT_ONLY) / exit_bits, 0)})")
    greedy = DATA["gierig"]
    for key, label in (("zufaellige_strasse", "nächste Straße zufällig"),
                       ("strassen_der_reihe_nach", "Straßen nach Nummer, eine feste Folge (vorwärts wie rückwärts)")):
        both, single = greedy["beide"][key], greedy["nur_ausfahrt"][key]
        present(f"| {label} | {de(both['tv'])} | {de(single['tv'])} | {de(both['erfolg'])} / {de(single['erfolg'])} |")
    for bed in ("beide", "nur_ausfahrt"):
        assert greedy[bed]["strassen_der_reihe_nach"] == greedy[bed]["strassen_rueckwaerts"]
    assert greedy["beide"]["zufaellige_strasse"]["tv"] < RANDOM_TV


def test_lemma_und_zusammenhang_zahlen():
    present("e · p · (d + 1) = 3,40 bzw. 6,80", "(6 von 6, 78 von 78), auf 3 × 4 nur 1 014 von 1 214")


def test_korrekturtabelle_nennt_die_gemessenen_werte():
    first = F.list_samples()[0]
    dice = DATA["wuerfel"]["beide"]["andere_loesung"]
    rows = [F.sat_summary(m) for m in (12, 24, 36)]
    present(f"| {de(first['min'])} bis {de(first['max'])} ({de(first['median'])}) |",
            "| " + ", ".join(str(s["fairer_als_zufaellig"]) for s in F.list_samples()) + " |",
            f"| 10 | {first['ueber_017']} |",
            f"| {DATA['familien']['knotenweise_gemischt']['fairer_als_zufaellig']}, {DATA['familien']['knotenweise_gemischt']['ueber_017']} |",
            f"| {de(DATA['suche']['schiefste']['tv'])} ({round(DATA['suche']['schiefste']['noetige_ziehungen'])}) |",
            " / ".join(de(dice[k] / 100, 1) for k in ("rueckwaerts", "gemischt_7", "zufaellig")) + " %",
            "| " + " / ".join(de(r["listen_median"]) for r in rows) + " |",
            "| " + " / ".join(str(r["paare_fairer"]) for r in rows) + " |",
            " / ".join(str(r["gierig_fairer"]) for r in rows) + " von 40")


def test_testzahl_in_der_readme_stimmt():
    import re
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")],
                         capture_output=True, text=True, cwd=ROOT, timeout=300).stdout
    collected = int(re.search(r"(\d+) tests? collected", out).group(1))
    present(f"{collected} Tests. Arten:")


def test_presets_nennen_ihre_regel_und_die_ausgesuchte_liste_ist_gekennzeichnet():
    present("nach Ansicht der Werte ausgesucht", "8, 6, 2, 0, 7, 5, 3, 1, 4")
    assert "nach Ansicht der Werte ausgesucht" in C.PRESET_HELP["Von außen nach innen (ausgesuchte Liste)"]
    assert [v for v, _ in I.OUTSIDE_IN_LIST[::2]] == [8, 6, 2, 0, 7, 5, 3, 1, 4]


def test_readme_ohne_arbeitsgeschichte():
    for path in [ROOT / "README.md", ROOT / "app.py", *ROOT.glob("wlo_*.py")]:
        text = path.read_text(encoding="utf-8")
        for word in ("Phase 0", "Vormessung", "Gegenlesen", "Prüfer", "Saatwert", "trägt", "Rundreise", "Paketlauf", "MAX-SAT"):
            assert word not in text, (path.name, word)


def test_saetze_der_app_ohne_zahl():
    # „Einzelne Punkte außerhalb gibt es auch bei fairer Ziehung“: bei jedem Z und N in einem merklichen Teil der Stichproben
    for z in (78, 352):
        for n in C.N_OPTIONS:
            assert F.noise(z, n)["mindestens_ein_balken_ausserhalb"] > 0.2
    # Hinweis zur gierigen Regel: zufällige Straße fairer, die Nummernfolge schiefer als das Neuziehen mit zufälliger Wahl
    greedy = DATA["gierig"]["beide"]
    assert greedy["zufaellige_strasse"]["tv"] < RANDOM_TV < greedy["strassen_der_reihe_nach"]["tv"]
    # „Dreht man die Liste um, ... statt 011 kommt jetzt 110 seltener“
    first, second = ev.small_example((0, 1)), ev.small_example((1, 0))
    assert first["011"] < first["110"] and second["110"] < second["011"]
    assert first["010"] == pytest.approx(second["010"]) and first["101"] == pytest.approx(second["101"])
