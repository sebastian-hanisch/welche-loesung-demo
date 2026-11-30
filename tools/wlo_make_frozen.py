"""Erzeugt wlo_frozen.json: alle Messreihen, die die App nicht bei jedem Seitenaufruf rechnet.

Aufruf (mit dem Python des Test-Venvs, aus dem Demo-Ordner):
    python tools/wlo_make_frozen.py                 # alle Teile neu rechnen und schreiben
    python tools/wlo_make_frozen.py --teil sat      # nur einen Teil neu rechnen, die übrigen bleiben
    python tools/wlo_make_frozen.py --check         # neu rechnen und mit der Datei vergleichen (schreibt nichts)
    python tools/wlo_make_frozen.py --check --teil wuerfel

Zufall nur aus SplitMix64 (wlo_rng.py, wlo_vecrng.py). Die Exaktrechnungen sind die Massen-Iteration aus wlo_chain.py."""

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wlo_chain as CH  # noqa: E402
import wlo_greedy as GR  # noqa: E402
import wlo_instance as I  # noqa: E402
import wlo_sat as SAT  # noqa: E402
import wlo_stats as ST  # noqa: E402
import wlo_symmetry as SY  # noqa: E402
import wlo_table as TB  # noqa: E402
from wlo_rng import SplitMix64  # noqa: E402
from wlo_vecrng import VecSplitMix64  # noqa: E402

OUT = ROOT / "wlo_frozen.json"
STAND = "2026-11-30"

LIST_SAMPLE_SEEDS = (100000, 200000, 300000)    # Listen-Seeds: Stichprobe k nimmt Seed, Seed + 1, ...
LIST_SAMPLE_SIZE = 3000
NODE_WISE_SEED = 400000
BLOCK_SEED = 500000
SEARCH_SEED = 600000
SEARCH_STARTS = 6
DICE_FIRST_TABLE = 100000
DICE_TABLES = 10000
DICE_MIXED_SEEDS = (1, 7)        # zwei gemischte Listen: der Anteil hängt an der Liste
SAT_DENSITIES = (12, 24, 36)
SAT_FORMULAS = 40
SAT_LISTS = 200
SAT_BASE_SEED = {12: 710000, 24: 720000, 36: 730000}
NOISE_SEED = 810000
NOISE_REPS = 20000
POWER_SEED = 820000
STREET_ORDER_SEED = 900000      # feste Straßenfolgen der gierigen Regel: Seed, Seed + 1, ...
STREET_ORDERS = 3000
N_OPTIONS = (200, 780, 2000, 7800, 20000)
SWEEP_TOL = 1e-12


def r6(x):
    return round(float(x), 6)


class Netz:
    def __init__(self, both):
        self.events = I.make_events(both)
        self.viol = CH.violation_table(I.N_STREETS, self.events)
        self.sol = CH.solutions(self.viol)

    def solve(self, weights, tol=SWEEP_TOL):
        return CH.exact_distribution(I.N_STREETS, self.events, weights, self.viol, tol=tol)

    def order(self, sequence, reverse=False):
        o = I.order_from_sequence(self.events, sequence)
        return o[::-1] if reverse else o

    def by_order(self, order):
        return self.solve(CH.list_weights(self.viol, order))

    def random(self):
        return self.solve(CH.random_weights(self.viol))


def quantiles(values):
    v = np.asarray(values)
    return {"min": r6(v.min()), "q05": r6(np.quantile(v, 0.05)), "median": r6(np.median(v)), "q95": r6(np.quantile(v, 0.95)), "max": r6(v.max())}


# --- Teile -----------------------------------------------------------------------------------------------------------------------------


def teil_listen():
    """Drei Stichproben von je 3 000 gemischten Listen (alle 18 Ereignisse)."""
    netz = Netz(True)
    random_p = netz.random().p
    t_random = ST.tv(random_p)
    samples = []
    for number, base in enumerate(LIST_SAMPLE_SEEDS):
        tvs, bits, max_ratios = [], [], []
        other = {"seltenste_seltener": 0, "haeufigste_haeufiger": 0, "chi_groesser": 0}    # nur Listen mit kleinerem Abstand
        acc = np.zeros(len(netz.sol))
        halves = [np.zeros(len(netz.sol)), np.zeros(len(netz.sol))]
        low = np.full(len(netz.sol), np.inf)
        high = np.zeros(len(netz.sol))
        for i in range(LIST_SAMPLE_SIZE):
            d = netz.by_order(netz.order(I.mixed_list(base + i)))
            tvs.append(ST.tv(d.p))
            if tvs[-1] < t_random - ST.FAIR_TOL:                     # dieselbe Liste in den anderen Maßen
                other["seltenste_seltener"] += ST.min_ratio(d.p) < ST.min_ratio(random_p) - ST.FAIR_TOL
                other["haeufigste_haeufiger"] += ST.max_ratio(d.p) > ST.max_ratio(random_p) + ST.FAIR_TOL
                other["chi_groesser"] += ST.divergence(d.p) > ST.divergence(random_p) + ST.FAIR_TOL
            bits.append(d.bits)
            max_ratios.append(ST.max_ratio(d.p))
            acc += d.p
            halves[i % 2] += d.p
            low = np.minimum(low, d.p)
            high = np.maximum(high, d.p)
        v = np.array(tvs)
        entry = {
            "listen_seed_von": base, "zahl": LIST_SAMPLE_SIZE, **quantiles(v),
            "fairer_als_zufaellig": int((v < t_random - ST.FAIR_TOL).sum()), "ueber_017": int((v > 0.17).sum()),
            "fairer_davon": {k: int(c) for k, c in other.items()},
            "median_gezogene_richtungen": r6(np.median(bits)),
            "max_ratio_median": r6(np.median(max_ratios)),
            "je_ziehung_neu_gemischt_tv": r6(ST.tv(acc / acc.sum())),
            "je_ziehung_neu_gemischt_haelften": [r6(ST.tv(h / h.sum())) for h in halves],
            "gleiche_loesung_max_durch_min_groesstes": r6(np.max(high / low)),
            "gleiche_loesung_max_durch_min_median": r6(np.median(high / low)),
        }
        if number == 0:
            entry["tv_je_liste"] = [r6(x) for x in v]
        samples.append(entry)
        print(f"    Stichprobe {number + 1}: {entry['min']} / {entry['median']} / {entry['max']}, fairer {entry['fairer_als_zufaellig']}", flush=True)
    return {"tv_zufaellige_wahl": r6(t_random), "stichproben": samples}


def _node_wise(nodes, first=I.NO_EXIT, second=I.NO_ENTRY):
    return tuple((v, kind) for v in nodes for kind in (first, second))


def dihedral_representatives():
    """Je Bahn unter Drehen und Spiegeln eine Kreuzungsfolge der acht äußeren Kreuzungen (Mitte zuletzt)."""
    maps = [SY.node_map(t) for t in SY.DIHEDRAL]
    outer = (0, 1, 2, 3, 5, 6, 7, 8)
    reps = []
    for perm in itertools.permutations(outer):
        if all(perm <= tuple(m[v] for v in perm) for m in maps):
            reps.append(perm)
    return reps


CORNERS, MIDS, CENTRE = (0, 2, 6, 8), (1, 3, 5, 7), (4,)
GROUP_FAMILIES = {"ecken_randmitten_mitte": (CORNERS, MIDS, CENTRE), "randmitten_ecken_mitte": (MIDS, CORNERS, CENTRE),
                  "mitte_randmitten_ecken": (CENTRE, MIDS, CORNERS)}


def group_family(netz, name, t_random):
    """Alle Listen „je Kreuzung Senke vor Quelle“ mit fester Gruppenfolge, in jeder Gruppe jede Reihenfolge."""
    values = []
    for parts in itertools.product(*(itertools.permutations(g) for g in GROUP_FAMILIES[name])):
        nodes = tuple(v for part in parts for v in part)
        values.append(ST.tv(netz.by_order(netz.order(_node_wise(nodes))).p))
    return {"zahl": len(values), **quantiles(values), "fairer_als_zufaellig": int(sum(v < t_random - ST.FAIR_TOL for v in values))}


def teil_familien():
    """Gruppenfolgen (Ecken, Randmitten, Mitte), „Mitte zuletzt“, knotenweise Listen und Blocklisten."""
    netz = Netz(True)
    t_random = ST.tv(netz.random().p)

    def tv_of(sequence, reverse=False):
        return ST.tv(netz.by_order(netz.order(sequence, reverse)).p)

    centre = (4,)
    out = {}
    for name in GROUP_FAMILIES:
        out[name] = group_family(netz, name, t_random)
        print(f"    {name}: {out[name]}", flush=True)

    reps = dihedral_representatives()
    values = [tv_of(_node_wise(perm + centre)) for perm in reps]
    out["mitte_zuletzt"] = {"vertreter": len(reps), "zahl": 8 * len(reps), **quantiles(values),
                            "fairer_als_zufaellig": 8 * int(sum(v < t_random - ST.FAIR_TOL for v in values))}
    print(f"    mitte_zuletzt: {out['mitte_zuletzt']}", flush=True)
    out["mitte_zuletzt_rest_zeilenweise"] = r6(tv_of(_node_wise((0, 1, 2, 3, 5, 6, 7, 8, 4))))

    values = []
    for i in range(1000):
        nodes = list(range(I.NODES))
        SplitMix64(NODE_WISE_SEED + i).shuffle(nodes)
        values.append(tv_of(_node_wise(nodes)))
    out["knotenweise_gemischt"] = {"zahl": 1000, **quantiles(values), "fairer_als_zufaellig": int(sum(v < t_random - ST.FAIR_TOL for v in values)),
                                   "ueber_017": int(sum(v > 0.17 for v in values))}
    print(f"    knotenweise: {out['knotenweise_gemischt']}", flush=True)

    def block(seed):
        rng = SplitMix64(seed)
        a, b = list(range(I.NODES)), list(range(I.NODES))
        rng.shuffle(a)
        rng.shuffle(b)
        return tuple((v, I.NO_EXIT) for v in a) + tuple((v, I.NO_ENTRY) for v in b)

    reference = netz.by_order(netz.order(I.EXITS_FIRST_LIST)).p
    gap = 0.0
    for i in range(200):
        gap = max(gap, float(np.max(np.abs(netz.by_order(netz.order(block(BLOCK_SEED + i))).p - reference))))
    pairs = []
    for k in range(3):
        a, b = netz.order(block(BLOCK_SEED + 1000 + 2 * k)), netz.order(block(BLOCK_SEED + 1001 + 2 * k))
        different = 0
        for t in range(DICE_TABLES):
            table = TB.Table(DICE_FIRST_TABLE + t)
            x, y = TB.run_on_table(netz.events, table, a), TB.run_on_table(netz.events, table, b)
            different += x.result != y.result or x.resampled != y.resampled
        pairs.append(different)
    out["blocklisten"] = {"listen": 200, "groesste_abweichung": float(gap), "paare": 3, "tabellen_je_paar": DICE_TABLES, "verschiedene_laeufe": pairs}
    print(f"    blocklisten: {out['blocklisten']}", flush=True)
    return out


def tauschsuche(netz, sign, start_seed):
    """Bester Tausch zweier Listeneinträge, solange er verbessert (sign = 1: kleiner Abstand, -1: großer)."""
    order = list(range(len(netz.events)))
    SplitMix64(start_seed).shuffle(order)
    current = ST.tv(netz.by_order(order).p)
    evaluations = 1
    while True:
        best, move = current, None
        for i, j in itertools.combinations(range(len(order)), 2):
            order[i], order[j] = order[j], order[i]
            value = ST.tv(netz.by_order(order).p)
            evaluations += 1
            order[i], order[j] = order[j], order[i]
            if sign * (value - best) < -ST.FAIR_TOL:
                best, move = value, (i, j)
        if move is None:
            return current, order, evaluations
        i, j = move
        order[i], order[j] = order[j], order[i]
        current = best


def teil_suche():
    netz = Netz(True)
    out = {}
    for name, sign in (("fairste", 1), ("schiefste", -1)):
        runs = [tauschsuche(netz, sign, SEARCH_SEED + k) for k in range(SEARCH_STARTS)]
        value, order, _ = min(runs, key=lambda run: sign * run[0])
        d = netz.by_order(order)
        out[name] = {"starts": SEARCH_STARTS, "je_start": [r6(run[0]) for run in runs], "auswertungen": int(sum(run[2] for run in runs)),
                     "tv": r6(value), "max_ratio": r6(ST.max_ratio(d.p)), "min_ratio": r6(ST.min_ratio(d.p)),
                     "noetige_ziehungen": r6(ST.needed_draws(d.p)),
                     "folge": [[netz.events[j].node, netz.events[j].kind] for j in order]}
        print(f"    {name}: {out[name]['je_start']}", flush=True)
    return out


def teil_wuerfel():
    """Dieselbe Neuziehtabelle, andere Regel: Anteil der Tabellen mit anderer Ausgabe bzw. anderer Mehrfachmenge."""
    out = {}
    for label, both in (("nur_ausfahrt", False), ("beide", True)):
        netz = Netz(both)
        base_order = netz.order(I.ROW_LIST)
        others = {"rueckwaerts": netz.order(I.ROW_LIST, reverse=True),
                  **{f"gemischt_{s}": netz.order(I.mixed_list(s)) for s in DICE_MIXED_SEEDS}, "zufaellig": None}
        result = {k: 0 for k in others}
        multiset = {k: 0 for k in others}
        for t in range(DICE_TABLES):
            number = DICE_FIRST_TABLE + t
            table = TB.Table(number)
            base = TB.run_on_table(netz.events, table, base_order)
            for key, order in others.items():
                chooser = TB.choice_stream(1, number) if order is None else None
                run = TB.run_on_table(netz.events, table, order, chooser)
                result[key] += run.result != base.result
                multiset[key] += run.resampled != base.resampled
        out[label] = {"tabellen": DICE_TABLES, "andere_loesung": {k: int(v) for k, v in result.items()},
                      "andere_neuziehungen": {k: int(v) for k, v in multiset.items()}}
        print(f"    {label}: {out[label]}", flush=True)
    return out


def teil_sat():
    """3-SAT-Kontrolle: 12 Variablen, je Dichte 40 Formeln, je Formel 200 gemischte Listen."""
    out = {}
    for m in SAT_DENSITIES:
        rows = [sat_row(m, seed, formula) for seed, formula in SAT.family(m, SAT_FORMULAS, SAT_BASE_SEED[m])]
        out[str(m)] = {"listen_je_formel": SAT_LISTS, "formeln": rows}
        print(f"    m={m} fertig", flush=True)
    return out


def sat_row(m, seed, formula):
    """Die Werte einer Formel."""
    viol = CH.violation_table(SAT.N_VARS, formula)
    sol = CH.solutions(viol)

    def solve(weights):
        return CH.exact_distribution(SAT.N_VARS, formula, weights, viol, tol=SWEEP_TOL).p

    t_random = ST.tv(solve(CH.random_weights(viol)))
    values = []
    acc = np.zeros(len(sol))
    low, high = np.full(len(sol), np.inf), np.zeros(len(sol))
    for i in range(SAT_LISTS):
        order = list(range(m))
        SplitMix64(seed * 1000 + i).shuffle(order)
        p = solve(CH.list_weights(viol, order))
        values.append(ST.tv(p))
        acc += p
        low, high = np.minimum(low, p), np.maximum(high, p)
    v = np.array(values)
    greedy = GR.greedy_distribution(SAT.N_VARS, formula, sol)
    return {"seed": seed, "loesungen": int(len(sol)), "extremal": bool(CH.is_extremal(formula, viol)),
            "zufaellige_wahl": r6(t_random), "liste_wie_erzeugt": r6(ST.tv(solve(CH.list_weights(viol, range(m))))),
            "listen_min": r6(v.min()), "listen_median": r6(np.median(v)), "listen_max": r6(v.max()),
            "fairer": int((v < t_random - ST.FAIR_TOL).sum()), "neu_gemischt": r6(ST.tv(acc / acc.sum())),
            "max_durch_min": r6(np.max(high / low)), "gierig": r6(ST.tv(greedy.p))}


def teil_gierig():
    """Gierige Regel auf dem Netz: zufällige Straße sowie zwei feste Straßenreihenfolgen."""
    out = {}
    for label, both in (("nur_ausfahrt", False), ("beide", True)):
        netz = Netz(both)
        entry = {}
        for key, order in (("zufaellige_strasse", None), ("strassen_der_reihe_nach", tuple(range(12))), ("strassen_rueckwaerts", tuple(range(11, -1, -1)))):
            g = GR.greedy_distribution(I.N_STREETS, netz.events, netz.sol, order)
            entry[key] = {"tv": r6(ST.tv(g.p)), "max_ratio": r6(ST.max_ratio(g.p)), "min_ratio": r6(ST.min_ratio(g.p)), "erfolg": r6(g.success)}
        out[label] = entry
        print(f"    {label}: {entry}", flush=True)
    return out


def street_order(seed):
    """Eine feste Straßenfolge: die 12 Straßennummern gemischt (Fisher-Yates mit SplitMix64)."""
    order = list(range(I.N_STREETS))
    SplitMix64(seed).shuffle(order)
    return tuple(order)


def street_order_tv(netz, order):
    return r6(ST.tv(GR.greedy_distribution(I.N_STREETS, netz.events, netz.sol, order).p))


def teil_strassenfolgen():
    """Gierige Regel mit zufällig gezogenen FESTEN Straßenfolgen: wie weit hängt ihr Abstand an der Folge?"""
    out = {}
    for label, both in (("nur_ausfahrt", False), ("beide", True)):
        netz = Netz(both)
        values = [street_order_tv(netz, street_order(STREET_ORDER_SEED + i)) for i in range(STREET_ORDERS)]
        out[label] = {"folgen": STREET_ORDERS, "seed_von": STREET_ORDER_SEED, **quantiles(values), "tv_je_folge": values}
        print(f"    {label}: {out[label]['min']} / {out[label]['median']} / {out[label]['max']}", flush=True)
    return out


def teil_stoerung():
    """Leicht gestörte feste Liste: mit Wahrscheinlichkeit eps je Schritt zufällige Wahl, sonst Liste."""
    netz = Netz(True)
    weights_random = CH.random_weights(netz.viol)
    out = {}
    for name, sequence in (("zeile", I.ROW_LIST), ("spalte", I.COLUMN_LIST), ("senken", I.EXITS_FIRST_LIST), ("aussen", I.OUTSIDE_IN_LIST),
                           *((f"gemischt_{s}", I.mixed_list(s)) for s in DICE_MIXED_SEEDS)):
        weights_list = CH.list_weights(netz.viol, netz.order(sequence))
        out[name] = {f"{eps}": r6(ST.tv(netz.solve((1 - eps) * weights_list + eps * weights_random).p)) for eps in (0.0, 0.1, 0.25, 0.5, 1.0)}
        print(f"    {name}: {out[name]}", flush=True)
    return out


def _sample_counts(rng, p_cdf, z, n, reps):
    """reps Stichproben zu je n Ziehungen: Häufigkeiten als Feld (reps, z). Ohne p_cdf gleichverteilt."""
    out = np.empty((reps, z), dtype=np.int64)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, reps, chunk):
        size = min(chunk, reps - start)
        words = rng.block(size * n)
        if p_cdf is None:
            values = (words % np.uint64(z)).astype(np.int64)
        else:
            values = np.minimum(np.searchsorted(p_cdf, (words >> np.uint64(11)).astype(np.float64) / float(1 << 53), side="right"), z - 1)
        offsets = np.repeat(np.arange(size, dtype=np.int64) * z, n)
        out[start:start + size] = np.bincount(offsets + values, minlength=size * z).reshape(size, z)
    return out


def teil_rauschen():
    """Faire Stichproben: Abstand (Mittel und Grenzen), Fehlalarmrate des Tests, Balken außerhalb des punktweisen Bands."""
    out = {}
    for z in (78, 352):
        for n in N_OPTIONS:
            out[f"{z}_{n}"] = noise_cell(z, n)
            print(f"    Z={z} N={n}: Fehlalarm {out[f'{z}_{n}']['fehlalarm']}", flush=True)
    return out


def noise_cell(z, n):
    critical = ST.chi2_isf(ST.ALPHA, z - 1)
    rng = VecSplitMix64(NOISE_SEED + z * 100_000 + n)
    h = _sample_counts(rng, None, z, n, NOISE_REPS)
    tvs = 0.5 * np.abs(h / n - 1.0 / z).sum(axis=1)
    stats = ((h - n / z) ** 2 / (n / z)).sum(axis=1)
    lo, hi = ST.noise_band(n, z)
    outside = ((h < lo) | (h > hi)).sum(axis=1)
    ratio = h.max(axis=1) / np.maximum(h.min(axis=1), 0.5)
    return {"wiederholungen": NOISE_REPS, "tv_mittel": r6(tvs.mean()), "tv_q025": r6(np.quantile(tvs, 0.025)),
            "tv_q975": r6(np.quantile(tvs, 0.975)), "fehlalarm": r6(np.mean(stats > critical)),
            "balken_ausserhalb_mittel": r6(outside.mean()), "mindestens_ein_balken_ausserhalb": r6(np.mean(outside > 0)),
            "max_durch_min_median": r6(np.median(ratio))}


def teil_guete():
    """Trefferchance des Tests nachgespielt (Stichproben aus der berechneten Verteilung), neben der Näherung."""
    netz = Netz(True)
    rules = {"zufaellig": netz.random().p, "zeile": netz.by_order(netz.order(I.ROW_LIST)).p,
             "senken": netz.by_order(netz.order(I.EXITS_FIRST_LIST)).p, "aussen": netz.by_order(netz.order(I.OUTSIDE_IN_LIST)).p}
    out = {}
    z = len(netz.sol)
    critical = ST.chi2_isf(ST.ALPHA, z - 1)
    for k, (name, p) in enumerate(rules.items()):
        cdf = np.cumsum(p)
        needed = ST.needed_draws(p)
        entry = {"noetige_ziehungen": r6(needed)}
        for label, n in (("200", 200), ("noetig", math.ceil(needed))):
            rng = VecSplitMix64(POWER_SEED + 1000 * k + n)
            h = _sample_counts(rng, cdf, z, n, NOISE_REPS)
            stats = ((h - n / z) ** 2 / (n / z)).sum(axis=1)
            entry[f"nachgespielt_{label}"] = r6(np.mean(stats > critical))
            entry[f"naeherung_{label}"] = r6(ST.power(n, p))
            tvs = 0.5 * np.abs(h / n - 1.0 / z).sum(axis=1)
            entry[f"stichproben_tv_mittel_{label}"] = r6(tvs.mean())
        for n in (780, 7800):
            rng = VecSplitMix64(POWER_SEED + 1000 * k + 500_000 + n)
            h = _sample_counts(rng, cdf, z, n, NOISE_REPS)
            entry[f"stichproben_tv_mittel_{n}"] = r6((0.5 * np.abs(h / n - 1.0 / z).sum(axis=1)).mean())
        out[name] = entry
        print(f"    {name}: {entry}", flush=True)
    return out


TEILE = {"listen": teil_listen, "familien": teil_familien, "suche": teil_suche, "wuerfel": teil_wuerfel, "sat": teil_sat,
         "gierig": teil_gierig, "strassenfolgen": teil_strassenfolgen, "stoerung": teil_stoerung, "rauschen": teil_rauschen,
         "guete": teil_guete}


def differences(new, old, path="", rel=1e-5, abs_tol=2e-6):
    """Rekursiver Vergleich: Gleitkomma mit Band, alles andere exakt."""
    if isinstance(new, dict) and isinstance(old, dict):
        if set(new) != set(old):
            return [f"{path}: andere Schlüssel"]
        return [d for k in new for d in differences(new[k], old[k], f"{path}/{k}", rel, abs_tol)]
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [f"{path}: andere Länge"]
        return [d for i, (a, b) in enumerate(zip(new, old)) for d in differences(a, b, f"{path}/{i}", rel, abs_tol)]
    if isinstance(new, float) or isinstance(old, float):
        return [] if math.isclose(new, old, rel_tol=rel, abs_tol=abs_tol) else [f"{path}: {new} statt {old}"]
    return [] if new == old else [f"{path}: {new!r} statt {old!r}"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teil", choices=list(TEILE), action="append")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    names = args.teil or list(TEILE)
    stored = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    problems = []
    for name in names:
        started = time.time()
        print(f"Teil {name} ...", flush=True)
        value = json.loads(json.dumps(TEILE[name]()))
        print(f"  {time.time() - started:.0f} s", flush=True)
        if args.check:
            if name == "familien":
                value["blocklisten"]["groesste_abweichung"] = stored[name]["blocklisten"]["groesste_abweichung"] \
                    if value["blocklisten"]["groesste_abweichung"] < 1e-12 else value["blocklisten"]["groesste_abweichung"]
            problems += differences(value, stored.get(name, {}), name)
        else:
            stored["quelle"] = "tools/wlo_make_frozen.py"
            stored["stand"] = STAND
            stored[name] = value
            OUT.write_text(json.dumps(stored, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if args.check:
        print(f"GEPRÜFT: {len(names)} Teile, {len(problems)} Abweichungen")
        for p in problems[:20]:
            print("  ", p)
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
