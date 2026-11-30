"""Orakel: dieselben Größen auf anderen Rechenwegen.

* Die Ereignisse (Senke, Quelle) werden hier selbst aus der gerichteten Pfeilliste gebaut (Ausgangs- bzw. Eingangsgrad 0); aus
  wlo_instance.py und wlo_chain.py wird für das Orakel nichts übernommen.
* Lösungsmengen gegen die Graphdefinition mit networkx.
* Verteilung gegen (a) eine Simulation in reinem Python, (b) einen zweiten Löser (scipy spsolve), (c) Brüche auf dem 2 x 3-Netz.
* „Extremal ist fair“ auf zufälligen extremalen Formeln, auch mit einer Regel mit Gedächtnis."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

import wlo_chain as CH
import wlo_constants as C
import wlo_evaluation as ev
import wlo_greedy as GR
import wlo_instance as I
from wlo_rng import SplitMix64


def streets(rows, cols):
    """Eigene Straßenliste, in derselben Reihenfolge wie die Bits eines Zustands (rechts vor unten, zeilenweise)."""
    out = []
    for v in range(rows * cols):
        if v % cols < cols - 1:
            out.append((v, v + 1))
        if v + cols < rows * cols:
            out.append((v, v + cols))
    return out


def degrees(state, edges, nodes):
    out_deg, in_deg = [0] * nodes, [0] * nodes
    for e, (a, b) in enumerate(edges):
        tail, head = (b, a) if (state >> e) & 1 else (a, b)
        out_deg[tail] += 1
        in_deg[head] += 1
    return out_deg, in_deg


def occurred(state, edges, nodes, both):
    """Eingetretene Ereignisse als Liste von (Kreuzung, Art), allein aus den Pfeilen."""
    out_deg, in_deg = degrees(state, edges, nodes)
    found = []
    for v in range(nodes):
        if out_deg[v] == 0:
            found.append((v, "aus"))
        if both and in_deg[v] == 0:
            found.append((v, "ein"))
    return found


def own_resample(state, node, edges, rng):
    for e, (a, b) in enumerate(edges):
        if node in (a, b):
            state = (state & ~(1 << e)) | (rng.below(2) << e)
    return state


def simulate(both, sequence, runs, seed, rows=3, cols=3):
    """Neuziehen in reinem Python. `sequence` = Liste von (Kreuzung, Art) oder None für die zufällige Wahl."""
    edges, nodes = streets(rows, cols), rows * cols
    cache = [occurred(s, edges, nodes, both) for s in range(1 << len(edges))]
    rank = None if sequence is None else {key: i for i, key in enumerate(sequence)}
    rng = SplitMix64(seed)
    counts: dict[int, int] = {}
    steps = 0
    for _ in range(runs):
        state = rng.next_u64() & ((1 << len(edges)) - 1)
        while cache[state]:
            bad = cache[state]
            chosen = bad[rng.below(len(bad))] if rank is None else min(bad, key=rank.__getitem__)
            state = own_resample(state, chosen[0], edges, rng)
            steps += 1
        counts[state] = counts.get(state, 0) + 1
    return counts, steps / runs


def test_orakel_selbst_am_handbeispiel():
    # 2 x 2 Kreuzungen = Ring aus vier Straßen: ohne Senke und Quelle bleiben genau die zwei Umlaufrichtungen
    edges = streets(2, 2)
    assert edges == [(0, 1), (0, 2), (1, 3), (2, 3)]
    free = [s for s in range(16) if not occurred(s, edges, 4, True)]
    assert len(free) == 2 and free[0] ^ free[1] == 0b1111
    assert occurred(0b0000, edges, 4, True) == [(0, "ein"), (3, "aus")]


@pytest.mark.parametrize("rows,cols,both,count", [(3, 3, False, 352), (3, 3, True, 78), (2, 3, False, 14), (2, 3, True, 6)])
def test_loesungen_gegen_die_graphdefinition(rows, cols, both, count):
    nx = pytest.importorskip("networkx")
    edges = streets(rows, cols)
    expected = []
    for state in range(1 << len(edges)):
        graph = nx.DiGraph((b, a) if (state >> e) & 1 else (a, b) for e, (a, b) in enumerate(edges))
        ok = all(graph.out_degree(v) > 0 for v in range(rows * cols))
        if both:
            ok = ok and all(graph.in_degree(v) > 0 for v in range(rows * cols))
        if ok:
            expected.append(state)
    events = I.make_events(both, rows, cols)
    assert list(CH.solutions(CH.violation_table(len(edges), events))) == expected and len(expected) == count


@pytest.mark.parametrize("rows,cols,total,strong", [(2, 3, 6, 6), (3, 3, 78, 78), (3, 4, 1214, 1014)])
def test_stark_zusammenhaengend_nur_auf_den_kleinen_netzen_immer(rows, cols, total, strong):
    nx = pytest.importorskip("networkx")
    edges = I.grid_edges(rows, cols)
    events = I.make_events(True, rows, cols)
    solutions = CH.solutions(CH.violation_table(len(edges), events))
    connected = sum(nx.is_strongly_connected(nx.DiGraph(I.arrows(int(s), edges))) for s in solutions)
    assert (len(solutions), connected) == (total, strong)
    line = "Auf 2 × 3 und 3 × 3 Kreuzungen gilt das für alle Lösungen (6 von 6, 78 von 78), auf 3 × 4 nur für 1 014 von 1 214"
    assert line in ev.limits_markdown()


RULES = {"zeile": I.ROW_LIST, "aussen": I.OUTSIDE_IN_LIST, "zufaellig": None}


@pytest.mark.parametrize("both", [True, False])
@pytest.mark.parametrize("name", list(RULES))
def test_verteilung_gegen_simulation_in_reinem_python(both, name):
    sequence = RULES[name]
    if sequence is not None and not both:
        sequence = [key for key in sequence if key[1] == "aus"]
    runs = 40_000
    counts, steps = simulate(both, sequence, runs, seed=4000 + len(name))
    bed = C.BOTH if both else C.EXIT_ONLY
    spec = ev.RuleSpec(C.RANDOM) if RULES[name] is None else ev.RuleSpec(C.FORWARD, name)
    d = ev.distribution(bed, spec)
    sol = ev.net(bed).sol
    assert set(counts) <= {int(s) for s in sol}
    observed = np.array([counts.get(int(s), 0) for s in sol])
    z = (observed - runs * d.p) / np.sqrt(runs * d.p * (1 - d.p))
    assert np.abs(z).max() < 4.5, (name, both, np.abs(z).max())
    assert steps == pytest.approx(d.resamplings, rel=0.03)


def test_simulation_wuerde_eine_falsche_verteilung_bemerken():
    runs = 40_000
    counts, _ = simulate(True, I.ROW_LIST, runs, seed=11)
    sol = ev.net(C.BOTH).sol
    observed = np.array([counts.get(int(s), 0) for s in sol])
    fair = runs / 78
    assert np.sum((observed - fair) ** 2 / fair) > 500       # weit über der 1-%-Schwelle (rund 108)


@pytest.mark.parametrize("both", [True, False])
@pytest.mark.parametrize("name", list(RULES))
def test_massen_iteration_gegen_zweiten_loeser(both, name):
    sparse = pytest.importorskip("scipy.sparse")
    spsolve = pytest.importorskip("scipy.sparse.linalg").spsolve
    edges = streets(3, 3)
    cache = [occurred(s, edges, 9, both) for s in range(4096)]
    sequence = RULES[name]
    rank = None if sequence is None else {key: i for i, key in enumerate(sequence)}
    rows, cols, vals = [], [], []
    for s in range(4096):
        bad = cache[s]
        if not bad:
            continue
        chosen = [(key, 1 / len(bad)) for key in bad] if rank is None else [(min(bad, key=rank.__getitem__), 1.0)]
        for (node, _), weight in chosen:
            touched = [e for e, edge in enumerate(edges) if node in edge]
            for values in itertools.product((0, 1), repeat=len(touched)):
                t = s
                for e, value in zip(touched, values):
                    t = (t & ~(1 << e)) | (value << e)
                rows.append(s)
                cols.append(t)
                vals.append(weight / 2 ** len(touched))
    q = sparse.csr_matrix((vals, (rows, cols)), shape=(4096, 4096))
    bad_states = [s for s in range(4096) if cache[s]]
    good = [s for s in range(4096) if not cache[s]]
    inner = q[bad_states][:, bad_states]
    visits = spsolve((sparse.identity(len(bad_states), format="csc") - inner.T).tocsc(), np.full(len(bad_states), 1 / 4096))
    expected = 1 / 4096 + q[bad_states][:, good].T @ visits
    bed = C.BOTH if both else C.EXIT_ONLY
    spec = ev.RuleSpec(C.RANDOM) if sequence is None else ev.RuleSpec(C.FORWARD, name)
    d = ev.distribution(bed, spec)
    assert np.abs(d.p - expected).max() < 1e-12
    assert d.resamplings == pytest.approx(visits.sum(), rel=1e-10)


def exact_fractions(rows, cols, both, sequence):
    """Verteilung mit Brüchen (eigene Gauß-Elimination), auf kleinen Netzen."""
    edges, nodes = streets(rows, cols), rows * cols
    states = range(1 << len(edges))
    cache = [occurred(s, edges, nodes, both) for s in states]
    bad = [s for s in states if cache[s]]
    index = {s: i for i, s in enumerate(bad)}
    start = Fraction(1, 1 << len(edges))
    matrix = [{i: Fraction(1)} for i in range(len(bad))]
    inflow: dict[int, dict[int, Fraction]] = {s: {} for s in states if not cache[s]}
    for s in bad:
        options = cache[s]
        if sequence is None:
            chosen = [(key, Fraction(1, len(options))) for key in options]
        else:
            chosen = [(min(options, key=sequence.index), Fraction(1))]
        for (node, _), weight in chosen:
            touched = [e for e, edge in enumerate(edges) if node in edge]
            share = weight / 2 ** len(touched)
            for values in itertools.product((0, 1), repeat=len(touched)):
                t = s
                for e, value in zip(touched, values):
                    t = (t & ~(1 << e)) | (value << e)
                if t in index:
                    matrix[index[t]][index[s]] = matrix[index[t]].get(index[s], Fraction(0)) - share
                else:
                    inflow[t][index[s]] = inflow[t].get(index[s], Fraction(0)) + share
    rhs = [start] * len(bad)
    for col in range(len(bad)):
        pivot = next(r for r in range(col, len(bad)) if matrix[r].get(col, 0) != 0)
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        inverse = 1 / matrix[col][col]
        matrix[col] = {k: v * inverse for k, v in matrix[col].items()}
        rhs[col] *= inverse
        for r in range(len(bad)):
            if r != col and matrix[r].get(col, 0) != 0:
                factor = matrix[r][col]
                for k, v in matrix[col].items():
                    value = matrix[r].get(k, Fraction(0)) - factor * v
                    if value:
                        matrix[r][k] = value
                    else:
                        matrix[r].pop(k, None)
                rhs[r] -= factor * rhs[col]
    dist = {z: start + sum((rhs[i] * q for i, q in column.items()), Fraction(0)) for z, column in inflow.items()}
    return dist, sum(rhs, Fraction(0)), cache


def test_bruchrechnung_2x3_extremal_je_genau_ein_vierzehntel():
    forward = [(v, "aus") for v in range(6)]
    for sequence in (forward, forward[::-1], None):
        dist, steps, cache = exact_fractions(2, 3, False, sequence)
        assert len(dist) == 14 and set(dist.values()) == {Fraction(1, 14)}
        z1 = sum(len(found) == 1 for found in cache)
        assert steps == Fraction(z1, 14)                      # Satz 13 bzw. 15: Z1 / Z0


@pytest.mark.parametrize("sequence", [[(v, k) for v in range(6) for k in ("aus", "ein")], None])
def test_bruchrechnung_2x3_beide_verbote_gleich_der_kette(sequence):
    dist, steps, _ = exact_fractions(2, 3, True, sequence)
    events = I.make_events(True, 2, 3)
    viol = CH.violation_table(7, events)
    weights = CH.random_weights(viol) if sequence is None else CH.list_weights(viol, I.order_from_sequence(events, sequence))
    d = CH.exact_distribution(7, events, weights, viol, tol=1e-16)
    expected = [float(dist[int(s)]) for s in CH.solutions(viol)]
    assert d.p == pytest.approx(expected, abs=1e-13) and d.resamplings == pytest.approx(float(steps), rel=1e-12)
    assert len(set(dist.values())) > 1                        # mit beiden Verboten nicht fair


def test_erwartete_neuziehungen_im_extremalen_fall_z1_durch_z0():
    edges = streets(3, 3)
    counts = [len(occurred(s, edges, 9, False)) for s in range(4096)]
    z0, z1 = counts.count(0), counts.count(1)
    assert (z0, z1) == (352, 1601)
    for spec in (ev.RuleSpec(C.RANDOM), ev.RuleSpec(C.FORWARD, "zeile"), ev.RuleSpec(C.BACKWARD, "aussen"),
                 ev.RuleSpec(C.FORWARD, "gemischt", 3)):
        d = ev.distribution(C.EXIT_ONLY, spec)
        assert d.resamplings == pytest.approx(z1 / z0, rel=1e-11)
        assert np.abs(d.p * 352 - 1).max() < 1e-9


class _Clause:
    def __init__(self, mask, bad):
        self.mask, self.bad = mask, bad


def random_extremal_formula(rng, n=7, wanted=6):
    """Zufällige Klauseln; behalten wird eine nur, wenn sie jeder Klausel mit gemeinsamer Variable in mindestens einer widerspricht."""
    clauses = []
    for _ in range(300):
        variables = list(range(n))
        rng.shuffle(variables)
        picked = variables[: 2 + rng.below(2)]
        mask = sum(1 << v for v in picked)
        bad = sum(1 << v for v in picked if rng.below(2))
        if all(not (mask & c.mask) or (bad & c.mask & mask) != (c.bad & mask & c.mask) for c in clauses):
            clauses.append(_Clause(mask, bad))
        if len(clauses) == wanted:
            break
    return clauses


def table_run(clauses, n, table, pick):
    """Lauf auf einer Neuziehtabelle; `pick(eingetreten, alter)` wählt das Ereignis."""
    pointers = [0] * n
    state = sum(table[v][0] << v for v in range(n))
    age: dict[int, int] = {}
    log = []
    for step in range(len(table[0]) - 1):
        bad = [j for j, c in enumerate(clauses) if state & c.mask == c.bad]
        if not bad:
            return state, sorted(log)
        age = {j: age.get(j, step) for j in bad}
        j = pick(bad, age)
        log.append(j)
        age.pop(j)
        for v in range(n):
            if clauses[j].mask >> v & 1:
                pointers[v] += 1
                state = (state & ~(1 << v)) | (table[v][pointers[v]] << v)
    raise AssertionError("Tabelle zu kurz")


def test_extremal_ist_fair_auf_300_zufaelligen_formeln_auch_mit_gedaechtnisregel():
    rng = SplitMix64(31)
    checked = nontrivial = 0
    while checked < 300:
        clauses = random_extremal_formula(rng)
        viol = CH.violation_table(7, clauses)
        assert CH.is_extremal(clauses, viol)
        if not len(CH.solutions(viol)):
            continue
        checked += 1
        nontrivial += len(clauses) >= 3
        m = len(clauses)
        for weights in (CH.list_weights(viol, range(m)), CH.list_weights(viol, range(m - 1, -1, -1)), CH.random_weights(viol)):
            d = CH.exact_distribution(7, clauses, weights, viol, tol=1e-13)
            assert np.abs(d.p * len(d.p) - 1).max() < 1e-9
        # Regel mit Gedächtnis („am längsten eingetreten“): auf derselben Tabelle dieselbe Ausgabe wie die Liste
        table = [[rng.below(2) for _ in range(400)] for _ in range(7)]
        listed = table_run(clauses, 7, table, lambda bad, age: bad[0])
        oldest = table_run(clauses, 7, table, lambda bad, age: min(bad, key=lambda j: (age[j], -j)))
        assert listed == oldest
    assert nontrivial > 250


def test_nicht_extremal_und_doch_fair_ring_aus_vier_strassen():
    events = I.make_events(True, 2, 2)
    viol = CH.violation_table(4, events)
    assert not CH.is_extremal(events, viol)
    d = CH.exact_distribution(4, events, CH.random_weights(viol), viol, tol=1e-16)
    assert d.p == pytest.approx([0.5, 0.5], abs=1e-13)
    assert "Ring aus vier Straßen" in ev.limits_markdown()


@pytest.mark.parametrize("street_order", [None, tuple(range(7))])
def test_gierige_regel_gegen_simulation(street_order):
    events = I.make_events(True, 2, 3)
    viol = CH.violation_table(7, events)
    sol = CH.solutions(viol)
    exact = GR.greedy_distribution(7, events, sol, street_order)
    edges = streets(2, 3)
    rng = SplitMix64(88)

    def allowed(assigned: dict) -> bool:
        for node in range(6):
            touching = [e for e, edge in enumerate(edges) if node in edge]
            if all(e in assigned for e in touching):
                outs = [1 for e in touching if edges[e][assigned[e]] == node]      # Anfang des Pfeils: a bei Bit 0, b bei Bit 1
                if len(outs) in (0, len(touching)):
                    return False
        return True

    counts = {int(s): 0 for s in sol}
    successes = attempts = 0
    while successes < 20_000:
        attempts += 1
        free = list(range(7)) if street_order is None else list(street_order)
        assigned: dict[int, int] = {}
        while free:
            e = free.pop(rng.below(len(free)) if street_order is None else 0)
            values = [v for v in (0, 1) if allowed({**assigned, e: v})]
            if not values:
                break
            assigned[e] = values[rng.below(len(values))]
        else:
            counts[sum(v << e for e, v in assigned.items())] += 1
            successes += 1
    observed = np.array([counts[int(s)] for s in sol])
    z = (observed - 20_000 * exact.p) / np.sqrt(20_000 * exact.p * (1 - exact.p))
    assert np.abs(z).max() < 4.0
    assert successes / attempts == pytest.approx(exact.success, abs=0.012)


def test_hilfssatz_zu_den_blocklisten_nach_einer_quelle_wird_hoechstens_dieselbe_kreuzung_zur_senke():
    edges = streets(3, 3)
    cases = 0
    for state in range(4096):
        found = occurred(state, edges, 9, True)
        if any(kind == "aus" for _, kind in found):
            continue
        for node, _ in found:                                    # lauter Quellen
            touched = [e for e, edge in enumerate(edges) if node in edge]
            for values in itertools.product((0, 1), repeat=len(touched)):
                target = state
                for e, value in zip(touched, values):
                    target = (target & ~(1 << e)) | (value << e)
                cases += 1
                assert all(v == node for v, kind in occurred(target, edges, 9, True) if kind == "aus")
    assert cases > 1000
