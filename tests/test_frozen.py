"""Die eingefrorenen Messreihen: in sich stimmig und in Stichproben neu gerechnet (mit Band, kein Vergleich auf das letzte Bit).

Vollständig neu rechnen: python tools/wlo_make_frozen.py --check (lange; die festen Straßenfolgen allein brauchten hier rund 16 Minuten)."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

import wlo_frozen as F
import wlo_instance as I
import wlo_sat as SAT
import wlo_stats as ST

_PATH = Path(__file__).resolve().parent.parent / "tools" / "wlo_make_frozen.py"
_SPEC = importlib.util.spec_from_file_location("wlo_make_frozen", _PATH)
M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(M)


def same(new, old):
    import json
    problems = M.differences(json.loads(json.dumps(new)), old)
    assert not problems, problems[:5]


def test_alle_teile_sind_da_mit_quelle_und_stand():
    data = F.data()
    assert data["quelle"] == "tools/wlo_make_frozen.py" and data["stand"] == M.STAND
    assert set(M.TEILE) <= set(data)


@pytest.mark.parametrize("part", ["gierig", "stoerung", "wuerfel"])
def test_kleine_teile_vollstaendig_neu_gerechnet(part):
    same(M.TEILE[part](), F.data()[part])


def test_listenstichproben_in_sich_stimmig():
    samples = F.list_samples()
    assert len(samples) == 3 and [s["listen_seed_von"] for s in samples] == list(M.LIST_SAMPLE_SEEDS)
    values = np.array(F.list_tv_values())
    first = samples[0]
    assert len(values) == first["zahl"] == 3000
    same(M.quantiles(values), {k: first[k] for k in ("min", "q05", "median", "q95", "max")})
    assert int((values < F.data()["listen"]["tv_zufaellige_wahl"] - 1e-9).sum()) == first["fairer_als_zufaellig"]
    assert int((values > 0.17).sum()) == first["ueber_017"]


def test_listen_mit_kleinerem_abstand_in_den_anderen_massen_neu_gerechnet():
    """Die erste Stichprobe: jede Liste mit kleinerem Abstand als die zufällige Wahl wird neu gerechnet und ausgezählt."""
    netz = M.Netz(True)
    random_p = netz.random().p
    first = F.list_samples()[0]
    found = [i for i, v in enumerate(F.list_tv_values()) if v < ST.tv(random_p) - 1e-9]
    rows = [netz.by_order(netz.order(I.mixed_list(M.LIST_SAMPLE_SEEDS[0] + i))).p for i in found]
    assert len(rows) == first["fairer_als_zufaellig"]
    assert first["fairer_davon"] == {
        "seltenste_seltener": sum(ST.min_ratio(p) < ST.min_ratio(random_p) - 1e-9 for p in rows),
        "haeufigste_haeufiger": sum(ST.max_ratio(p) > ST.max_ratio(random_p) + 1e-9 for p in rows),
        "chi_groesser": sum(ST.divergence(p) > ST.divergence(random_p) + 1e-9 for p in rows),
    }


@pytest.mark.parametrize("label,both", [("nur_ausfahrt", False), ("beide", True)])
def test_strassenfolgen_stichprobe_neu_gerechnet(label, both):
    cell = F.data()["strassenfolgen"][label]
    assert cell["folgen"] == len(cell["tv_je_folge"]) == M.STREET_ORDERS and cell["seed_von"] == M.STREET_ORDER_SEED
    same(M.quantiles(cell["tv_je_folge"]), {k: cell[k] for k in ("min", "q05", "median", "q95", "max")})
    netz = M.Netz(both)
    values = cell["tv_je_folge"]
    extremes = [values.index(min(values)), values.index(max(values))]
    for i in [*range(0, M.STREET_ORDERS, 101), *extremes]:
        order = M.street_order(M.STREET_ORDER_SEED + i)
        assert sorted(order) == list(range(I.N_STREETS))
        assert M.street_order_tv(netz, order) == pytest.approx(values[i], abs=2e-6), i


def test_listenstichprobe_40_listen_neu_gerechnet():
    netz = M.Netz(True)
    for i in [*range(20), *range(37, 3000, 149)]:
        value = ST.tv(netz.by_order(netz.order(I.mixed_list(M.LIST_SAMPLE_SEEDS[0] + i))).p)
        assert value == pytest.approx(F.list_tv_values()[i], abs=2e-6), i


def test_jede_liste_der_stichprobe_ist_in_der_app_ueber_den_listen_seed_erreichbar():
    import wlo_constants as C
    import wlo_evaluation as ev
    assert M.LIST_SAMPLE_SEEDS[0] + M.LIST_SAMPLE_SIZE - 1 <= C.SEED_MAX
    p = ev.distribution(C.BOTH, ev.RuleSpec(C.FORWARD, "gemischt", M.LIST_SAMPLE_SEEDS[0] + 3)).p
    assert ST.tv(p) == pytest.approx(F.list_tv_values()[3], abs=2e-6)


@pytest.mark.parametrize("name", list(M.GROUP_FAMILIES))
def test_gruppenfamilien_neu_gerechnet(name):
    netz = M.Netz(True)
    same(M.group_family(netz, name, ST.tv(netz.random().p)), F.data()["familien"][name])


def test_vertreter_der_mitte_zuletzt_listen():
    reps = M.dihedral_representatives()
    assert len(reps) == 5040
    # je Vertreter geben alle acht gedrehten und gespiegelten Listen denselben Abstand
    netz = M.Netz(True)
    import wlo_symmetry as SY
    for perm in reps[::1000]:
        values = []
        for transform in SY.DIHEDRAL:
            nodes = SY.node_map(transform)
            values.append(ST.tv(netz.by_order(netz.order(M._node_wise([nodes[v] for v in perm] + [4]))).p))
        assert np.ptp(values) < 1e-9
    images = {tuple(SY.node_map(t)[v] for v in perm) for perm in reps for t in SY.DIHEDRAL}
    assert len(images) == 40320 == len(set(itertools.permutations(range(8))))


def test_gefundene_listen_der_tauschsuche():
    netz = M.Netz(True)
    for name, sign in (("fairste", 1), ("schiefste", -1)):
        stored = F.data()["suche"][name]
        order = netz.order([tuple(k) for k in stored["folge"]])
        d = netz.by_order(order)
        assert ST.tv(d.p) == pytest.approx(stored["tv"], abs=2e-6)
        assert ST.needed_draws(d.p) == pytest.approx(stored["noetige_ziehungen"], rel=1e-4)
        assert stored["tv"] == pytest.approx(min(stored["je_start"], key=lambda v: sign * v), abs=1e-6)
        # lokal nicht verbesserbar: kein Tausch zweier Einträge bringt mehr
        order = list(order)
        for i, j in itertools.combinations(range(18), 2):
            order[i], order[j] = order[j], order[i]
            assert sign * (ST.tv(netz.by_order(order).p) - stored["tv"]) > -3e-6
            order[i], order[j] = order[j], order[i]


@pytest.mark.parametrize("m", M.SAT_DENSITIES)
def test_sat_je_dichte_die_erste_formel_neu_gerechnet(m):
    cell = F.data()["sat"][str(m)]
    family = SAT.family(m, M.SAT_FORMULAS, M.SAT_BASE_SEED[m])
    assert [seed for seed, _ in family] == [row["seed"] for row in cell["formeln"]]
    same(M.sat_row(m, *family[0]), cell["formeln"][0])


def test_sat_formeln_sind_gueltig():
    for _, formula in SAT.family(24, 3, 5):
        assert len(formula) == 24 == len({(c.mask, c.bad) for c in formula})
        assert all(bin(c.mask).count("1") == 3 and c.bad & ~c.mask == 0 for c in formula)


@pytest.mark.parametrize("z,n", [(78, 200), (78, 780), (352, 200)])
def test_rauschen_zellen_neu_gerechnet(z, n):
    same(M.noise_cell(z, n), F.noise(z, n))


def test_rauschen_passt_zur_exakten_binomialsumme_und_zum_testniveau():
    for z in (78, 352):
        for n in M.N_OPTIONS:
            cell = F.noise(z, n)
            assert cell["tv_mittel"] == pytest.approx(ST.fair_expected_tv(z, n), rel=0.005)
            assert 0.007 < cell["fehlalarm"] < 0.017, (z, n)
            assert cell["tv_q025"] < cell["tv_mittel"] < cell["tv_q975"]


def test_guete_naeherung_und_nachspielen_liegen_zusammen():
    for name, cell in F.data()["guete"].items():
        assert cell["nachgespielt_200"] == pytest.approx(cell["naeherung_200"], abs=0.03), name
        assert cell["nachgespielt_noetig"] == pytest.approx(0.8, abs=0.03), name
