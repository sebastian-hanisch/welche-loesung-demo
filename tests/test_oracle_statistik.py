"""Orakel für die Testgrößen: die eigenen Funktionen gegen scipy und gegen Nachspielen."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import wlo_constants as C
import wlo_evaluation as ev
import wlo_stats as ST

stats = pytest.importorskip("scipy.stats")


@pytest.mark.parametrize("df", [1, 4, 77, 351])
def test_chi_quadrat_gegen_scipy(df):
    for x in (0.001, 0.5 * df, df, df + 3 * math.sqrt(2 * df), 3 * df + 20, 20 * df + 100):
        assert ST.chi2_sf(x, df) == pytest.approx(stats.chi2.sf(x, df), rel=1e-9, abs=1e-14), (df, x)
    assert ST.chi2_sf(0, df) == 1.0
    assert ST.chi2_isf(0.01, df) == pytest.approx(stats.chi2.isf(0.01, df), rel=1e-10)


@pytest.mark.parametrize("nc", [0.0, 0.3, 5.0, 40.0, 300.0, 3000.0])
@pytest.mark.parametrize("df", [4, 77, 351])
def test_nichtzentrale_verteilung_gegen_scipy(df, nc):
    for x in (0.7 * df, stats.chi2.isf(0.01, df), df + nc + 20):
        expected = stats.ncx2.sf(x, df, nc) if nc else stats.chi2.sf(x, df)
        assert ST.ncx2_sf(x, df, nc) == pytest.approx(expected, rel=1e-6, abs=1e-9), (df, nc, x)


def test_noetige_ziehungen_gegen_scipy_wurzelsuche():
    brentq = pytest.importorskip("scipy.optimize").brentq
    for spec in (ev.RuleSpec(C.RANDOM), ev.RuleSpec(C.FORWARD, "zeile"), ev.RuleSpec(C.FORWARD, "aussen")):
        p = ev.distribution(C.BOTH, spec).p
        d = 78 * float(np.sum(p**2)) - 1
        critical = stats.chi2.isf(0.01, 77)
        expected = brentq(lambda n: stats.ncx2.sf(critical, 77, n * d) - 0.8, 1.0, 1e6, xtol=1e-9)
        assert ST.needed_draws(p) == pytest.approx(expected, rel=1e-6)
        assert ST.power(int(expected) + 1, p) == pytest.approx(0.8, abs=0.003)
    assert ST.needed_draws(np.full(78, 1 / 78)) == math.inf
    assert ST.power(200, np.full(78, 1 / 78)) == ST.ALPHA


def test_pearson_gegen_scipy_und_p_wert():
    counts = np.array([5, 9, 7, 3, 16])
    expected = stats.chisquare(counts)
    assert ST.pearson(counts) == pytest.approx(expected.statistic) and ST.p_value(counts) == pytest.approx(expected.pvalue)
    # alle Beobachtungen auf einer Lösung
    concentrated = np.zeros(78)
    concentrated[0] = 200
    assert ST.pearson(concentrated) == pytest.approx(200 * 77) and ST.p_value(concentrated) < 1e-300


def test_erwartungswert_der_pearson_statistik_ueber_alle_folgen():
    # Handbeispiel mit fünf Lösungen: E[X^2] = (Z - 1) + (N - 1) * D, D = 5 * 11/54 - 1 = 1/54
    p = [Fraction(1, 6), Fraction(1, 6), Fraction(2, 9), Fraction(2, 9), Fraction(2, 9)]
    d = 5 * sum(x * x for x in p) - 1
    assert d == Fraction(1, 54)
    n = 3
    total = Fraction(0)
    for draws in itertools.product(range(5), repeat=n):
        probability = math.prod((p[i] for i in draws), start=Fraction(1))
        total += probability * sum((draws.count(i) - Fraction(n, 5)) ** 2 / Fraction(n, 5) for i in range(5))
    assert total == 4 + 2 * d
    assert ST.divergence([float(x) for x in p]) == pytest.approx(1 / 54)


@pytest.mark.parametrize("z", [5, 78, 352])
@pytest.mark.parametrize("n", C.N_OPTIONS)
def test_binomialverteilung_und_punktweises_band_gegen_scipy(z, n):
    pmf = ST.binomial_pmf(n, 1 / z)
    assert np.abs(pmf - stats.binom.pmf(np.arange(n + 1), n, 1 / z)).max() < 1e-11
    low, high = ST.noise_band(n, z)
    assert low == stats.binom.ppf(0.005, n, 1 / z) and high == stats.binom.isf(0.005, n, 1 / z)
    covered = stats.binom.cdf(high, n, 1 / z) - stats.binom.cdf(low - 1, n, 1 / z)
    assert covered >= 0.99


@pytest.mark.parametrize("z,n", [(78, 200), (78, 780), (78, 7800), (352, 200)])
def test_erwarteter_abstand_einer_fairen_ziehung(z, n):
    k = np.arange(n + 1)
    by_scipy = 0.5 * z * float(np.sum(stats.binom.pmf(k, n, 1 / z) * np.abs(k / n - 1 / z)))
    assert ST.fair_expected_tv(z, n) == pytest.approx(by_scipy, rel=1e-10)
    rng = np.random.default_rng(5)
    played = (0.5 * np.abs(rng.multinomial(n, np.full(z, 1 / z), size=4000) / n - 1 / z).sum(axis=1)).mean()
    assert ST.fair_expected_tv(z, n) == pytest.approx(played, rel=0.01)


def test_totalvariationsabstand_als_groesste_ereignisdifferenz():
    p = np.array([0.4, 0.3, 0.2, 0.1])
    best = max(abs(sum(p[list(s)]) - len(s) / 4) for r in range(5) for s in itertools.combinations(range(4), r))
    assert ST.tv(p) == pytest.approx(best) and ST.tv(p) == pytest.approx(0.2)
    assert ST.max_ratio(p) == pytest.approx(1.6) and ST.min_ratio(p) == pytest.approx(0.4)
    assert ST.sample_tv([4, 3, 2, 1]) == pytest.approx(0.2)


def test_feste_sortierung_nach_berechneter_wahrscheinlichkeit_dann_bitfolge():
    p = [0.2, 0.3, 0.2 + 1e-15, 0.3 - 1e-15]
    assert list(ST.display_order(p, ["d", "c", "a", "b"])) == [3, 1, 2, 0]
    assert list(ST.display_order([0.25] * 4, ["1", "0", "3", "2"])) == [1, 0, 3, 2]
