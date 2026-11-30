"""Maße für Verteilungen und Stichproben, ohne scipy (die Gegenprobe mit scipy steht in tests/test_oracle_statistik.py).

Totalvariationsabstand, größtes und kleinstes Verhältnis zur Gleichverteilung, Pearson-Statistik mit Chi-Quadrat-Verteilung, die nötige
Zahl von Ziehungen über die nichtzentrale Chi-Quadrat-Verteilung (Näherung), das punktweise Rauschband aus der Binomialverteilung und
der erwartete Abstand einer fairen Stichprobe als exakte Binomialsumme."""

import math

import numpy as np

ALPHA = 0.01          # Schwelle des Tests
TARGET_POWER = 0.8    # Trefferchance, für die die nötige Ziehungszahl angegeben wird
FAIR_TOL = 1e-9       # „berechnet fair“: max |p * Z - 1| darunter; auch „höchstens so weit auseinander“


def tv(p) -> float:
    """Abstand zur Gleichverteilung: der Anteil der Wahrscheinlichkeitsmasse, der anders verteilt werden müsste."""
    p = np.asarray(p, dtype=float)
    return float(0.5 * np.abs(p - 1.0 / len(p)).sum())


def max_ratio(p) -> float:
    """Häufigste Lösung im Verhältnis zur fairen Häufigkeit 1/Z."""
    return float(np.max(p) * len(p))


def min_ratio(p) -> float:
    return float(np.min(p) * len(p))


def is_fair(p) -> bool:
    return bool(np.max(np.abs(np.asarray(p) * len(p) - 1.0)) < FAIR_TOL)


def divergence(p) -> float:
    """D = Z * Summe p^2 - 1 (Chi-Quadrat-Abstand zur Gleichverteilung)."""
    p = np.asarray(p, dtype=float)
    z = len(p)
    return float(z * np.sum((p - 1.0 / z) ** 2))


def pearson(counts) -> float:
    """Pearson-Statistik gegen die Gleichverteilung über alle Lösungen."""
    counts = np.asarray(counts, dtype=float)
    expected = counts.sum() / len(counts)
    return float(np.sum((counts - expected) ** 2) / expected)


# --- Chi-Quadrat-Verteilung ------------------------------------------------------------------------------------------------------------


def _gamma_series(a: float, x: float) -> float:
    """Untere regularisierte Gammafunktion P(a, x) als Reihe (für x < a + 1)."""
    term = total = 1.0 / a
    denom = a
    for _ in range(10_000):
        denom += 1.0
        term *= x / denom
        total += term
        if term < total * 1e-16:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_fraction(a: float, x: float) -> float:
    """Obere regularisierte Gammafunktion Q(a, x) als Kettenbruch (für x >= a + 1), Verfahren von Lentz."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h * math.exp(-x + a * math.log(x) - math.lgamma(a))


def gamma_upper(a: float, x: float) -> float:
    """Q(a, x), obere regularisierte unvollständige Gammafunktion."""
    if x <= 0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gamma_series(a, x)
    return _gamma_fraction(a, x)


def chi2_sf(x: float, df: int) -> float:
    """P(Chi-Quadrat mit df Freiheitsgraden > x)."""
    return gamma_upper(df / 2.0, x / 2.0)


def chi2_isf(prob: float, df: int) -> float:
    """Schwelle x mit chi2_sf(x, df) = prob (Intervallhalbierung)."""
    lo, hi = 0.0, float(df) + 10.0
    while chi2_sf(hi, df) > prob:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if chi2_sf(mid, df) > prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ncx2_sf(x: float, df: int, noncentrality: float) -> float:
    """Nichtzentrale Chi-Quadrat-Verteilung als Poisson-Mischung zentraler: Summe_j Poi(j; nc/2) * chi2_sf(x, df + 2j)."""
    if noncentrality <= 0:
        return chi2_sf(x, df)
    half = noncentrality / 2.0
    spread = 12.0 * math.sqrt(half) + 30.0
    first = max(0, int(half - spread))
    last = int(half + spread)
    a = df / 2.0 + first
    q = gamma_upper(a, x / 2.0)
    # Rekursion Q(a + 1, y) = Q(a, y) + y^a e^-y / Gamma(a + 1)
    log_y = math.log(x / 2.0)
    total = weight_sum = 0.0
    for j in range(first, last + 1):
        weight = math.exp(-half + j * math.log(half) - math.lgamma(j + 1))
        total += weight * min(q, 1.0)
        weight_sum += weight
        q += math.exp(a * log_y - x / 2.0 - math.lgamma(a + 1.0))
        a += 1.0
    # der nicht summierte Rand der Poisson-Verteilung hat vernachlässigbares Gewicht
    return min(1.0, total / weight_sum)


def p_value(counts) -> float:
    return chi2_sf(pearson(counts), len(counts) - 1)


def power(n_draws: int, p) -> float:
    """Trefferchance des Tests bei n_draws Ziehungen aus p (Näherung über die nichtzentrale Verteilung, Nichtzentralität N * D)."""
    z = len(p)
    d = divergence(p)
    if is_fair(p):
        return ALPHA
    return ncx2_sf(chi2_isf(ALPHA, z - 1), z - 1, n_draws * d)


def needed_draws(p) -> float:
    """Zahl der Ziehungen für TARGET_POWER Trefferchance (Näherung); unendlich, wenn p berechnet fair ist."""
    if is_fair(p):
        return math.inf
    z = len(p)
    crit = chi2_isf(ALPHA, z - 1)
    d = divergence(p)
    lo, hi = 0.0, 1.0
    while ncx2_sf(crit, z - 1, hi) < TARGET_POWER:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ncx2_sf(crit, z - 1, mid) < TARGET_POWER:
            lo = mid
        else:
            hi = mid
    return hi / d


# --- Faire Ziehung: Rauschen ------------------------------------------------------------------------------------------------------------


def binomial_pmf(n: int, q: float) -> np.ndarray:
    """P(Bin(n, q) = k) für k = 0..n, über Logarithmen."""
    k = np.arange(1, n + 1, dtype=float)
    log_ratio = np.log((n - k + 1.0) / k) + math.log(q) - math.log1p(-q)
    log_pmf = np.concatenate([[n * math.log1p(-q)], n * math.log1p(-q) + np.cumsum(log_ratio)])
    pmf = np.exp(log_pmf)
    return pmf / pmf.sum()


def noise_band(n_draws: int, z: int, level: float = 0.99) -> tuple[int, int]:
    """Punktweises Band einer fairen Ziehung: Häufigkeit EINER Lösung liegt mit mindestens `level` zwischen lo und hi."""
    cdf = np.cumsum(binomial_pmf(n_draws, 1.0 / z))
    tail = (1.0 - level) / 2.0
    lo = int(np.searchsorted(cdf, tail, side="left"))
    hi = int(np.searchsorted(cdf, 1.0 - tail, side="left"))
    return lo, hi


def fair_expected_tv(z: int, n_draws: int) -> float:
    """Erwarteter Abstand der BEOBACHTETEN Häufigkeiten einer fairen Ziehung: Z/2 * E|Bin(N, 1/Z)/N - 1/Z| (exakte Summe)."""
    pmf = binomial_pmf(n_draws, 1.0 / z)
    k = np.arange(n_draws + 1, dtype=float)
    return float(0.5 * z * np.sum(pmf * np.abs(k / n_draws - 1.0 / z)))


def sample_tv(counts) -> float:
    counts = np.asarray(counts, dtype=float)
    return tv(counts / counts.sum())


def display_order(p, keys) -> np.ndarray:
    """Feste Sortierung der Balken: nach berechneter Wahrscheinlichkeit absteigend; höchstens 1e-11 auseinander gilt als Gleichstand,
    dann entscheidet der Schlüssel (Bitfolge der Lösung). Nie nach beobachteter Häufigkeit."""
    p = np.asarray(p, dtype=float)
    by_value = sorted(range(len(p)), key=lambda i: -p[i])
    out: list[int] = []
    block: list[int] = []
    for i in by_value:
        if block and p[block[-1]] - p[i] > 1e-11:
            out += sorted(block, key=lambda k: keys[k])
            block = []
        block.append(i)
    out += sorted(block, key=lambda k: keys[k])
    return np.array(out, dtype=np.int64)
