"""Kennzahlen und Verdikte. Jedes Verdikt ist eine reine Funktion (Art, Text); die App ruft st.<Art>(Text)."""

import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

import wlo_chain as CH
import wlo_constants as C
import wlo_frozen as F
import wlo_instance as I
import wlo_sample as SA
import wlo_stats as ST
import wlo_symmetry as SY
import wlo_table as TB

SAME_TOL = ST.FAIR_TOL          # höchstens so weit auseinander (in Vielfachen von 1/Z bzw. im Abstand) gilt als gleich


# --- Zahlen auf Deutsch ----------------------------------------------------------------------------------------------------------------


def de(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def thousands(n: float) -> str:
    """Ganze Zahl mit geschütztem Leerzeichen als Tausendertrenner."""
    return f"{round(n):,}".replace(",", " ")


def percent(x: float, digits: int = 0) -> str:
    return f"{de(100 * x, digits)} %"


def rounded_draws(n: float, chosen: int | None = None) -> int:
    """Nötige Ziehungen auf zwei gültige Stellen (es ist eine Näherung). Reicht die gewählte Zahl `chosen` nicht, fiele die gerundete
    Zahl aber auf sie oder darunter, wird aufgerundet."""
    if n <= 0:
        return 0
    step = 10 ** max(int(math.floor(math.log10(n))) - 1, 0)
    value = int(round(n / step) * step)
    if chosen is not None and n > chosen >= value:
        value = int(math.ceil(n / step) * step)
    return value


def p_text(p: float) -> str:
    return "unter 0,0001" if p < 1e-4 else de(p, 4)


def fraction_text(p: float) -> str:
    f = Fraction(p).limit_denominator(1000)
    return f"{f.numerator}/{f.denominator}"


# --- Netz und Regeln ----------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Net:
    bed: str
    events: tuple
    viol: np.ndarray
    sol: np.ndarray
    keys: tuple                # Bitfolge je Lösung
    extremal: bool
    groups: np.ndarray         # Symmetriegruppe je Lösung

    @property
    def z(self) -> int:
        return len(self.sol)


@functools.lru_cache(maxsize=2)
def net(bed: str) -> Net:
    events = I.make_events(bed == C.BOTH)
    viol = CH.violation_table(I.N_STREETS, events)
    sol = CH.solutions(viol)
    groups = SY.orbits(sol, with_reverse=bed == C.BOTH)
    return Net(bed, events, viol, sol, tuple(I.bit_string(int(s)) for s in sol), CH.is_extremal(events, viol), groups)


@dataclass(frozen=True)
class RuleSpec:
    method: str
    list_name: str = C.DEFAULT_LIST
    list_seed: int = C.DEFAULT_LIST_SEED

    def canonical(self) -> "RuleSpec":
        """Nur was wirkt: ohne Liste zählen Listenname und Listen-Seed nicht, ohne „gemischt“ zählt der Listen-Seed nicht."""
        if self.method not in C.LIST_METHODS:
            return RuleSpec(self.method)
        return RuleSpec(self.method, self.list_name, self.list_seed if self.list_name == I.MIXED else C.DEFAULT_LIST_SEED)


def rule_label(spec: RuleSpec) -> str:
    spec = spec.canonical()
    if spec.method == C.RANDOM:
        return "zufällige Wahl"
    if spec.method == C.REJECTION:
        return "alles neu würfeln"
    name = C.LIST_LABELS[spec.list_name]
    if spec.list_name == I.MIXED:
        name = f"gemischt (Listen-Seed {spec.list_seed})"
    return f"{C.RULE_METHODS[spec.method]}: {name}"


def order_of(bed: str, spec: RuleSpec):
    """Die Liste als Folge von Ereignisnummern, bei „rückwärts“ von hinten; None, wenn die Regel keine Liste ist."""
    if spec.method not in C.LIST_METHODS:
        return None
    order = I.order_from_sequence(net(bed).events, I.list_sequence(spec.list_name, spec.list_seed))
    return order[::-1] if spec.method == C.BACKWARD else order


@functools.lru_cache(maxsize=48)
def _distribution(bed: str, spec: RuleSpec) -> CH.Distribution:
    nt = net(bed)
    if spec.method == C.REJECTION:
        return CH.rejection_distribution(I.N_STREETS, nt.viol)
    order = order_of(bed, spec)
    weights = CH.random_weights(nt.viol) if order is None else CH.list_weights(nt.viol, order)
    return CH.exact_distribution(I.N_STREETS, nt.events, weights, nt.viol)


def distribution(bed: str, spec: RuleSpec) -> CH.Distribution:
    return _distribution(bed, spec.canonical())


def draw_sample(bed: str, spec: RuleSpec, n: int, seed: int) -> SA.Sample:
    nt = net(bed)
    if spec.method == C.REJECTION:
        return SA.sample_rejection(I.N_STREETS, nt.sol, n, seed)
    return SA.sample_resampling(I.N_STREETS, nt.events, nt.viol, nt.sol, n, seed, order=order_of(bed, spec))


def rejection_bits(bed: str) -> float:
    return I.N_STREETS * I.N_STATES / net(bed).z


# --- Experiment 1 ------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    bed: str = C.BOTH
    method: str = C.RANDOM
    list_name: str = C.DEFAULT_LIST
    list_seed: int = C.DEFAULT_LIST_SEED
    n: int = C.DEFAULT_N
    seed: int = C.DEFAULT_SEED

    @property
    def spec(self) -> RuleSpec:
        return RuleSpec(self.method, self.list_name, self.list_seed).canonical()


@dataclass(frozen=True)
class Analysis:
    settings: Settings
    z: int
    extremal: bool
    p: np.ndarray               # berechnete Verteilung
    counts: np.ndarray          # gezogene Häufigkeiten
    tv: float
    max_ratio: float
    min_ratio: float
    fair: bool
    bits: float                 # erwartete gezogene Richtungen je Lösung
    resamplings: float
    sample_bits: float
    statistic: float
    p_value: float
    rejected: bool
    needed: float               # Ziehungen für 80 % Trefferchance (unendlich, wenn berechnet fair)
    power: float
    false_alarm: float          # gemessen bei fairer Ziehung mit Z und N
    sample_tv: float
    fair_sample_tv: float       # Erwartungswert einer fairen Ziehung
    fair_q975: float


def analyse(settings: Settings) -> Analysis:
    nt = net(settings.bed)
    dist = distribution(settings.bed, settings.spec)
    sample = draw_sample(settings.bed, settings.spec, settings.n, settings.seed)
    fair = ST.is_fair(dist.p)
    statistic = ST.pearson(sample.counts)
    p_value = ST.chi2_sf(statistic, nt.z - 1)
    noise = F.noise(nt.z, settings.n)
    return Analysis(settings, nt.z, nt.extremal, dist.p, sample.counts, ST.tv(dist.p), ST.max_ratio(dist.p), ST.min_ratio(dist.p), fair,
                    dist.bits, dist.resamplings, sample.mean_bits, statistic, p_value, p_value < ST.ALPHA,
                    ST.needed_draws(dist.p), ST.power(settings.n, dist.p), noise["fehlalarm"], ST.sample_tv(sample.counts),
                    ST.fair_expected_tv(nt.z, settings.n), noise["tv_q975"])


def power_text(power: float) -> str:
    """Trefferchance als Text; die Rundung darf weder hundert Prozent noch das knapp verfehlte Ziel ergeben."""
    if power > 0.999:
        return "über 99,9 %"
    if power > 0.99:
        return f"über {percent(0.99)}"
    if power < ST.TARGET_POWER and percent(power) == percent(ST.TARGET_POWER):
        return f"knapp unter {percent(ST.TARGET_POWER)}"
    return f"etwa {percent(power)}"


def miss_text(power: float) -> str:
    """Das Gegenstück zu `power_text`: Anteil der Läufe ohne Nachweis."""
    if power > 0.999:
        return f"weniger als {percent(0.001, 1)}"
    if power > 0.99:
        return f"weniger als {percent(0.01)}"
    return f"etwa {percent(1 - power)}"


def verdict_experiment1(a: Analysis) -> tuple[str, str]:
    """Vorrang: Verwerfen und Neuziehen ohne Alarm bei berechnet fair, dann Fehlalarm, dann die Fälle „berechnet schief“."""
    n = thousands(a.settings.n)
    if a.fair and not a.rejected:
        if a.settings.method == C.REJECTION:
            return "success", "**Fair nach Konstruktion.** Was zackt, ist Rauschen."
        reason = " (hier können zwei Ereignisse mit gemeinsamer Straße nicht zugleich eintreten)" if a.extremal else ""
        return "success", (f"**Kein Unterschied:** Jede der {a.z} Lösungen ist gleich wahrscheinlich{reason}. "
                           "Der Test findet in dieser Stichprobe keinen Widerspruch.")
    if a.fair:
        return "info", (f"**Fehlalarm:** Der Test schlägt an, obwohl die Rechnung fair sagt. Bei fairer Ziehung mit {a.z} Lösungen und {n} "
                        f"Ziehungen tat er das in der Messung in {de(100 * a.false_alarm, 1)} von 100 Läufen; dieser Zufalls-Seed gehört dazu. "
                        "Die Rechnung sagt fair.")
    if a.rejected:
        return "warning", (f"**Schief:** Abstand {de(a.tv)} (berechnet). Mit diesen {n} Ziehungen schlägt der Test an; die genäherte "
                           f"Trefferchance ist hier {power_text(a.power)}.")
    if a.settings.n < a.needed:
        return "warning", (f"**Schief (berechnet {de(a.tv)}), aber mit {n} Ziehungen hier nicht nachgewiesen.** Für 80 % Trefferchance "
                           f"braucht der Test etwa {thousands(rounded_draws(a.needed, a.settings.n))} Ziehungen; bei {n} ist sie "
                           f"{power_text(a.power)}. "
                           "Nicht nachgewiesen heißt nicht fair.")
    return "warning", (f"**Schief (berechnet {de(a.tv)}), aber in diesem Lauf nicht nachgewiesen.** Die genäherte Trefferchance bei {n} "
                       f"Ziehungen ist {power_text(a.power)}; dieser Lauf gehört zu den übrigen {miss_text(a.power)} ohne Nachweis. "
                       "Nicht nachgewiesen heißt nicht fair.")


def verdict_no_solution() -> tuple[str, str]:
    return "error", "**Keine Lösung:** Das Neuziehen liefe endlos."


def verdict_round_limit() -> tuple[str, str]:
    return "error", (f"**Abgebrochen:** Mindestens eine Ziehung war nach {thousands(SA.MAX_ROUNDS)} Neuziehungen nicht fertig. "
                     "Für diese Einstellung zeigt die Seite keine Stichprobe.")


def verdict_trap(a: Analysis) -> tuple[str, str]:
    """Die Falle: der Abstand der Stichprobe allein. Maßgeblich für das Urteil bleibt der Test."""
    lead = (f"**Abstand in der Stichprobe: beobachtet {de(a.sample_tv)}.** Eine **faire** Stichprobe mit {thousands(a.settings.n)} Ziehungen "
            f"zeigt bei {a.z} Lösungen im Mittel {de(a.fair_sample_tv)}. ")
    if a.sample_tv <= a.fair_q975:
        return "info", lead + (f"Der beobachtete Wert liegt innerhalb der 97,5-%-Grenze der fairen Ziehung ({de(a.fair_q975)}): am Abstand "
                               "allein ist er davon nicht zu unterscheiden. Maßgeblich für das Urteil bleibt der Test.")
    return "info", lead + (f"Der beobachtete Wert ist größer als bei fairer Ziehung üblich (97,5-%-Grenze {de(a.fair_q975)}). "
                           "Maßgeblich für das Urteil bleibt der Test.")


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------


def same_distribution(p1, p2) -> bool:
    return bool(np.max(np.abs(np.asarray(p1) - np.asarray(p2))) * len(p1) <= SAME_TOL)


def top_solutions(p) -> set[int]:
    p = np.asarray(p)
    return {int(i) for i in np.flatnonzero(p >= p.max() - 1e-11)}


def verdict_experiment2(bed: str, spec1: RuleSpec, spec2: RuleSpec, p1, p2) -> tuple[str, str]:
    s1, s2 = spec1.canonical(), spec2.canonical()
    if bed == C.EXIT_ONLY:
        if not same_distribution(p1, p2):
            return "error", "**Programmfehler:** Mit nur der Ausfahrt-Bedingung müssten beide Regeln dieselbe Verteilung geben."
        return "success", "**Hier ändert die Regel nichts:** beide Regeln, dieselbe Verteilung."
    if same_distribution(p1, p2):
        if s1 == s2:
            return "info", "**Beide Male dieselbe Regel.**"
        if s1.method in C.LIST_METHODS and s2.method in C.LIST_METHODS:
            return "info", "**Zwei verschiedene Listen, dieselbe Verteilung:** hier kommt es auf den umsortierten Teil nicht an."
        return "info", "**Zwei verschiedene Regeln, dieselbe Verteilung.**"
    t1, t2 = ST.tv(p1), ST.tv(p2)
    if abs(t1 - t2) <= SAME_TOL:
        front = " Auch die häufigsten Lösungen sind nicht dieselben." if top_solutions(p1) != top_solutions(p2) else ""
        return "warning", f"**Gleich weit von fair ({de(t1, 4)}), aber einzelne Lösungen kommen verschieden oft.**{front}"
    return "warning", f"**Regel 1 liegt bei {de(t1, 4)}, Regel 2 bei {de(t2, 4)}** (Abstand zur Gleichverteilung)."


def mixed_comparison_text() -> str:
    """Wie oft eine gemischte Liste (alle 18 Ereignisse) fairer war als die zufällige Wahl, über alle drei Stichproben."""
    samples = F.list_samples()
    counts = [s["fairer_als_zufaellig"] for s in samples]
    size = samples[0]["zahl"]
    found = ", ".join(str(c) for c in counts[:-1]) + f" und {counts[-1]}"
    if all(100 * c < size for c in counts):
        return (f"von den gemischten Listen aller 18 Ereignisse gelang das in jeder von drei Stichproben weniger als 1 von 100 "
                f"({found} von je {thousands(size)})")
    return f"von den gemischten Listen aller 18 Ereignisse gelang das in drei Stichproben {found} von je {thousands(size)}"


def list_note(bed: str, p_rule, p_random) -> str:
    """Zusatzzeile je Regel mit Liste: Vergleich mit der zufälligen Wahl im Abstand. Ist die Liste im Abstand fairer, ihre seltenste
    Lösung aber seltener, steht das dabei."""
    tv_rule, tv_random = ST.tv(p_rule), ST.tv(p_random)
    if abs(tv_rule - tv_random) <= SAME_TOL:
        return "So weit von fair wie die zufällige Wahl."
    if tv_rule < tv_random:
        extra = f"; {mixed_comparison_text()}" if bed == C.BOTH else ""
        text = f"Im Abstand fairer als die zufällige Wahl ({de(tv_rule, 4)} < {de(tv_random, 4)}{extra})."
        low, low_random = ST.min_ratio(p_rule), ST.min_ratio(p_random)
        if low < low_random - SAME_TOL:
            text += f" Ihre seltenste Lösung kommt aber seltener ({de(low)}- gegen {de(low_random)}-mal fair)."
        return text
    return f"Im Abstand schiefer als die zufällige Wahl ({de(tv_rule, 4)} > {de(tv_random, 4)})."


def largest_ratio(p1, p2) -> float:
    """Dieselbe Lösung: größtes Verhältnis Regel 1 / Regel 2."""
    return float(np.max(np.asarray(p1) / np.asarray(p2)))


# --- Experiment 3 ------------------------------------------------------------------------------------------------------------------------------


def table_run(bed: str, spec: RuleSpec, table_number: int, seed: int) -> TB.Run:
    nt = net(bed)
    order = order_of(bed, spec)
    chooser = TB.choice_stream(seed, table_number) if order is None else None
    return TB.run_on_table(nt.events, TB.Table(table_number), order, chooser)


def verdict_experiment3(bed: str, spec1: RuleSpec, spec2: RuleSpec, run1: TB.Run, run2: TB.Run) -> tuple[str, str]:
    if run1.n_resamplings == 0 and run2.n_resamplings == 0:
        return "info", "**Der Startwurf ist schon eine Lösung.** Keine Regel kommt zum Zug."
    if spec1.canonical() == spec2.canonical():
        return "info", "**Zweimal dieselbe Regel, also derselbe Lauf.**"
    same = run1.result == run2.result
    if bed == C.EXIT_ONLY:
        if not same or run1.resampled != run2.resampled:
            return "error", "**Programmfehler:** Mit nur der Ausfahrt-Bedingung müssten beide Läufe gleich enden."
        return "success", "**Dieselbe Lösung nach denselben Neuziehungen,** nur in anderer Folge oder derselben. Das muss so sein."
    if not same:
        return "warning", "**Gleiche Würfel, andere Lösung.**"
    return "info", "**Bei dieser Tabelle dieselbe Lösung.** Das sagt nichts über die Verteilung."


def dice_share(key: str) -> tuple[float, float]:
    """Anteil der Tabellen mit anderer Lösung als „Zeile für Zeile vorwärts“ und sein Standardfehler (eingefroren)."""
    cell = F.data()["wuerfel"]["beide"]
    share = cell["andere_loesung"][key] / cell["tabellen"]
    return share, math.sqrt(share * (1 - share) / cell["tabellen"])


def dice_sentence() -> str:
    share, se = dice_share("rueckwaerts")
    tables = F.data()["wuerfel"]["beide"]["tabellen"]
    return ("Mit beiden Verboten sind „Zeile für Zeile“ vorwärts und rückwärts gleich weit von fair (Spiegelbilder) und liefern auf "
            f"denselben Würfeln in rund {percent(share)} der Tabellen Verschiedenes ({thousands(tables)} Tabellen, Standardfehler "
            f"{de(100 * se, 1)} Prozentpunkte).")


# --- Experiment 4 ------------------------------------------------------------------------------------------------------------------------------


def group_order(bed: str) -> list[int]:
    """Feste Folge der Gruppen für alle Regeln: nach dem Gruppenmittel der zufälligen Wahl absteigend, Gleichstand nach der kleinsten
    Bitfolge in der Gruppe."""
    nt = net(bed)
    p = distribution(bed, RuleSpec(C.RANDOM)).p
    n_groups = int(nt.groups.max()) + 1
    means = [float(p[nt.groups == g].mean()) for g in range(n_groups)]
    first_key = [min(nt.keys[i] for i in np.flatnonzero(nt.groups == g)) for g in range(n_groups)]
    ranked = sorted(range(n_groups), key=lambda g: -means[g])
    out: list[int] = []
    block: list[int] = []
    for g in ranked:
        if block and means[block[-1]] - means[g] > 1e-11:
            out += sorted(block, key=lambda k: first_key[k])
            block = []
        block.append(g)
    return out + sorted(block, key=lambda k: first_key[k])


@functools.lru_cache(maxsize=2)
def symmetry_perms(bed: str):
    """Drehen/Spiegeln und, wenn beides verboten ist, „Pfeile umdrehen“ als Permutationen der Lösungen."""
    nt = net(bed)
    dihedral = SY.solution_permutations(nt.sol, with_reverse=False)
    reverse = SY.solution_permutations(nt.sol, with_reverse=True, only_reverse=True) if bed == C.BOTH else []
    return dihedral, reverse


def symmetry_class(bed: str, p) -> str:
    """'flach' (alle gleich), 'gruppen' (in jeder Gruppe gleich), 'blockartig' (gleich unter Drehen und Spiegeln, nicht beim Umdrehen)
    oder 'geteilt'."""
    p = np.asarray(p) * len(p)
    if np.ptp(p) <= SAME_TOL:
        return "flach"
    dihedral, reverse = symmetry_perms(bed)
    if SY.invariant(p, dihedral, SAME_TOL):
        if SY.invariant(p, reverse, SAME_TOL):
            return "gruppen"
        return "blockartig"
    return "geteilt"


def verdict_experiment4(bed: str, p) -> tuple[str, str]:
    kind = symmetry_class(bed, p)
    if kind == "flach":
        return "success", "**Alle Lösungen gleich häufig;** die Gruppen sagen nichts."
    if kind == "gruppen":
        return "info", ("**Drehen, Spiegeln und Pfeile umdrehen ändern nichts.** Die Unterschiede liegen zwischen den Gruppen.")
    if kind == "blockartig":
        return "warning", "**Unter Drehen und Spiegeln sind die Häufigkeiten gleich, beim Umdrehen aller Pfeile nicht.**"
    return "warning", ("**Die Liste teilt Gruppen auf:** Lösungen, die durch Drehen, Spiegeln oder Pfeile umdrehen auseinander hervorgehen, "
                       "sind verschieden häufig.")


# --- Kernfragen --------------------------------------------------------------------------------------------------------------------------------


def question_fair(a: Analysis) -> tuple[str, str]:
    if a.fair:
        return "success", f"**Ja, berechnet:** jede der {a.z} Lösungen kommt mit Wahrscheinlichkeit 1/{a.z}."
    return "warning", (f"**Nein:** Abstand {de(a.tv)} zur Gleichverteilung. Die häufigste Lösung kommt {de(a.max_ratio, 2)}-mal so oft wie "
                       f"fair, die seltenste {de(a.min_ratio, 2)}-mal.")


def question_list(bed: str) -> tuple[str, str]:
    if bed == C.EXIT_ONLY:
        return "success", ("**Nein, nicht mit nur der Ausfahrt-Bedingung:** Zwei Ereignisse mit gemeinsamer Straße können nicht zugleich "
                           "eintreten, und jede Reihenfolge gibt dieselbe Verteilung.")
    sample = F.list_samples()[0]
    return "warning", (f"**Ja:** In einer Stichprobe von {thousands(sample['zahl'])} gemischten Listen lag der Abstand zwischen "
                       f"{de(sample['min'])} und {de(sample['max'])} (Median {de(sample['median'])}); die zufällige Wahl liegt bei "
                       f"{de(F.data()['listen']['tv_zufaellige_wahl'])}.")


def question_enough(a: Analysis) -> tuple[str, str]:
    n = thousands(a.settings.n)
    if a.fair:
        return "info", (f"**Es gibt nichts zu sehen:** Die Verteilung ist berechnet fair. Der Test schlägt bei fairer Ziehung trotzdem "
                        f"ab und zu an (hier gemessen: {de(100 * a.false_alarm, 1)} von 100 Läufen).")
    if a.settings.n >= a.needed:
        return "success", (f"**Nach der Näherung ja:** Mit {n} Ziehungen ist die Trefferchance {power_text(a.power)}; für 80 % "
                           f"reichen etwa {thousands(rounded_draws(a.needed))}. Die Zahl setzt voraus, dass man alle Lösungen kennt.")
    return "warning", (f"**Nein:** Für 80 % Trefferchance braucht der Test nach der Näherung etwa "
                       f"{thousands(rounded_draws(a.needed, a.settings.n))} Ziehungen, nicht {n}.")


def question_cost(a: Analysis) -> tuple[str, str]:
    reject = rejection_bits(a.settings.bed)
    if a.settings.method == C.REJECTION:
        random_dist = distribution(a.settings.bed, RuleSpec(C.RANDOM))
        bits, resampling_fair = random_dist.bits, ST.is_fair(random_dist.p)
        name = "das Neuziehen mit zufälliger Wahl"
    else:
        bits, resampling_fair = a.bits, a.fair
        name = "das Neuziehen mit der gewählten Regel"
    others = (f"alle {thousands(I.N_STATES)} Zustände einmal prüfen und aus den {a.z} Lösungen gleichverteilt eine ziehen. Gezählt sind "
              "nur Würfe von Richtungen, weder das Prüfen noch der Zufall für die Auswahl.")
    if resampling_fair:
        return "info", (f"**Hier ist auch das Neuziehen exakt fair.** Gezogene Richtungen je Lösung im Mittel: {name} {de(bits, 1)}, "
                        f"alles neu würfeln {de(reject, 1)} (Faktor {de(reject / bits, 0)}). Ebenfalls exakt fair: {others}")
    return "info", (f"**Alles neu würfeln ist exakt fair** und braucht hier im Mittel {de(reject, 1)} gezogene Richtungen je Lösung; "
                    f"{name} {de(bits, 1)} (Faktor {de(reject / bits, 0)}), ist hier aber nicht fair. Ebenfalls exakt fair: {others}")


# --- Tabellen und Texte ------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _SmallEvent:
    mask: int
    bad: int


SMALL_EVENTS = (_SmallEvent(0b011, 0), _SmallEvent(0b110, 0))      # Variable 0 = a, 1 = b, 2 = c
SMALL_SOLUTIONS = ("010", "011", "101", "110", "111")


def small_example(order) -> dict:
    """Verteilung des Beispiels mit drei Schaltern, je Lösung als Text „abc“."""
    viol = CH.violation_table(3, SMALL_EVENTS)
    weights = CH.random_weights(viol) if order is None else CH.list_weights(viol, order)
    dist = CH.exact_distribution(3, SMALL_EVENTS, weights, viol, tol=1e-16)
    return {I.bit_string(int(s), 3): float(p) for s, p in zip(CH.solutions(viol), dist.p)}


def small_example_table(rules) -> str:
    head = "| Lösung abc | " + " | ".join(SMALL_SOLUTIONS) + " | Abstand |\n|" + "---|" * (len(SMALL_SOLUTIONS) + 2)
    lines = [head]
    for label, order in rules:
        d = small_example(order)
        distance = 0.5 * sum(abs(p - 1 / len(d)) for p in d.values())
        lines.append(f"| {label} | " + " | ".join(fraction_text(d[s]) for s in SMALL_SOLUTIONS) + f" | {fraction_text(distance)} |")
    return "\n".join(lines)


def sat_sentence(rows) -> str:
    total = sum(r["formeln"] for r in rows)
    skewed = sum(r["median_liste_schiefer"] for r in rows)
    fairer = sum(r["paare_fairer"] for r in rows)
    pairs = sum(r["paare"] for r in rows)
    subject = f"in jeder der {total} Formeln" if skewed == total else f"in {skewed} von {total} Formeln"
    return (f"Je Zeile {rows[0]['formeln']} Formeln mit mindestens zwei Lösungen und {pairs // total} gemischte Listen je Formel; Abstände "
            f"gemittelt über die Formeln. Die **mittlere Liste** (Median je Formel) liegt {subject} weiter von fair als die zufällige "
            f"Wahl, **nicht jede Liste**: {thousands(fairer)} von {thousands(pairs)} Paaren aus Formel und Liste sind fairer. Die "
            "Bedingung des Lokalitätslemmas ist für diese Formeln nicht geprüft.")


def street_name(street: int) -> str:
    a, b = I.EDGES[street]
    return f"{a} und {b}"


def street_arrow(street: int, value: int) -> str:
    a, b = I.EDGES[street]
    if b - a == 1:
        return "←" if value else "→"
    return "↑" if value else "↓"


def table_rows(run1: TB.Run, run2: TB.Run, table_number: int, step: int) -> list[dict]:
    """Die Würfeltabelle bis zum tiefsten benutzten Wurf, mit Zeiger je Regel im gewählten Schritt."""
    table = TB.Table(table_number)
    now1 = run1.steps[min(step, run1.n_resamplings)].pointers
    now2 = run2.steps[min(step, run2.n_resamplings)].pointers
    depth = max(max(run1.steps[-1].pointers), max(run2.steps[-1].pointers)) + 1
    rows = []
    for street in range(I.N_STREETS):
        row = {"Straße zwischen": street_name(street)}
        for k in range(depth):
            marks = ("①" if now1[street] == k else "") + ("②" if now2[street] == k else "")
            row[f"Wurf {k + 1}"] = street_arrow(street, table.value(street, k)) + (f" {marks}" if marks else "")
        rows.append(row)
    return rows


def event_text(ev_) -> str:
    return f"Kreuzung {ev_.node} ({I.KIND_LABEL[ev_.kind]})"


def step_text(events, run: TB.Run, step: int) -> str:
    now = run.steps[step]
    if now.chosen is None:
        word = "Neuziehung" if run.n_resamplings == 1 else "Neuziehungen"
        return f"**Lösung** nach {run.n_resamplings} {word}."
    listed = ", ".join(event_text(events[j]) for j in now.violated)
    return f"Schritt {step} von {run.n_resamplings}. Eingetreten: {listed}. **Neu gewürfelt wird:** {event_text(events[now.chosen])}."


DICE_LABELS = (("rueckwaerts", "Zeile für Zeile rückwärts"), ("gemischt_1", "gemischte Liste (Listen-Seed 1) vorwärts"),
               ("gemischt_7", "gemischte Liste (Listen-Seed 7) vorwärts"), ("zufaellig", "zufällige Wahl (Zufalls-Seed 1)"))


def dice_rows() -> list[dict]:
    """Eingefroren: gegen „Zeile für Zeile vorwärts“, je auf denselben Tabellen."""
    rows = []
    for key, label in DICE_LABELS:
        both = F.data()["wuerfel"]["beide"]
        single = F.data()["wuerfel"]["nur_ausfahrt"]
        rows.append({"Andere Regel (gegen „Zeile für Zeile“ vorwärts)": label,
                     "beide Verbote: andere Lösung": percent(both["andere_loesung"][key] / both["tabellen"], 1),
                     "beide Verbote: andere Neuziehungen": percent(both["andere_neuziehungen"][key] / both["tabellen"], 1),
                     "nur Ausfahrt: andere Lösung": percent(single["andere_loesung"][key] / single["tabellen"], 1)})
    return rows


def group_text(p, members) -> str:
    values = np.asarray(p)[members] * len(p)
    low, high = float(values.min()), float(values.max())
    if high - low <= SAME_TOL:
        return f"Ein Muster aus der Gruppe. {len(members)} Lösungen, jede {de(low)}-mal fair."
    return f"Ein Muster aus der Gruppe. {len(members)} Lösungen, zwischen {de(low)}- und {de(high)}-mal fair."


def greedy_caption(bed: str) -> str:
    """Die gierige Regel in der Vergleichstabelle: was an der Straßenfolge hängt (feste Folgen vorab gerechnet)."""
    key = "nur_ausfahrt" if bed == C.EXIT_ONLY else "beide"
    orders = F.data()["strassenfolgen"][key]
    text = ("Die gierige Regel belegt eine Straße nach der anderen mit einer noch erlaubten Richtung und beginnt bei einer Sackgasse von "
            f"vorn. „Nach Nummer“ ist eine von vielen festen Straßenfolgen: In {thousands(orders['folgen'])} zufällig gezogenen lag "
            f"ihr Abstand zwischen {de(orders['min'])} und {de(orders['max'])}. ")
    if bed == C.EXIT_ONLY:
        return text + "Das Neuziehen ist hier exakt fair, die gierige Regel in keiner dieser Folgen und auch nicht mit zufälliger Straße."
    random_tv = ST.tv(distribution(bed, RuleSpec(C.RANDOM)).p)
    above = sum(v > random_tv + SAME_TOL for v in orders["tv_je_folge"])
    share = f"allen {thousands(orders['folgen'])}" if above == orders["folgen"] else f"{thousands(above)} dieser"
    street = F.data()["gierig"][key]["zufaellige_strasse"]["tv"]
    word = "kleiner" if street < random_tv else "größer"
    return text + (f"Das Neuziehen mit zufälliger Wahl hat den Abstand {de(random_tv)}. In {share} festen Folgen ist die gierige Regel "
                   f"weiter von fair; mit zufällig gewählter nächster Straße ({de(street)}) ist ihr Abstand {word}.")


def limits_markdown() -> str:
    greedy = F.data()["gierig"]
    orders = F.data()["strassenfolgen"]
    return f"""
- Das **Lokalitätslemma** sagt unter seiner Bedingung, **dass es eine Lösung gibt**. Moser und Tardos zeigen dazu, wie viele Neuziehungen im Mittel **höchstens** nötig sind. Welche Lösung wie oft herauskommt, legt beides nicht fest. **Auf diesem Netz ist die übliche Form der Bedingung nicht erfüllt;** Shearers Bedingung, die in mehr Fällen gilt, ist mit nur der Ausfahrt-Bedingung erfüllt, mit beiden Verboten nicht. Dass das Neuziehen hier endet und wie oft jede Lösung kommt, ist für dieses Netz ausgerechnet.
- Gemessen ist **ein** Netz mit 12 Straßen. Bei der 3-SAT-Tabelle ist die Bedingung des Lemmas nicht geprüft. Dass zwei Ereignisse mit gemeinsamer Straße nicht zugleich eintreten können, **reicht** bei gleichen Münzchancen für gleiche Häufigkeit, ist aber **nicht nötig:** Auf einem Ring aus vier Straßen mit beiden Verboten können solche Ereignisse zugleich eintreten, und die zufällige Wahl gibt trotzdem beide Lösungen gleich oft aus (aus Symmetrie).
- **Zum bloßen Ziehen wird das Neuziehen auf diesem Netz nicht gebraucht:** Aufzählen oder alles neu würfeln ist hier exakt fair. Aufzählen geht nicht mehr, wenn die Zustände zu viele werden, und alles neu würfeln wird teuer, wenn Lösungen unter allen Zuständen selten sind (beides hier nicht nachgerechnet). Guo, Jerrum und Liu geben ein allgemeines exaktes Verfahren an; in der Einleitung schreiben sie, dass schon näherungsweises Ziehen unter Bedingungen NP-schwer sein kann, die stärker sind als die des Lemmas.
- Die **gierige Regel** ist mal fairer als das Neuziehen mit zufälliger Wahl, mal nicht. Mit zufällig gewählter nächster Straße liegt sie mit beiden Verboten bei {de(greedy['beide']['zufaellige_strasse']['tv'])}, mit nur der Ausfahrt-Bedingung bei {de(greedy['nur_ausfahrt']['zufaellige_strasse']['tv'])}, wo das Neuziehen exakt fair ist. Mit den Straßen in der Reihenfolge ihrer Nummern liegt sie bei {de(greedy['beide']['strassen_der_reihe_nach']['tv'])} und {de(greedy['nur_ausfahrt']['strassen_der_reihe_nach']['tv'])}; in {thousands(orders['beide']['folgen'])} zufällig gezogenen festen Folgen lag sie mit beiden Verboten zwischen {de(orders['beide']['min'])} und {de(orders['beide']['max'])}, mit nur der Ausfahrt-Bedingung zwischen {de(orders['nur_ausfahrt']['min'])} und {de(orders['nur_ausfahrt']['max'])}.
- „Ausfahrt und Einfahrt“ heißt **nicht allgemein** „jede Kreuzung erreicht jede“: Auf 2 × 3 und 3 × 3 Kreuzungen gilt das für alle Lösungen (6 von 6, 78 von 78), auf 3 × 4 nur für 1 014 von 1 214.
"""


# --- Vergleichstabelle -------------------------------------------------------------------------------------------------------------------------


def comparison_rows(settings: Settings) -> list[dict]:
    """Abstand und Aufwand je Verfahren: Verwerfen, zufällige Wahl, gewählte Liste, mittlere gemischte Liste, gierige Regel."""
    bed = settings.bed
    random_dist = distribution(bed, RuleSpec(C.RANDOM))
    rows = [
        {"verfahren": "Alles neu würfeln (Verwerfen)", "tv": 0.0, "aufwand": de(rejection_bits(bed), 1)},
        {"verfahren": "Neuziehen, zufällige Wahl", "tv": ST.tv(random_dist.p), "aufwand": de(random_dist.bits, 1)},
    ]
    if settings.method in C.LIST_METHODS:
        d = distribution(bed, settings.spec)
        rows.append({"verfahren": f"Neuziehen, {rule_label(settings.spec)} (gewählt)", "tv": ST.tv(d.p), "aufwand": de(d.bits, 1)})
    if bed == C.BOTH:
        sample = F.list_samples()[0]
        rows.append({"verfahren": f"Neuziehen, gemischte Liste (Median von {thousands(sample['zahl'])})", "tv": sample["median"],
                     "aufwand": f"{de(sample['median_gezogene_richtungen'], 1)} (Median)"})
    greedy = F.data()["gierig"]["nur_ausfahrt" if bed == C.EXIT_ONLY else "beide"]
    for key, label in (("zufaellige_strasse", "Gierige Regel, nächste Straße zufällig"),
                       ("strassen_der_reihe_nach", "Gierige Regel, Straßen nach Nummer (feste Folge)")):
        entry = greedy[key]
        rows.append({"verfahren": label, "tv": entry["tv"], "aufwand": f"höchstens {de(I.N_STREETS / entry['erfolg'], 1)}"})
    return rows
