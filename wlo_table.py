"""Neuziehtabelle: je Straße eine feste Folge von Würfen. Zwei Auswahlregeln laufen auf derselben Tabelle.

Wurf k aller 12 Straßen sind die unteren 12 Bit des k-ten Werts von SplitMix64 mit einem Seed aus der Tabellen-Nummer; die Tabelle ist
damit beliebig tief, und jede Regel sieht für jede Straße dieselbe Folge. Muss eine Regel eine Straße neu würfeln, nimmt sie deren
nächsten Wurf (ihr Zeiger rückt um eins). Die „zufällige Wahl“ hat für die Wahl des Ereignisses einen eigenen Strom."""

from dataclasses import dataclass

from wlo_rng import SplitMix64

TABLE_SEED_BASE = 0x7AB1E5_0000_0000
CHOICE_SEED_BASE = 0xC401CE_0000_0000
MAX_STEPS = 100_000


class Table:
    def __init__(self, number: int, n_vars: int = 12):
        self.number = number
        self.n_vars = n_vars
        self._rng = SplitMix64(TABLE_SEED_BASE + number)
        self._words: list[int] = []

    def word(self, k: int) -> int:
        """Der k-te Wurf aller Straßen (Bit e = Straße e)."""
        while len(self._words) <= k:
            self._words.append(self._rng.next_u64() & ((1 << self.n_vars) - 1))
        return self._words[k]

    def value(self, street: int, k: int) -> int:
        return (self.word(k) >> street) & 1


class FixedTable:
    """Tabelle aus vorgegebenen Folgen je Variable (für Handbeispiele und Tests)."""

    def __init__(self, rows):
        self.rows = [list(r) for r in rows]
        self.n_vars = len(self.rows)

    def value(self, variable: int, k: int) -> int:
        return self.rows[variable][k]


def choice_stream(seed: int, table_number: int) -> SplitMix64:
    """Eigener Strom für die Wahl bei „zufällige Wahl“, aus dem Zufalls-Seed und der Tabellen-Nummer."""
    return SplitMix64(CHOICE_SEED_BASE + seed * 1_000_003 + table_number)


@dataclass(frozen=True)
class Step:
    state: int
    pointers: tuple[int, ...]       # Wurf-Index je Variable, der gerade gilt
    violated: tuple[int, ...]       # eingetretene Ereignisse in diesem Zustand
    chosen: int | None              # Ereignis, das jetzt neu gewürfelt wird (None: fertig)


@dataclass(frozen=True)
class Run:
    steps: tuple[Step, ...]         # Startzustand und der Zustand nach jeder Neuziehung

    @property
    def result(self) -> int:
        return self.steps[-1].state

    @property
    def n_resamplings(self) -> int:
        return len(self.steps) - 1

    @property
    def resampled(self) -> tuple[int, ...]:
        """Mehrfachmenge der neu gewürfelten Ereignisse, sortiert."""
        return tuple(sorted(s.chosen for s in self.steps if s.chosen is not None))


class TableExhausted(RuntimeError):
    pass


def violated_events(events, state: int) -> tuple[int, ...]:
    return tuple(j for j, ev in enumerate(events) if state & ev.mask == ev.bad)


def choose(violated, order, chooser) -> int:
    """Auswahlregel: mit `order` das erste eingetretene der Liste, sonst gleichverteilt über `chooser`."""
    if order is not None:
        present = set(violated)
        return next(j for j in order if j in present)
    return violated[chooser.below(len(violated))]


def resample(state: int, pointers: list, mask: int, table) -> int:
    """Jede Variable des Ereignisses bekommt ihren nächsten Wurf aus der Tabelle."""
    for v in range(table.n_vars):
        if mask >> v & 1:
            pointers[v] += 1
            state = (state & ~(1 << v)) | (table.value(v, pointers[v]) << v)
    return state


def run_on_table(events, table, order=None, chooser=None, max_steps: int = MAX_STEPS) -> Run:
    """Ein Lauf des Neuziehens auf der Tabelle, Schritt für Schritt aufgezeichnet."""
    pointers = [0] * table.n_vars
    state = sum(table.value(v, 0) << v for v in range(table.n_vars))
    steps = []
    for _ in range(max_steps + 1):
        bad = violated_events(events, state)
        if not bad:
            steps.append(Step(state, tuple(pointers), bad, None))
            return Run(tuple(steps))
        j = choose(bad, order, chooser)
        steps.append(Step(state, tuple(pointers), bad, j))
        try:
            state = resample(state, pointers, events[j].mask, table)
        except IndexError as err:
            raise TableExhausted("die vorgegebene Tabelle reicht nicht") from err
    raise TableExhausted(f"nach {max_steps} Neuziehungen nicht fertig")
