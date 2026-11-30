"""Das Straßennetz (3 x 3 Kreuzungen, 12 Straßen), die schlechten Ereignisse und die benannten Listen.

Ein Zustand ist eine Zahl mit 12 Bit, je Straße eines. Straße e verbindet die Kreuzungen (a, b) mit a < b; Bit 0 heißt Pfeil a -> b,
Bit 1 heißt b -> a. Kreuzungen sind zeilenweise ab 0 nummeriert. Ein schlechtes Ereignis ist ein Paar (Maske, Muster): es ist
eingetreten, wenn `Zustand & Maske == Muster`."""

from dataclasses import dataclass

from wlo_rng import SplitMix64

ROWS = 3
COLS = 3
NODES = ROWS * COLS

NO_EXIT = "aus"      # Kreuzung ohne Ausfahrt (Senke)
NO_ENTRY = "ein"     # Kreuzung ohne Einfahrt (Quelle)
KIND_LABEL = {NO_EXIT: "keine Ausfahrt", NO_ENTRY: "keine Einfahrt"}


def grid_edges(rows: int, cols: int) -> tuple[tuple[int, int], ...]:
    """Straßen eines Gitters, je Kreuzung erst die nach rechts, dann die nach unten."""
    edges = []
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                edges.append((v, v + 1))
            if r + 1 < rows:
                edges.append((v, v + cols))
    return tuple(edges)


EDGES = grid_edges(ROWS, COLS)
N_STREETS = len(EDGES)
N_STATES = 1 << N_STREETS


@dataclass(frozen=True)
class Event:
    mask: int     # Bits der beteiligten Straßen
    bad: int      # Muster, bei dem das Ereignis eingetreten ist
    node: int
    kind: str     # NO_EXIT oder NO_ENTRY

    @property
    def key(self) -> tuple[int, str]:
        return (self.node, self.kind)


def node_event(node: int, kind: str, edges=EDGES) -> Event:
    """Ereignis an einer Kreuzung: bei NO_EXIT zeigen alle anliegenden Pfeile zur Kreuzung, bei NO_ENTRY alle von ihr weg."""
    mask = inward = 0
    for e, (a, b) in enumerate(edges):
        if node in (a, b):
            mask |= 1 << e
            # Muster „alle Pfeile zur Kreuzung“: liegt die Kreuzung bei a, muss der Pfeil b -> a sein (Bit 1)
            if node == a:
                inward |= 1 << e
    if kind == NO_EXIT:
        return Event(mask, inward, node, kind)
    if kind == NO_ENTRY:
        return Event(mask, mask ^ inward, node, kind)
    raise ValueError(f"unbekannte Art {kind!r}")


def make_events(both: bool, rows: int = ROWS, cols: int = COLS) -> tuple[Event, ...]:
    """Ereignisse des Netzes, nach Kreuzungen: je Kreuzung „keine Ausfahrt“ und, wenn `both`, danach „keine Einfahrt“."""
    edges = grid_edges(rows, cols)
    kinds = (NO_EXIT, NO_ENTRY) if both else (NO_EXIT,)
    return tuple(node_event(v, kind, edges) for v in range(rows * cols) for kind in kinds)


def arrows(state: int, edges=EDGES) -> tuple[tuple[int, int], ...]:
    """Die gerichteten Straßen eines Zustands als (von, nach)."""
    return tuple((b, a) if (state >> e) & 1 else (a, b) for e, (a, b) in enumerate(edges))


def bit_string(state: int, n: int = N_STREETS) -> str:
    """Bitfolge einer Lösung, Straße 0 zuerst: der zweite Sortierschlüssel (plattformfest)."""
    return "".join("1" if (state >> e) & 1 else "0" for e in range(n))


# --- Benannte Listen als Folgen von (Kreuzung, Art) ---------------------------------------------------------------------------------------


def _node_wise(nodes, first: str, second: str) -> tuple[tuple[int, str], ...]:
    return tuple((v, kind) for v in nodes for kind in (first, second))


ROW_LIST = _node_wise(range(NODES), NO_EXIT, NO_ENTRY)                                   # Zeile für Zeile
COLUMN_LIST = _node_wise((0, 3, 6, 1, 4, 7, 2, 5, 8), NO_EXIT, NO_ENTRY)                  # Spalte für Spalte
EXITS_FIRST_LIST = tuple((v, NO_EXIT) for v in range(NODES)) + tuple((v, NO_ENTRY) for v in range(NODES))   # erst alle Senken

# „Von außen nach innen“ ist als Folge eingefroren (nach Ansicht der Werte ausgesucht): Ecken, Randmitten, Mitte,
# an jeder Kreuzung „keine Einfahrt“ vor „keine Ausfahrt“. Nicht über den Namen neu erzeugen.
OUTSIDE_IN_LIST = (
    (8, "ein"), (8, "aus"), (6, "ein"), (6, "aus"), (2, "ein"), (2, "aus"), (0, "ein"), (0, "aus"),
    (7, "ein"), (7, "aus"), (5, "ein"), (5, "aus"), (3, "ein"), (3, "aus"), (1, "ein"), (1, "aus"),
    (4, "ein"), (4, "aus"),
)

EXITS_FIRST_COLUMN_LIST = tuple(sorted(EXITS_FIRST_LIST, key=lambda e: (e[1] != NO_EXIT, e[0] % COLS, e[0] // COLS)))
# zweite Blockliste: dieselben zwei Blöcke, in jedem Block die Kreuzungen spaltenweise

NAMED_LISTS = {"zeile": ROW_LIST, "spalte": COLUMN_LIST, "senken": EXITS_FIRST_LIST, "senken_spalte": EXITS_FIRST_COLUMN_LIST,
               "aussen": OUTSIDE_IN_LIST}
BLOCK_LISTS = ("senken", "senken_spalte")
MIXED = "gemischt"
LIST_NAMES = (*NAMED_LISTS, MIXED)


def mixed_list(seed: int) -> tuple[tuple[int, str], ...]:
    """Alle 18 Ereignisse gemischt (Fisher-Yates mit SplitMix64 und dem Listen-Seed)."""
    items = list(ROW_LIST)
    SplitMix64(seed).shuffle(items)
    return tuple(items)


def list_sequence(name: str, list_seed: int = 1) -> tuple[tuple[int, str], ...]:
    """Die Liste mit allen 18 Einträgen."""
    if name == MIXED:
        return mixed_list(list_seed)
    return NAMED_LISTS[name]


def order_from_sequence(events, sequence) -> tuple[int, ...]:
    """Liste als Folge von Ereignisnummern. Einträge, die es unter der Bedingung nicht gibt („keine Einfahrt“), fallen weg;
    die Reihenfolge der übrigen bleibt."""
    index = {ev.key: j for j, ev in enumerate(events)}
    order = tuple(index[key] for key in sequence if key in index)
    if sorted(order) != list(range(len(events))):
        raise ValueError("die Liste enthält nicht jedes Ereignis genau einmal")
    return order
