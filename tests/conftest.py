"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird."""

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@dataclass(frozen=True)
class Ev:
    mask: int
    bad: int


# Drei Schalter a (Bit 0), b (Bit 1), c (Bit 2).
# H1: verboten (a = 0 und b = 0) und (b = 0 und c = 0): beide zugleich bei 000, also nicht extremal. Lösungen 010, 011, 101, 110, 111.
H1 = (Ev(0b011, 0b000), Ev(0b110, 0b000))
# H2: verboten (a = 0 und b = 0) und (b = 1 und c = 0): schließen sich aus (b), also extremal. Lösungen 011, 100, 101, 111.
H2 = (Ev(0b011, 0b000), Ev(0b110, 0b010))


@pytest.fixture
def h1():
    return H1


@pytest.fixture
def h2():
    return H2
