"""Vektorisierter SplitMix64: dieselbe Folge wie `wlo_rng.SplitMix64`, aber blockweise als numpy-Array.

Der Zustand von SplitMix64 wächst je Zug um eine feste Zahl; der i-te Wert eines Blocks hängt deshalb nur an i und lässt sich ohne Schleife
rechnen. numpy rechnet mit uint64 modulo 2^64, genau wie die Vorlage mit ihrer Maske. Der Gleichheitstest steht in tests/test_rng.py."""

import numpy as np

from wlo_rng import MASK

_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


class VecSplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK

    def block(self, n: int) -> np.ndarray:
        """Die nächsten n 64-Bit-Werte der Folge (uint64)."""
        if n <= 0:
            return np.empty(0, dtype=np.uint64)
        steps = np.arange(1, n + 1, dtype=np.uint64)
        z = np.uint64(self.state) + steps * _GAMMA
        self.state = (self.state + n * 0x9E3779B97F4A7C15) & MASK
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))
