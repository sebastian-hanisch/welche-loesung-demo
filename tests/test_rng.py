"""Zufall: wlo_rng.py ist die unveränderte Kopie der Vorlage; der vektorisierte Baustein liefert dieselbe Folge."""

from pathlib import Path

import numpy as np
import pytest

from wlo_rng import SplitMix64
from wlo_vecrng import VecSplitMix64

TEMPLATE = Path(__file__).resolve().parent.parent.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def test_kopie_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    if not TEMPLATE.exists():
        pytest.skip("Vorlage liegt nur neben dem Demo-Ordner, nicht in der CI")
    own = Path(__file__).resolve().parent.parent / "wlo_rng.py"
    assert own.read_text(encoding="utf-8").splitlines() == TEMPLATE.read_text(encoding="utf-8").splitlines()


def test_bekannte_werte_von_splitmix64():
    # veröffentlichte Referenzfolge von SplitMix64 mit Startzustand 0
    rng = SplitMix64(0)
    assert [rng.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


@pytest.mark.parametrize("seed", [0, 1, 7, 999999, 2**63 + 5, 2**64 - 1])
def test_vektorisiert_gleich_vorlage_auch_ueber_blockgrenzen(seed):
    scalar, vector = SplitMix64(seed), VecSplitMix64(seed)
    for size in (1, 0, 5, 1000, 3, 64):
        block = vector.block(size)
        assert block.dtype == np.uint64
        assert [int(x) for x in block] == [scalar.next_u64() for _ in range(size)], (seed, size)
