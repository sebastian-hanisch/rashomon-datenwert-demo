"""Kopie-Test: Generator, Zufallsstrom, Rangmaße und Aufzählung sind Kopien (nicht Importe) und werden gegen feste Werte bzw. Quelltext-Hashes der Quellen gepinnt.

Quellen: verweilzeit-demo/vwz_generator.py (Funktionen und Konstanten; Werte aus dem Lauf der Quelle, 2026-11-19), sebastianhanisch-website/tools/templates/rng_splitmix64_exact.py,
erklaerung-verlaesslichkeit-demo/erv_rank.py und erv_exact.py (Kopie nach Stück 5a laut Bauordnung). Hash über den Quelltext, nicht ast.dump (hängt an der Python-Version)."""

import hashlib
from pathlib import Path

import pytest

import rsd_generator as G
from rsd_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent
HASHES = {
    "rsd_rng.py": "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f",
    "rsd_rank.py": "439e806328212606426d7308b8bd68d4cf970fd12949a7d186cfd9169f25075b",
    "rsd_exact.py": "e1549d9ce7e4e340c68aaf0d21d4e91eccf70d4e0237125bd5b5fcd6edb5bcf5",
    "rsd_generator.py": "bda79c2c6bdcb7aba9815f2dc4dddb0c93805690bd2cfdd9902f78cded019e78",
}


@pytest.mark.parametrize("datei", sorted(HASHES))
def test_wortgleiche_kopie_der_quelle(datei):
    text = (ROOT / datei).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == HASHES[datei]


def test_rng_feste_werte_der_vorlage():
    r = SplitMix64(12345)
    assert [r.next_u64() for _ in range(3)] == [2454886589211414944, 3778200017661327597, 2205171434679333405]
    assert r.random() == pytest.approx(0.17611780724496118, abs=1e-15)
    assert r.normal() == pytest.approx(-0.6061905461687908, abs=1e-12)
    assert r.below(40) == 26


@pytest.mark.parametrize("n, seed, summe_x, summe_y, y0", [
    (50, 200, 467.28265459770347, 67.16108197672816, -0.4672692599049397),
    (3000, 209, 27747.858850274257, 4218.729088583282, 0.1011966544863275),
    (20, 41001, 160.44415119824038, 24.706146849918216, -0.5647734015280171),
])
def test_generator_feste_werte_der_quelle(n, seed, summe_x, summe_y, y0):
    X, y = G.daten(n, seed)
    assert X.shape == (n, 6) and X.sum() == pytest.approx(summe_x, rel=1e-9) and y.sum() == pytest.approx(summe_y, rel=1e-9) and y[0] == pytest.approx(y0, rel=1e-9)
