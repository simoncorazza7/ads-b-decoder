"""M4's first criterion: we recover at least 95% of dump1090's messages from
modes1.bin (the golden list), and every miss is investigated in docs/.

The golden list comes from antirez's dump1090 (tests/golden/README.md says how:
the file goes in on stdin, followed by silence, because with --ifile antirez
skips a file's last partial buffer, which held 67 of modes1.bin's messages).
docs/dump1090_evidence.md investigates the misses; there are none, so a new miss
fails here until it is looked into and listed below with its explanation.
"""

from pathlib import Path

import pytest

from adsb.demod import demodulate_chunks
from adsb.io import read_chunks
from adsb.message import KnownAddresses, to_hex
from tests.golden_compare import compare, read_avr

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "modes1_dump1090.txt"
MODES1 = ROOT / "data" / "modes1.bin"

# Golden messages we don't recover, each explained in docs/dump1090_evidence.md.
INVESTIGATED_MISSES: list[str] = []


def test_we_recover_the_golden_list() -> None:
    if not MODES1.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it as data/README.md describes")
    golden = read_avr(GOLDEN)
    assert len(golden) == 284  # as dump1090 printed it
    found = demodulate_chunks(read_chunks(MODES1), KnownAddresses())
    result = compare(golden, [to_hex(d.message.raw, d.message.nbits) for d in found])
    assert result.recovered_fraction >= 0.95
    assert result.missed == sorted(INVESTIGATED_MISSES)
