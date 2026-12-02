"""Beast binary output (port 30005), as dump1090-fa's writeBeastMessage writes it.

The frames are read back by pyModeS's own Beast reader (cli/_source.py, which
its authors cross-checked against dump1090-fa's net_io.c), so the layout and
the escaping are checked by code that isn't ours.
"""

from pathlib import Path

import pytest
from pyModeS.cli._source import _parse_beast_buffer

from adsb.beast import TICKS_PER_SAMPLE, beast_frame, signal_byte
from adsb.demod import Demodulated
from adsb.demod_fast import demodulate_chunks
from adsb.io import read_chunks
from adsb.message import KnownAddresses, check_message, from_hex, to_hex
from tests.vectors import DF11_ACQ, IDENT_KLM1023

ROOT = Path(__file__).resolve().parents[1]
MODES1 = ROOT / "data" / "modes1.bin"


def demodulated(msg_hex: str, *, sample: int = 1000, phase: float = 0.0, rssi: float = -21.0):
    message = check_message(*from_hex(msg_hex), frozenset())
    assert message is not None
    t_s = (sample + phase) / 2e6
    return Demodulated(sample, phase, t_s, message, rssi, 10.0)


def read_back(data: bytes) -> list[tuple[int, str]]:
    frames, remainder = _parse_beast_buffer(data)
    assert remainder == b""
    return [(ticks, hex_.upper()) for ticks, hex_ in frames]


def test_a_long_message() -> None:
    frame = beast_frame(demodulated(IDENT_KLM1023.msg_hex, sample=1000))
    assert frame[:2] == b"\x1a3"  # escape, then '3': a 112-bit message
    assert len(frame) == 2 + 6 + 1 + 14  # no byte here needed escaping
    assert read_back(frame) == [(6_000, IDENT_KLM1023.msg_hex)]  # 12 MHz: 6 ticks a sample


def test_a_short_message() -> None:
    frame = beast_frame(demodulated(DF11_ACQ.msg_hex, sample=1000))
    assert frame[:2] == b"\x1a2" and len(frame) == 2 + 6 + 1 + 7
    assert read_back(frame) == [(6_000, DF11_ACQ.msg_hex)]


def test_the_half_sample_stream_is_half_a_sample_later() -> None:
    frame = beast_frame(demodulated(IDENT_KLM1023.msg_hex, sample=1000, phase=0.5))
    assert read_back(frame)[0][0] == 6_003
    assert TICKS_PER_SAMPLE == 6


def test_every_0x1a_after_the_type_is_doubled() -> None:
    # A sample chosen so its timestamp holds 0x1A bytes (the message has one too).
    sample = 0x1A1A1A1A1A // TICKS_PER_SAMPLE
    ticks = sample * TICKS_PER_SAMPLE
    frame = beast_frame(demodulated(IDENT_KLM1023.msg_hex, sample=sample))
    signal = bytes([signal_byte(-21.0)])
    body = ticks.to_bytes(6, "big") + signal + bytes.fromhex(IDENT_KLM1023.msg_hex)
    assert frame == b"\x1a3" + body.replace(b"\x1a", b"\x1a\x1a")
    assert body.count(b"\x1a") >= 3  # the test means something
    assert read_back(frame) == [(ticks, IDENT_KLM1023.msg_hex)]


@pytest.mark.parametrize(
    ("rssi_dbfs", "byte"),
    [
        (0.0, 255),  # full scale
        (3.0, 255),  # above it: capped
        (-6.0, 128),  # amplitude 0.501 of full scale: 127.8
        (-19.83, 26),  # 26.0: 0x1A, which beast_frame doubles
        (-60.0, 1),  # 0.255 would round to 0; any signal at all is at least 1
    ],
)
def test_the_signal_byte(rssi_dbfs: float, byte: int) -> None:
    # dump1090-fa: round(sqrt(level) * 255), level the power relative to full scale.
    assert signal_byte(rssi_dbfs) == byte


def test_modes1_read_back_by_pymodes() -> None:
    if not MODES1.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it with python data/fetch_modes1.py")
    found = list(demodulate_chunks(read_chunks(MODES1), KnownAddresses()))
    stream = b"".join(beast_frame(d) for d in found)
    expected = [
        (round(TICKS_PER_SAMPLE * (d.sample + d.phase)), to_hex(d.message.raw, d.message.nbits))
        for d in found
    ]
    assert read_back(stream) == expected and len(expected) == 335


def test_a_signal_byte_of_0x1a_is_doubled_too() -> None:
    frame = beast_frame(demodulated(IDENT_KLM1023.msg_hex, rssi=-19.83))
    assert signal_byte(-19.83) == 0x1A and frame[8:10] == b"\x1a\x1a"
    assert read_back(frame) == [(6_000, IDENT_KLM1023.msg_hex)]
