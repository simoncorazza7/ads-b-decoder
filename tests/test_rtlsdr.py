"""Live input straight from an RTL-SDR dongle (M8, optional), tested without one.

FakeRtlSdr stands in for pyrtlsdr's RtlSdr: the same settings, and
read_bytes_async calling back with blocks of samples from a file until it runs
out (or, endless, like a real dongle, until it is cancelled). Like librtlsdr, it
refuses to set a ppm correction of 0.
"""

import threading
from pathlib import Path

import pytest

from adsb import rtlsdr
from adsb.demod_fast import demodulate_chunks
from adsb.io import read_chunks
from adsb.message import KnownAddresses
from adsb.rtlsdr import BLOCK_BYTES, FREQUENCY_HZ, RtlSdrError, Settings, open_device, rtlsdr_chunks

ROOT = Path(__file__).resolve().parents[1]
MODES1 = ROOT / "data" / "modes1.bin"
VALID_GAINS_DB = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9,
                  25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5,
                  48.0, 49.6]  # fmt: skip


class FakeRtlSdr:
    def __init__(
        self,
        device_index: int = 0,
        *,
        data: bytes = b"",
        block_bytes: int | None = None,
        endless: bool = False,
    ):
        self.device_index = device_index
        self.data = data
        self.block_bytes = block_bytes  # None: what read_bytes_async asks for, as librtlsdr
        self.endless = endless
        self.valid_gains_db = VALID_GAINS_DB
        self.sample_rate = self.center_freq = self.gain = None
        self._ppm = 0
        self.cancelled = threading.Event()
        self.delivered = threading.Event()
        self.closed = False

    @property
    def freq_correction(self) -> int:
        return self._ppm

    @freq_correction.setter
    def freq_correction(self, ppm: int) -> None:
        if ppm == self._ppm:  # librtlsdr returns -2, pyrtlsdr raises
            raise OSError(f"Could not set freq. offset to {ppm} ppm")
        self._ppm = ppm

    def read_bytes_async(self, callback, num_bytes: int, context=None) -> None:
        step = self.block_bytes or num_bytes
        while not self.cancelled.is_set():
            for start in range(0, len(self.data), step):
                if self.cancelled.is_set():
                    break
                callback(bytearray(self.data[start : start + step]), context)
            if not self.endless:
                break
        self.delivered.set()

    def cancel_read_async(self) -> None:
        self.cancelled.set()

    def close(self) -> None:
        self.closed = True


def test_the_dongle_is_tuned_to_1090_mhz_at_2_ms_s_and_full_gain() -> None:
    sdr = open_device(Settings(device_index=1, ppm=-3), factory=FakeRtlSdr)
    assert sdr.device_index == 1
    assert (sdr.center_freq, sdr.sample_rate) == (FREQUENCY_HZ, 2_000_000)
    assert sdr.gain == 49.6  # the most the tuner offers, as dump1090 sets by default
    assert sdr.freq_correction == -3


@pytest.mark.parametrize(("gain", "expected"), [("auto", "auto"), (40.2, 40.2)])
def test_the_gain_can_be_automatic_or_given(gain: float | str, expected: float | str) -> None:
    assert open_device(Settings(gain=gain), factory=FakeRtlSdr).gain == expected


def test_no_correction_is_left_alone() -> None:
    # librtlsdr refuses to "set" the 0 ppm it already has; that mustn't stop us.
    assert open_device(Settings(ppm=0), factory=FakeRtlSdr).freq_correction == 0


def test_a_missing_dongle_says_so() -> None:
    def no_dongle(device_index: int) -> FakeRtlSdr:
        raise OSError("Error code -1: Could not open SDR (device index = 0)")

    with pytest.raises(RtlSdrError, match="no RTL-SDR at device index 0"):
        open_device(Settings(), factory=no_dongle)


def test_without_pyrtlsdr_it_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "rtlsdr", None)  # as if not installed
    with pytest.raises(RtlSdrError, match=r"pip install -e \.\[sdr\]"):
        open_device(Settings())


def test_without_librtlsdr_it_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    def import_module(name: str):
        raise ImportError("Error loading librtlsdr. Make sure librtlsdr is in your path")

    monkeypatch.setattr(rtlsdr.importlib, "import_module", import_module)
    with pytest.raises(RtlSdrError, match="librtlsdr"):
        open_device(Settings())


@pytest.mark.parametrize("block_bytes", [None, 12_345])  # librtlsdr's size; an odd one
def test_the_same_messages_as_from_the_file(block_bytes: int | None) -> None:
    if not MODES1.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it as data/README.md describes")
    sdr = FakeRtlSdr(data=MODES1.read_bytes(), block_bytes=block_bytes)
    live = list(demodulate_chunks(rtlsdr_chunks(sdr), KnownAddresses()))
    from_file = list(demodulate_chunks(read_chunks(MODES1), KnownAddresses()))
    assert live == from_file and len(live) == 335


def test_a_full_queue_drops_whole_blocks_and_counts_them() -> None:
    blocks = [bytes([i]) * BLOCK_BYTES for i in range(10, 16)]
    sdr = FakeRtlSdr(data=b"".join(blocks))
    receiver = rtlsdr.Receiver(sdr, queue_blocks=2)
    receiver.start()
    assert sdr.delivered.wait(5)  # all six delivered before anything is read
    assert receiver.dropped_blocks == 4
    received = b""
    while chunk := receiver.read(100_000):
        received += chunk
    assert received == blocks[0] + blocks[1]  # the first two, whole and in order
    receiver.stop()


def test_stopping_cancels_the_reads_and_closes_the_dongle() -> None:
    sdr = FakeRtlSdr(data=bytes(BLOCK_BYTES), endless=True)
    chunks = rtlsdr_chunks(sdr)
    next(chunks)
    chunks.close()  # as when Ctrl+C ends a live run
    assert sdr.cancelled.is_set() and sdr.closed
