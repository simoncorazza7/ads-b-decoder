"""Live input straight from an RTL-SDR dongle, through pyrtlsdr (M8, optional).

The alternative to `rtl_sdr -f 1090000000 -s 2000000 - | python -m adsb run --stdin`,
without the pipe (which on Windows works only in cmd or WSL). Install it with
`pip install -e .[sdr]`; pyrtlsdr also needs librtlsdr itself (on Windows,
rtlsdr.dll and the libusb-1.0.dll beside it, on PATH). The dongle is tuned to
1090 MHz at 2.0 MS/s and only ever read: an RTL-SDR can't transmit.

How samples get here. librtlsdr's asynchronous reader, as dump1090 uses, fills a
ring of USB buffers and calls back with each one as it completes (BLOCK_BYTES,
64 ms of signal). It runs on its own thread; each block goes into a bounded
queue, and Receiver.read hands them to read_stream, which chunks them exactly
as it chunks a file or stdin, so the same samples give the same messages.

If decoding falls behind, the queue fills (QUEUE_BLOCKS, about 4 s of signal)
and whole blocks are dropped and counted, rather than memory growing without
end. Stream time is the count of samples received, so each dropped block puts
later stream times 64 ms behind the wall clock, as samples dropped from a full
pipe do; the per-minute status line says how many were dropped.
"""

import importlib
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from adsb.io import CHUNK_SAMPLES, SAMPLE_RATE_HZ, Chunk, read_stream

FREQUENCY_HZ = 1_090_000_000
BLOCK_BYTES = 256 * 1024  # 131,072 samples: 64 ms; librtlsdr wants a multiple of 16 KiB
QUEUE_BLOCKS = 64  # about 4 s of signal waiting at most
_END = object()  # the dongle stopped


class RtlSdrError(Exception):
    """The dongle can't be used; the message says why and what to do."""


@dataclass(frozen=True)
class Settings:
    device_index: int = 0
    gain: float | str = "max"  # dB, "max" (the tuner's highest, dump1090's default) or "auto"
    ppm: int = 0  # the dongle's frequency error, if known


def open_device(settings: Settings, factory: Callable[..., Any] | None = None) -> Any:
    """Open and tune the dongle. `factory` stands in for pyrtlsdr's RtlSdr in tests."""
    if factory is None:
        factory = _import_rtlsdr()
    try:
        sdr = factory(device_index=settings.device_index)
    except OSError as error:
        raise RtlSdrError(
            f"no RTL-SDR at device index {settings.device_index} ({error}); is it plugged in, "
            "and on Windows bound to the WinUSB driver (with Zadig)?"
        ) from error
    sdr.sample_rate = SAMPLE_RATE_HZ
    sdr.center_freq = FREQUENCY_HZ
    if settings.ppm:  # librtlsdr refuses to "set" the 0 ppm it starts with
        sdr.freq_correction = settings.ppm
    sdr.gain = max(sdr.valid_gains_db) if settings.gain == "max" else settings.gain
    return sdr


def _import_rtlsdr() -> Callable[..., Any]:
    try:
        module = importlib.import_module("rtlsdr")
    except ModuleNotFoundError as error:
        if error.name != "rtlsdr":
            raise
        raise RtlSdrError("pyrtlsdr is not installed: pip install -e .[sdr]") from error
    except ImportError as error:  # pyrtlsdr is there, but it found no librtlsdr
        raise RtlSdrError(
            f"pyrtlsdr can't load librtlsdr ({error}). On Windows, put rtlsdr.dll and its "
            "libusb-1.0.dll on PATH; elsewhere, install librtlsdr."
        ) from error
    return module.RtlSdr


class Receiver:
    """The dongle's asynchronous reads on a thread of their own, handed on in
    order through read(), a file-like read for read_stream."""

    def __init__(self, sdr: Any, queue_blocks: int = QUEUE_BLOCKS) -> None:
        self.dropped_blocks = 0
        self._sdr = sdr
        self._queue: queue.Queue = queue.Queue(maxsize=queue_blocks)
        self._thread = threading.Thread(target=self._run, name="rtlsdr", daemon=True)
        self._stopping = threading.Event()
        self._error: Exception | None = None
        self._pending = b""
        self._ended = False

    @property
    def gain_db(self) -> float | None:
        """The tuner's gain in dB, as the dongle reports it (None if it doesn't)."""
        gain = getattr(self._sdr, "gain", None)
        return float(gain) if isinstance(gain, int | float) else None

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            self._sdr.read_bytes_async(self._on_block, BLOCK_BYTES)  # until cancelled
        except Exception as error:  # unplugged, say: read() raises it on the main thread
            self._error = error
        finally:
            while not self._stopping.is_set():
                try:
                    self._queue.put(_END, timeout=0.1)
                    break
                except queue.Full:
                    pass

    def _on_block(self, buffer: Any, context: Any) -> None:
        if self._stopping.is_set():
            return
        try:
            self._queue.put_nowait(bytes(buffer))
        except queue.Full:  # decoding has fallen behind
            self.dropped_blocks += 1

    def read(self, size: int = -1) -> bytes:
        """Up to `size` bytes (a block at most), waiting for the dongle if need be;
        b"" once it has stopped."""
        if not self._pending and not self._ended:
            block = None
            while block is None:  # in steps, so that Ctrl+C gets through on Windows too
                try:
                    block = self._queue.get(timeout=0.5)
                except queue.Empty:
                    pass
            if block is _END:
                self._ended = True
                if self._error is not None:
                    raise RtlSdrError(f"the RTL-SDR stopped: {self._error}") from self._error
            else:
                self._pending = block
        if size < 0:
            size = len(self._pending)
        out, self._pending = self._pending[:size], self._pending[size:]
        return out

    def stop(self) -> None:
        self._stopping.set()
        if self._thread.is_alive():
            try:
                self._sdr.cancel_read_async()
            except OSError:
                pass  # it had stopped already
            self._thread.join(timeout=5)
        self._sdr.close()

    def chunks(self, chunk_samples: int = CHUNK_SAMPLES) -> Iterator[Chunk]:
        """The samples as read_stream's overlapping chunks; closing this (or Ctrl+C)
        stops the reads and closes the dongle."""
        self.start()
        try:
            yield from read_stream(self, chunk_samples)
        finally:
            self.stop()


def rtlsdr_chunks(
    sdr: Any, chunk_samples: int = CHUNK_SAMPLES, *, queue_blocks: int = QUEUE_BLOCKS
) -> Iterator[Chunk]:
    """An opened dongle's samples as chunks (Receiver.chunks)."""
    return Receiver(sdr, queue_blocks).chunks(chunk_samples)
