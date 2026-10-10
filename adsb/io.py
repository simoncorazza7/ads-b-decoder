"""IQ sources: the RTL-SDR byte format, file input, and chunking with overlap.

An RTL-SDR raw file holds interleaved unsigned 8-bit samples, I0 Q0 I1 Q1 ...,
each centred near 127.5. So one complex sample, in ADC counts, is

    (I - 127.5) + j (Q - 127.5)

At 2 MS/s there is one sample every 0.5 us. Both directions of the conversion
live here, so the synthetic generator writes exactly what the demodulator reads.

Chunking. The demodulator works on chunks, but a message can start near the end
of one. So each chunk *owns* a run of preamble start positions and also carries
CHUNK_OVERLAP samples of look-ahead past them (enough for a whole long message)
and CHUNK_HISTORY samples before them (for checks that peek backwards). Owned
runs tile the stream exactly, so every message is looked for exactly once.
`chunked` works on any stream of sample blocks, so stdin (M8) can use it too.
"""

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

CENTRE = 127.5
SAMPLE_RATE_HZ = 2_000_000
CHUNK_SAMPLES = 1 << 20
CHUNK_OVERLAP = 256  # one long message is 16 + 2 * 112 = 240 samples
CHUNK_HISTORY = 16


@dataclass(frozen=True)
class Chunk:
    start: int  # stream index of samples[0]
    samples: np.ndarray  # complex64
    first_owned: int  # preamble starts samples[first_owned:end_owned] belong to this chunk
    end_owned: int


def from_uint8_iq(raw: np.ndarray) -> np.ndarray:
    """Convert interleaved uint8 I/Q bytes to complex64 samples in counts."""
    if raw.dtype != np.uint8:
        raise ValueError(f"expected uint8 bytes, got {raw.dtype}")
    if raw.size % 2:
        raise ValueError(f"I/Q data needs an even number of bytes, got {raw.size}")
    iq = raw.astype(np.float32) - np.float32(CENTRE)
    samples = np.empty(raw.size // 2, dtype=np.complex64)
    samples.real = iq[0::2]
    samples.imag = iq[1::2]
    return samples


def _nearest_byte(x: np.ndarray) -> np.ndarray:
    """The byte nearest to x + 127.5, clipped to 0-255.

    The nearest integer to x + 127.5 is floor(x + 127.5 + 0.5) = floor(x) + 128
    (ties round up). floor is exact in floating point, whereas computing
    rint(x + 127.5) first can round x = -2.2e-16 onto the 127.5 tie and then
    up, an error just over half a count.
    """
    return np.clip(np.floor(x) + 128, 0, 255)


def to_uint8_iq(samples: np.ndarray) -> np.ndarray:
    """Convert complex samples in counts to interleaved uint8 bytes, rounding and clipping."""
    raw = np.empty(2 * samples.size, dtype=np.uint8)
    raw[0::2] = _nearest_byte(samples.real)
    raw[1::2] = _nearest_byte(samples.imag)
    return raw


def read_iq_file(path: Path | str) -> np.ndarray:
    """Read a whole RTL-SDR raw file into complex64 samples."""
    return from_uint8_iq(np.fromfile(Path(path), dtype=np.uint8))


def chunked(
    blocks: Iterable[np.ndarray],
    chunk_samples: int = CHUNK_SAMPLES,
    *,
    overlap: int = CHUNK_OVERLAP,
    history: int = CHUNK_HISTORY,
) -> Iterator[Chunk]:
    """Regroup a stream of sample blocks, of any sizes, into overlapping chunks."""
    buffer = np.empty(0, dtype=np.complex64)
    buffer_start = 0  # stream index of buffer[0]
    owned = 0  # stream index of the next unowned preamble start

    def make(owned_end: int) -> Chunk:
        first = max(owned - history, 0)
        last = min(owned_end + overlap, buffer_start + len(buffer))
        samples = buffer[first - buffer_start : last - buffer_start]
        return Chunk(first, samples, owned - first, owned_end - first)

    for block in blocks:
        buffer = np.concatenate([buffer, block.astype(np.complex64, copy=False)])
        while buffer_start + len(buffer) >= owned + chunk_samples + overlap:
            yield make(owned + chunk_samples)
            owned += chunk_samples
            keep_from = max(owned - history, 0)
            buffer = buffer[keep_from - buffer_start :]
            buffer_start = keep_from

    total = buffer_start + len(buffer)
    while owned < total:
        end = min(owned + chunk_samples, total)
        yield make(end)
        owned = end


def read_stream(stream: BinaryIO, chunk_samples: int = CHUNK_SAMPLES) -> Iterator[Chunk]:
    """Read RTL-SDR raw bytes from a stream (stdin, say, piped from rtl_sdr) as
    overlapping chunks, exactly as read_chunks does for a file.

    A pipe may hand over fewer bytes than asked for, even an odd number that
    splits an I/Q pair; the odd byte waits for the next read. A lone byte left
    at the very end can't make a sample, so it is dropped.
    """

    def blocks() -> Iterator[np.ndarray]:
        spare = b""
        while raw := stream.read(2 * chunk_samples):
            raw = spare + raw
            usable = len(raw) - len(raw) % 2
            spare = raw[usable:]
            if usable:
                yield from_uint8_iq(np.frombuffer(raw[:usable], dtype=np.uint8))

    return chunked(blocks(), chunk_samples)


class WallClock:
    """Pins stream time to the wall clock, for live input.

    Stream time is the sample index / 2 MS/s, so decoding stays as deterministic
    as for a file. To say when something happened, it needs the wall-clock time
    of sample 0, epoch_s. That is set when the first chunk arrives: its last
    sample has only just come in, so sample 0 came in that chunk's length
    earlier. (The moment `run` starts would be early by however long rtl_sdr
    takes to start streaming.)
    """

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self.epoch_s: float | None = None

    def watch(self, chunks: Iterable[Chunk]) -> Iterator[Chunk]:
        for chunk in chunks:
            if self.epoch_s is None:
                self.epoch_s = self.clock() - (chunk.start + chunk.samples.size) / SAMPLE_RATE_HZ
            yield chunk


def read_chunks(path: Path | str, chunk_samples: int = CHUNK_SAMPLES) -> Iterator[Chunk]:
    """Read an RTL-SDR raw file as overlapping chunks without loading it whole."""
    with Path(path).open("rb") as f:
        yield from read_stream(f, chunk_samples)


def write_iq_file(path: Path | str, chunks: Iterable[np.ndarray]) -> int:
    """Write complex sample chunks as an RTL-SDR raw file; return the samples written."""
    written = 0
    with Path(path).open("wb") as f:
        for chunk in chunks:
            to_uint8_iq(chunk).tofile(f)
            written += chunk.size
    return written
