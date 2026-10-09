"""IQ sources: the RTL-SDR byte format and file input. Chunking with overlap comes in M4.

An RTL-SDR raw file holds interleaved unsigned 8-bit samples, I0 Q0 I1 Q1 ...,
each centred near 127.5. So one complex sample, in ADC counts, is

    (I - 127.5) + j (Q - 127.5)

At 2 MS/s there is one sample every 0.5 us. Both directions of the conversion
live here, so the synthetic generator writes exactly what the demodulator reads.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

CENTRE = 127.5
SAMPLE_RATE_HZ = 2_000_000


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


def write_iq_file(path: Path | str, chunks: Iterable[np.ndarray]) -> int:
    """Write complex sample chunks as an RTL-SDR raw file; return the samples written."""
    written = 0
    with Path(path).open("wb") as f:
        for chunk in chunks:
            to_uint8_iq(chunk).tofile(f)
            written += chunk.size
    return written
