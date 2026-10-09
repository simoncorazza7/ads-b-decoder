"""Demodulation: from IQ samples to CRC-checked Mode S messages.

Reference: antirez's dump1090, detectModeS(), the original 2 MS/s demodulator,
which this follows closely. Per chunk (see io.chunked):

1. Magnitude |s| of every sample, in ADC counts.
2. Noise floor: the chunk's median magnitude. Messages fill only a small part of
   any chunk, so they barely move it.
3. Preamble search at every sample j the chunk owns. With m[k] the magnitude k
   samples after j, the pulses in slots 0, 2, 7 and 9 must each stand above
   their neighbours (antirez's ten comparisons):

       m0 > m1 < m2 > m3,   m3, m4, m5, m6 < m0,   m7 > m8 < m9,   m9 > m6

   the quiet gaps in samples 4-5 and 11-14 must stay below 2/3 of the pulses'
   mean (samples 3, 6, 8, 10 and 15 are not checked, because a pulse that
   arrives off-phase leaks into them), and the pulses' mean must be at least
   PREAMBLE_MIN_SNR times the noise floor.
4. Bit slicing from sample j + 16: two samples per bit, and the bit is 1 if the
   first is larger. |a - b| is kept as the bit's confidence. The first 5 bits
   (the DF) give the length.
5. The CRC policy (message.check_and_learn). On success, skip past the
   message, as dump1090 does; otherwise move on one sample.
"""

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from adsb.io import SAMPLE_RATE_HZ, Chunk
from adsb.message import KnownAddresses, Message, check_and_learn, message_length

PREAMBLE_SAMPLES = 16
PREAMBLE_PULSES = (0, 2, 7, 9)
PREAMBLE_MIN_SNR = 2.0  # pulses' mean over the noise floor; tuned by docs/snr_sweep.py
FULL_SCALE = 127.5  # ADC counts: an RSSI of 0 dBFS


@dataclass(frozen=True)
class Demodulated:
    sample: int  # stream index of the preamble's first pulse
    t_s: float  # sample / 2 MS/s
    message: Message
    rssi_dbfs: float
    confidence: float  # mean |a - b| over the message's bits, in counts


def magnitude(samples: np.ndarray) -> np.ndarray:
    """|s| of each complex sample, as float32 counts."""
    return np.abs(samples).astype(np.float32)


def noise_floor(mag: np.ndarray) -> float:
    """The median magnitude: a noise level that a few messages barely disturb."""
    return float(np.median(mag)) if mag.size else 0.0


def rssi_dbfs(pulse_magnitudes: Sequence[float]) -> float:
    """Mean power of the pulse samples relative to full scale (127.5 counts), in dB."""
    power = sum(x * x for x in pulse_magnitudes) / len(pulse_magnitudes)
    return 10 * math.log10(power / FULL_SCALE**2) if power > 0 else -math.inf


def _is_preamble(m: list[float], j: int, min_level: float) -> bool:
    m0, m1, m2, m3, m4, m5, m6, m7, m8, m9 = m[j : j + 10]
    if not (
        m0 > m1 < m2 > m3
        and m3 < m0
        and m4 < m0
        and m5 < m0
        and m6 < m0
        and m7 > m8 < m9
        and m9 > m6
    ):
        return False
    pulses = m0 + m2 + m7 + m9
    if pulses / 4 < min_level:
        return False
    quiet = pulses / 6  # 2/3 of the pulses' mean
    return all(m[j + k] < quiet for k in (4, 5, 11, 12, 13, 14))


def _slice(m: list[float], j: int, nbits: int) -> tuple[int, list[float], list[float]]:
    """Return (message, per-bit confidence, pulse magnitudes) for nbits from sample j + 16."""
    msg = 0
    confidences, pulses = [], []
    for k in range(nbits):
        a, b = m[j + PREAMBLE_SAMPLES + 2 * k], m[j + PREAMBLE_SAMPLES + 2 * k + 1]
        msg = (msg << 1) | (a > b)
        confidences.append(abs(a - b))
        pulses.append(max(a, b))
    return msg, confidences, pulses


def _demodulate_chunk(
    chunk: Chunk, known: KnownAddresses, resume: int
) -> tuple[list[Demodulated], int]:
    """Messages whose preambles this chunk owns, and the stream index to resume from."""
    m = magnitude(chunk.samples).tolist()
    min_level = PREAMBLE_MIN_SNR * noise_floor(magnitude(chunk.samples))
    found = []
    j = max(chunk.first_owned, resume - chunk.start)
    while j < chunk.end_owned:
        if j + PREAMBLE_SAMPLES + 2 * 56 > len(m) or not _is_preamble(m, j, min_level):
            j += 1
            continue
        df, _, _ = _slice(m, j, 5)
        nbits = message_length(df)
        if j + PREAMBLE_SAMPLES + 2 * nbits > len(m):
            j += 1
            continue
        raw, confidences, pulses = _slice(m, j, nbits)
        sample = chunk.start + j
        t_s = sample / SAMPLE_RATE_HZ
        accepted = check_and_learn(raw, nbits, known, t_s)
        if accepted is None:
            j += 1
            continue
        preamble = [m[j + k] for k in PREAMBLE_PULSES]
        found.append(
            Demodulated(
                sample=sample,
                t_s=t_s,
                message=accepted,
                rssi_dbfs=rssi_dbfs(preamble + pulses),
                confidence=sum(confidences) / nbits,
            )
        )
        j += PREAMBLE_SAMPLES + 2 * nbits
    return found, max(resume, chunk.start + j)


def demodulate_chunks(
    chunks: Iterable[Chunk], known: KnownAddresses | None = None
) -> Iterator[Demodulated]:
    """Demodulate a stream of chunks in order, sharing one set of known addresses."""
    known = KnownAddresses() if known is None else known
    resume = 0
    for chunk in chunks:
        found, resume = _demodulate_chunk(chunk, known, resume)
        yield from found
        if found:
            known.prune(found[-1].t_s)
