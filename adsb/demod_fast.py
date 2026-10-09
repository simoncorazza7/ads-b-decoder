"""The fast demodulator: demod.py's decisions, found faster.

demod.py is the reference: the readable statement of what the demodulator
does. This module must produce exactly the same messages (tests/test_demod_fast.py
checks it on every kind of test signal), so it changes only how the work is
organised, never what is computed.

The reference visits every half-sample position and runs the preamble test there
in Python. That test, antirez's comparisons, the quiet gaps and the noise gate, is
plain arithmetic on neighbouring samples, so here it runs once per chunk as NumPy
array operations, in float64 and in the same order as the reference's Python
floats, so no comparison can tip differently. Only the few positions that pass
are visited, in the same order, with the same skip after a message and the same
best-of-three choice (_quality).

At those positions, _try_message follows the reference's line for line, but its
three expensive steps run as compiled kernels (demod_kernels.py): the preamble
phase fit, the decision-feedback slicers, and the carrier's matched filter.
"""

import cmath
import functools
from collections.abc import Iterable, Iterator

import numpy as np

from adsb import demod_kernels as kernels
from adsb.demod import (
    _PREAMBLE_TEMPLATES,
    FINE_OFFSETS,
    FREQ_GRID,
    PHASE_GRID,
    PREAMBLE_MIN_SNR,
    PREAMBLE_PULSES,
    PREAMBLE_SAMPLES,
    Demodulated,
    _accept,
    _coarse_weights,
    _complex_weights,
    _is_preamble,
    _quality,
    _rotations,
    _slice,
    _weights,
    half_sample_shift,
    magnitude,
    noise_floor,
)
from adsb.io import Chunk
from adsb.message import KnownAddresses, message_length

_PHASE_GRID = np.array(PHASE_GRID)
_TEMPLATES = np.array(_PREAMBLE_TEMPLATES)

Sliced = tuple[int, list[float], list[float]]

SHORTEST_SPAN = PREAMBLE_SAMPLES + 2 * 56  # _try_message needs this many samples from j


def preamble_mask(m: np.ndarray, min_level: float) -> np.ndarray:
    """For every j, whether demod._is_preamble(m, j, min_level) holds and j leaves
    room for a short message (as _try_message requires). `m` is float64."""
    count = len(m) - SHORTEST_SPAN + 1
    if count <= 0:
        return np.zeros(0, dtype=bool)
    s = [m[k : k + count] for k in range(15)]  # s[k][j] is the reference's m[j + k]
    mask = (
        (s[0] > s[1])
        & (s[1] < s[2])
        & (s[2] > s[3])
        & (s[3] < s[0])
        & (s[4] < s[0])
        & (s[5] < s[0])
        & (s[6] < s[0])
        & (s[7] > s[8])
        & (s[8] < s[9])
        & (s[9] > s[6])
    )
    pulses = s[0] + s[2] + s[7] + s[9]  # the reference's left-to-right order
    mask &= ~(pulses / 4 < min_level)
    quiet = pulses / 6
    for k in (4, 5, 11, 12, 13, 14):
        mask &= s[k] < quiet
    return mask


@functools.cache
def _real_weights(phi: float) -> np.ndarray:
    return np.array(_weights(phi))


@functools.cache
def _fine_weights(phi: float, coarse: int) -> np.ndarray:
    return _complex_weights(phi, FREQ_GRID[coarse] + FINE_OFFSETS)


def _sliced(bits: np.ndarray, confidences: np.ndarray, pulses: np.ndarray) -> Sliced:
    raw = 0
    for bit in bits.tolist():
        raw = (raw << 1) | bit
    return raw, confidences.tolist(), pulses.tolist()


def slice_with_phase(m: np.ndarray, j: int, nbits: int, phi: float, amplitude: float) -> Sliced:
    """demod.slice_with_phase, compiled."""
    observed = m[j : j + PREAMBLE_SAMPLES + 2 * nbits]
    return _sliced(
        *kernels.decision_feedback_magnitude(observed, nbits, phi, _real_weights(phi), amplitude)
    )


def estimate_carrier(
    samples: np.ndarray, j: int, nbits: int, phi: float, raw: int
) -> tuple[float, float]:
    """demod.estimate_carrier, with the matched filter compiled."""
    length = PREAMBLE_SAMPLES + 2 * nbits + 1  # samples j - 1 onwards, as in the reference
    z = samples[j - 1 : j + PREAMBLE_SAMPLES + 2 * nbits].astype(np.complex128)
    occupied = np.zeros(length + 2 * kernels.OCCUPIED_OFFSET)
    for slot in PREAMBLE_PULSES:
        occupied[slot + kernels.OCCUPIED_OFFSET] = 1.0
    for k in range(nbits):
        bit = (raw >> (nbits - 1 - k)) & 1
        occupied[PREAMBLE_SAMPLES + 2 * k + (0 if bit else 1) + kernels.OCCUPIED_OFFSET] = 1.0
    coarse_rotations, offset_rotations = _rotations(length)
    coarse, _ = kernels.matched_filter(z, occupied, _coarse_weights(phi), coarse_rotations)
    fine_rotations = coarse_rotations[:, coarse : coarse + 1] * offset_rotations
    k, matched = kernels.matched_filter(z, occupied, _fine_weights(phi, coarse), fine_rotations)
    return cmath.phase(matched), float(FREQ_GRID[coarse] + FINE_OFFSETS[k])


def slice_coherent(
    samples: np.ndarray,
    j: int,
    nbits: int,
    phi: float,
    amplitude: float,
    theta0: float,
    omega: float,
) -> Sliced:
    """demod.slice_coherent, compiled."""
    span = PREAMBLE_SAMPLES + 2 * nbits
    n = np.arange(span)
    observed = samples[j : j + span] * np.exp(-1j * omega * n)
    weights = _complex_weights(phi, np.array([omega]))[0]
    c = amplitude * cmath.exp(1j * theta0)
    return _sliced(*kernels.decision_feedback_coherent(observed, nbits, phi, weights, c))


def _try_message(
    streams: tuple[list[float], list[float]],
    original_array: np.ndarray,
    samples: np.ndarray,
    j: int,
    half: int,
    min_level: float,
    known: KnownAddresses,
    chunk_start: int,
) -> Demodulated | None:
    """demod._try_message, line for line, with the retries compiled."""
    m = streams[half]
    if j + PREAMBLE_SAMPLES + 2 * 56 > len(m) or not _is_preamble(m, j, min_level):
        return None
    df, _, _ = _slice(m, j, 5)
    nbits = message_length(df)
    if j + PREAMBLE_SAMPLES + 2 * nbits <= len(m):
        plain = _accept(m, j, _slice(m, j, nbits), nbits, known, chunk_start + j, half / 2)
        if plain is not None:
            return plain

    original = streams[0]
    for j0 in (j,) if half == 0 else (j, j + 1):
        if j0 < 1:
            continue
        phi, amplitude = kernels.fit_preamble_phase(original_array, j0, _PHASE_GRID, _TEMPLATES)
        for n in (nbits, 168 - nbits):
            if j0 + PREAMBLE_SAMPLES + 2 * n > len(original):
                continue
            sliced = slice_with_phase(original_array, j0, n, phi, amplitude)
            for coherent_round in range(3):
                if message_length(sliced[0] >> (n - 5)) == n:
                    result = _accept(original, j0, sliced, n, known, chunk_start + j0, phi)
                    if result is not None:
                        return result
                if coherent_round == 2:
                    break
                theta0, omega = estimate_carrier(samples, j0, n, phi, sliced[0])
                sliced = slice_coherent(samples, j0, n, phi, amplitude, theta0, omega)
    return None


def _demodulate_chunk(
    chunk: Chunk, known: KnownAddresses, resume: int
) -> tuple[list[Demodulated], int]:
    """As demod._demodulate_chunk, visiting only positions where a preamble passes."""
    original = magnitude(chunk.samples)
    min_level = PREAMBLE_MIN_SNR * noise_floor(original)
    shifted = magnitude(half_sample_shift(chunk.samples))
    streams = (original.tolist(), shifted.tolist())
    original_array = original.astype(np.float64)

    # Half-sample positions 2j (original stream) and 2j + 1 (shifted), in order.
    candidates = np.sort(
        np.concatenate(
            [
                2 * np.flatnonzero(preamble_mask(original_array, min_level)),
                2 * np.flatnonzero(preamble_mask(shifted.astype(np.float64), min_level)) + 1,
            ]
        )
    ).tolist()

    def attempt(position: int) -> Demodulated | None:
        j, half = divmod(position, 2)
        return _try_message(
            streams, original_array, chunk.samples, j, half, min_level, known, chunk.start
        )

    found = []
    position = 2 * max(chunk.first_owned, resume - chunk.start)
    end = 2 * chunk.end_owned
    index = int(np.searchsorted(candidates, position))
    while index < len(candidates) and candidates[index] < end:
        p = candidates[index]
        first = attempt(p)
        if first is None:
            index += 1
            continue
        tried = [first, attempt(p + 1), attempt(p + 2)]
        best = max((c for c in tried if c is not None), key=_quality)
        found.append(best)
        if best.message.confirms_address:
            known.confirm(best.message.icao, best.t_s)
        position = 2 * (best.sample - chunk.start + PREAMBLE_SAMPLES + 2 * best.message.nbits)
        index = int(np.searchsorted(candidates, position))
    # The reference steps through every position to the end of what it owns.
    position = max(position, end)
    return found, max(resume, chunk.start + position // 2)


def demodulate_chunks(
    chunks: Iterable[Chunk], known: KnownAddresses | None = None
) -> Iterator[Demodulated]:
    """Demodulate a stream of chunks in order, exactly as demod.demodulate_chunks does."""
    known = KnownAddresses() if known is None else known
    resume = 0
    for chunk in chunks:
        found, resume = _demodulate_chunk(chunk, known, resume)
        yield from found
        if found:
            known.prune(found[-1].t_s)
