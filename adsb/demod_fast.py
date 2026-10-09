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
are visited, by the reference's own per-candidate code (_try_message and
_quality, unchanged), in the same order, with the same skip after a message.
"""

from collections.abc import Iterable, Iterator

import numpy as np

from adsb.demod import (
    PREAMBLE_MIN_SNR,
    PREAMBLE_SAMPLES,
    Demodulated,
    _quality,
    _try_message,
    half_sample_shift,
    magnitude,
    noise_floor,
)
from adsb.io import Chunk
from adsb.message import KnownAddresses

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


def _demodulate_chunk(
    chunk: Chunk, known: KnownAddresses, resume: int
) -> tuple[list[Demodulated], int]:
    """As demod._demodulate_chunk, visiting only positions where a preamble passes."""
    original = magnitude(chunk.samples)
    min_level = PREAMBLE_MIN_SNR * noise_floor(original)
    shifted = magnitude(half_sample_shift(chunk.samples))
    streams = (original.tolist(), shifted.tolist())

    # Half-sample positions 2j (original stream) and 2j + 1 (shifted), in order.
    candidates = np.sort(
        np.concatenate(
            [
                2 * np.flatnonzero(preamble_mask(original.astype(np.float64), min_level)),
                2 * np.flatnonzero(preamble_mask(shifted.astype(np.float64), min_level)) + 1,
            ]
        )
    ).tolist()

    def attempt(position: int) -> Demodulated | None:
        j, half = divmod(position, 2)
        return _try_message(streams, chunk.samples, j, half, min_level, known, chunk.start)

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
