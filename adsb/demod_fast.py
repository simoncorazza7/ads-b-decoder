"""The fast demodulator: demod.py's decisions, found faster.

demod.py is the reference: the readable statement of what the demodulator
does. This module must produce exactly the same messages (tests/test_demod_fast.py
checks it on every kind of test signal), so it changes only how the work is
organised, never what is computed.

- Per chunk, the half-sample interpolation and the preamble test (antirez's
  comparisons, the quiet gaps, the noise gate) run as compiled kernels
  (demod_kernels.py) over blocks of samples on a pool of threads, with the
  reference's arithmetic in its order: float64 for the preamble, complex64 tap
  by tap for the interpolation. So no comparison can tip differently, and only
  the few positions that pass are visited. The noise floor (a median) is found
  by selection rather than a partial sort, giving the same value.
- The expensive part of demod._try_message is its retries: a phase fit, then up
  to three slicings, two of them after a carrier estimate. What they produce
  depends only on the chunk's samples, where the retry starts and the length it
  tries; not on anything decided earlier. So for every position that passes the
  preamble test, all of its retries are computed up front, in parallel across
  the CPU's cores (_Retries). Nearly every such position does get visited and
  retried in full, so little of this work goes unused.
- Then the positions are visited in the reference's order, with the same skip
  after a message and the same best-of-three choice (demod._quality). At each,
  _try_message follows demod._try_message line for line, taking each retry's
  result from the precomputed ones; the CRC policy runs here, in order, because
  it depends on the addresses confirmed so far.
"""

import functools
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from adsb import demod_kernels as kernels
from adsb.demod import (
    _PREAMBLE_TEMPLATES,
    FINE_OFFSETS,
    FREQ_GRID,
    PHASE_GRID,
    PREAMBLE_MIN_SNR,
    PREAMBLE_SAMPLES,
    Demodulated,
    PreambleCounts,
    Progress,
    _accept,
    _coarse_weights,
    _complex_weights,
    _half_shift_taps,
    _quality,
    _rotations,
    _weights,
    magnitude,
)
from adsb.demod import noise_floor as median_noise_floor
from adsb.io import SAMPLE_RATE_HZ, Chunk
from adsb.message import KnownAddresses, check_message, message_length

SHORTEST_SPAN = PREAMBLE_SAMPLES + 2 * 56  # _try_message needs this many samples from j
LONGEST_SPAN = PREAMBLE_SAMPLES + 2 * 112 + 1  # estimate_carrier's samples, from j - 1

_SHIFT_OFFSETS, _SHIFT_WEIGHTS = _half_shift_taps()

Sliced = tuple[int, list[float], list[float]]


BLOCK = 1 << 16  # samples per task when a per-chunk kernel is split across threads


def _in_blocks(pool: Executor | None, count: int, work: Callable[[int, int], None]) -> None:
    """work(start, stop) over 0 .. count in blocks, on the pool's threads if there is one."""

    def block(start: int) -> None:
        work(start, min(count, start + BLOCK))

    starts = range(0, count, BLOCK)
    if pool is None:
        for start in starts:
            block(start)
    else:
        for _ in pool.map(block, starts):
            pass


def preamble_mask(m: np.ndarray, min_level: float, pool: Executor | None = None) -> np.ndarray:
    """For every j, whether demod._is_preamble(m, j, min_level) holds and j leaves
    room for a short message (as _try_message requires). `m` is float64."""
    mask = np.zeros(max(0, m.shape[0] - SHORTEST_SPAN + 1), dtype=bool)
    _in_blocks(pool, mask.shape[0], lambda a, b: kernels.preamble_mask(m, min_level, mask, a, b))
    return mask


def noise_floor(mag: np.ndarray) -> float:
    """demod.noise_floor, the median, by selection (kernels.order_statistics).

    np.median finds the middle one or two values, then takes their mean; this
    finds the same values another way and takes their mean with the same call.
    """
    n = mag.size
    if n == 0 or mag.dtype != np.float32:
        return median_noise_floor(mag)
    first, second, ok = kernels.order_statistics(
        np.ascontiguousarray(mag).view(np.uint32), (n - 1) // 2, n // 2
    )
    if not ok:
        return median_noise_floor(mag)
    middle = np.array([first, second], dtype=np.uint32).view(np.float32)
    return float(np.mean(middle if n % 2 == 0 else middle[:1]))


def half_sample_shift(samples: np.ndarray, pool: Executor | None = None) -> np.ndarray:
    """demod.half_sample_shift, compiled."""
    n = samples.shape[0]
    real, imag = samples.real.copy(), samples.imag.copy()
    out_re, out_im = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    _in_blocks(
        pool,
        n,
        lambda a, b: kernels.half_sample_shift(
            real, imag, _SHIFT_OFFSETS, _SHIFT_WEIGHTS, out_re, out_im, a, b
        ),
    )
    shifted = np.empty(n, dtype=np.complex64)
    shifted.real, shifted.imag = out_re, out_im
    return shifted


def _to_int(bits: np.ndarray) -> int:
    """Bits, most significant first, as an int."""
    return int.from_bytes(np.packbits(bits).tobytes(), "big") >> (-len(bits) % 8)


def _slice(m: np.ndarray, j: int, nbits: int) -> Sliced:
    """demod._slice from an array: bit k is 1 if sample j+16+2k beats j+17+2k."""
    first = m[j + PREAMBLE_SAMPLES : j + PREAMBLE_SAMPLES + 2 * nbits : 2]
    second = m[j + PREAMBLE_SAMPLES + 1 : j + PREAMBLE_SAMPLES + 2 * nbits : 2]
    return (
        _to_int(first > second),
        np.abs(first - second).tolist(),
        np.maximum(first, second).tolist(),
    )


def _split(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complex values as contiguous real and imaginary arrays, for the kernels."""
    return np.ascontiguousarray(values.real), np.ascontiguousarray(values.imag)


class _Tables:
    """The retries' weights and rotations, as arrays indexed by phase.

    They are demod's own values (_weights, _coarse_weights, _complex_weights,
    _rotations), only rearranged: by phase index first, complex ones split into
    real and imaginary parts, and with omega last so the kernels can vectorise
    over it. The fine weights (201 coarse frequencies x 41 offsets per phase)
    are computed the first time their phase is needed, much as demod caches them.
    """

    def __init__(self) -> None:
        self.templates = np.array(_PREAMBLE_TEMPLATES)
        coarse = np.stack([_coarse_weights(phi).T for phi in PHASE_GRID])  # (phase, k, omega)
        shape = (len(PHASE_GRID), len(FREQ_GRID), kernels.TAPS, len(FINE_OFFSETS))
        rotations, offsets = _rotations(LONGEST_SPAN)  # shorter messages use the first rows
        self.retry = kernels.RetryTables(
            np.array(PHASE_GRID),
            np.array([_weights(phi) for phi in PHASE_GRID]),
            *_split(coarse),
            np.zeros(shape),
            np.zeros(shape),
            *_split(rotations),
            *_split(offsets),
            FREQ_GRID,
            FINE_OFFSETS,
        )
        self._fine_ready = np.zeros(len(PHASE_GRID), dtype=bool)

    def ensure_fine(self, phase_indices: Iterable[int]) -> None:
        for g in set(phase_indices):
            if self._fine_ready[g]:
                continue
            for c in range(len(FREQ_GRID)):
                # Exactly the reference's call for this coarse frequency.
                weights = _complex_weights(PHASE_GRID[g], FREQ_GRID[c] + FINE_OFFSETS)
                self.retry.fine_re[g, c] = weights.real.T
                self.retry.fine_im[g, c] = weights.imag.T
            self._fine_ready[g] = True


@functools.cache
def _tables() -> _Tables:
    return _Tables()


NO_ADDRESSES: frozenset[int] = frozenset()
CHAINS_PER_TASK = 8  # retries handed to a worker thread at a time


class _Retries:
    """Every retry demod._try_message can make in one chunk, computed up front.

    A retry at sample j0 with length n is a phase fit at j0, then three slicings:
    decision feedback on the magnitudes (round 0), then twice coherent, each
    estimating the carrier from the round before (rounds 1 and 2). None of it
    depends on the CRC policy or on other messages, so all of them are computed
    (kernels.retry_chains) before the chunk's positions are visited, in small
    batches spread over a pool of threads: threads on faster cores simply take
    more batches. The reference computes a round only when the one before fails;
    computing it anyway changes no result, it only costs time when it goes unused.

    A position whose plain slicing passes the CRC policy with no known addresses
    at all passes it whatever addresses are known (knowing more only ever accepts
    more), so _try_message returns it without retrying, and it gets no retries here.
    """

    def __init__(
        self,
        streams: tuple[np.ndarray, np.ndarray],
        samples: np.ndarray,
        pool: Executor | None,
    ) -> None:
        self.streams, self.samples, self.pool = streams, samples, pool
        self._plain: dict[tuple[int, int], tuple[int, Sliced | None]] = {}
        self._fits: dict[int, tuple[int, float]] = {}
        self._rows: dict[tuple[int, int], tuple[kernels.ChainResults, int, list]] = {}

    def plain(self, j: int, half: int) -> tuple[int, Sliced | None]:
        """_try_message's plain slicing at (j, half): (nbits from its DF, the slicing,
        or None if the message would run past the end of the chunk)."""
        key = (j, half)
        if key not in self._plain:
            m = self.streams[half]
            df, _, _ = _slice(m, j, 5)
            nbits = message_length(df)
            fits = j + PREAMBLE_SAMPLES + 2 * nbits <= m.shape[0]
            self._plain[key] = (nbits, _slice(m, j, nbits) if fits else None)
        return self._plain[key]

    def chains_for(self, j: int, half: int) -> Iterator[tuple[int, int]]:
        """The (j0, n) retries _try_message can make for a preamble at (j, half)."""
        nbits, plain = self.plain(j, half)
        if plain is not None and check_message(plain[0], nbits, NO_ADDRESSES) is not None:
            return
        for j0 in (j,) if half == 0 else (j, j + 1):
            if j0 < 1:
                continue
            for n in (nbits, 168 - nbits):
                if j0 + PREAMBLE_SAMPLES + 2 * n <= self.streams[0].shape[0]:
                    yield j0, n

    def precompute(self, positions: Iterable[int]) -> None:
        """Compute every retry for these half-sample positions (all preambles)."""
        wanted = {chain for p in positions for chain in self.chains_for(*divmod(p, 2))}
        self._compute(sorted(wanted - self._rows.keys()))

    def _fit(self, starts: Iterable[int]) -> None:
        new = np.array(sorted(set(starts) - self._fits.keys()), dtype=np.int64)
        if new.size:
            indices, amplitudes = kernels.fit_preambles(
                self.streams[0], new, np.array(PHASE_GRID), _tables().templates
            )
            fits = zip(indices.tolist(), amplitudes.tolist(), strict=True)
            self._fits.update(zip(new.tolist(), fits, strict=True))

    def _compute(self, chains: list[tuple[int, int]]) -> None:
        if not chains:
            return
        tables = _tables()
        self._fit(j0 for j0, _ in chains)
        fits = [self._fits[j0] for j0, _ in chains]
        tables.ensure_fine(g for g, _ in fits)
        spec = kernels.Chains(
            np.array([j0 for j0, _ in chains], dtype=np.int64),
            np.array([n for _, n in chains], dtype=np.int64),
            np.array([g for g, _ in fits], dtype=np.int64),
            np.array([a for _, a in fits]),
        )
        results = kernels.chain_results(len(chains))

        def run(first: int) -> None:
            stop = min(first + CHAINS_PER_TASK, len(chains))
            kernels.retry_chains(
                first, stop, self.streams[0], self.samples, spec, tables.retry, results
            )

        firsts = range(0, len(chains), CHAINS_PER_TASK)
        if self.pool is None or len(firsts) == 1:
            for first in firsts:
                run(first)
        else:
            for _ in self.pool.map(run, firsts):
                pass
        words = results.words.tolist()
        for row, chain in enumerate(chains):
            self._rows[chain] = (results, row, words[row])

    def _row(self, j0: int, n: int) -> tuple[kernels.ChainResults, int, list]:
        if (j0, n) not in self._rows:  # not foreseen by precompute; never expected
            self._compute([(j0, n)])
        return self._rows[(j0, n)]

    def fit(self, j0: int) -> tuple[float, float]:
        """demod.fit_preamble_phase(original, j0): (phi, amplitude)."""
        self._fit([j0])
        g, amplitude = self._fits[j0]
        return PHASE_GRID[g], amplitude

    def raw(self, j0: int, n: int, coherent_round: int) -> int:
        """The bits of a round, as an int. Round 0 is decision feedback on the
        magnitudes; rounds 1-2 are coherent."""
        _, _, words = self._row(j0, n)
        high, low = words[coherent_round]
        return (high << 56) | low if n == 112 else high

    def sliced(self, j0: int, n: int, coherent_round: int) -> Sliced:
        """A round as demod's (raw, confidences, pulses)."""
        results, row, _ = self._row(j0, n)
        return (
            self.raw(j0, n, coherent_round),
            results.confidences[row, coherent_round, :n].tolist(),
            results.pulses[row, coherent_round, :n].tolist(),
        )


def _try_message(
    streams: tuple[np.ndarray, np.ndarray],
    masks: tuple[np.ndarray, np.ndarray],
    retries: _Retries,
    j: int,
    half: int,
    known: KnownAddresses,
    chunk_start: int,
) -> Demodulated | None:
    """demod._try_message, line for line, on arrays and with the retries precomputed."""
    m, mask = streams[half], masks[half]
    if j >= mask.shape[0] or not mask[j]:  # the reference's length check and _is_preamble
        return None
    nbits, sliced = retries.plain(j, half)
    if sliced is not None:
        plain = _accept(m, j, sliced, nbits, known, chunk_start + j, half / 2)
        if plain is not None:
            return plain

    original = streams[0]
    for j0 in (j,) if half == 0 else (j, j + 1):
        if j0 < 1:
            continue
        phi, _ = retries.fit(j0)
        for n in (nbits, 168 - nbits):  # the plain DF may be wrong; try the other length too
            if j0 + PREAMBLE_SAMPLES + 2 * n > original.shape[0]:
                continue
            for coherent_round in range(kernels.ROUNDS):
                if message_length(retries.raw(j0, n, coherent_round) >> (n - 5)) == n:
                    sliced = retries.sliced(j0, n, coherent_round)
                    result = _accept(original, j0, sliced, n, known, chunk_start + j0, phi)
                    if result is not None:
                        return result
    return None


def _demodulate_chunk(
    chunk: Chunk,
    known: KnownAddresses,
    resume: int,
    pool: Executor | None,
    counts: PreambleCounts | None = None,
) -> tuple[list[Demodulated], int]:
    """As demod._demodulate_chunk, visiting only positions where a preamble passes."""
    original = magnitude(chunk.samples)
    min_level = PREAMBLE_MIN_SNR * noise_floor(original)
    shifted = magnitude(half_sample_shift(chunk.samples, pool))
    streams = (original.astype(np.float64), shifted.astype(np.float64))
    masks = (preamble_mask(streams[0], min_level, pool), preamble_mask(streams[1], min_level, pool))

    # Half-sample positions 2j (original stream) and 2j + 1 (shifted), in order.
    candidates = np.sort(
        np.concatenate([2 * np.flatnonzero(masks[0]), 2 * np.flatnonzero(masks[1]) + 1])
    )
    position = 2 * max(chunk.first_owned, resume - chunk.start)
    end = 2 * chunk.end_owned
    # Every position the loop below can try: candidates from `position` up to
    # the last one before `end`, plus the two after it for the best of three.
    first, last = np.searchsorted(candidates, [position, end + 2])
    retries = _Retries(streams, chunk.samples, pool)
    retries.precompute(candidates[first:last].tolist())
    candidates = candidates.tolist()

    def attempt(position: int) -> Demodulated | None:
        j, half = divmod(position, 2)
        return _try_message(streams, masks, retries, j, half, known, chunk.start)

    found = []
    index = int(np.searchsorted(candidates, position))
    while index < len(candidates) and candidates[index] < end:
        p = candidates[index]
        first_try = attempt(p)
        if first_try is None:
            if counts is not None:  # every candidate passed the preamble test
                j, half = divmod(p, 2)
                counts.failed(_slice(streams[half], j, 5)[0])
            index += 1
            continue
        if counts is not None:
            counts.preambles += 1
        tried = [first_try, attempt(p + 1), attempt(p + 2)]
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
    chunks: Iterable[Chunk],
    known: KnownAddresses | None = None,
    threads: int | None = None,
    *,
    progress: bool = False,
    counts: PreambleCounts | None = None,
) -> Iterator[Demodulated | Progress]:
    """Demodulate a stream of chunks in order, exactly as demod.demodulate_chunks does,
    Progress marks (progress=True) and preamble counts (counts) included.

    `threads` is how many threads compute the retries (default: one per CPU).
    """
    known = KnownAddresses() if known is None else known
    threads = (os.cpu_count() or 1) if threads is None else threads
    parallel = kernels.COMPILED and threads > 1  # pure Python would only queue for the GIL
    with ThreadPoolExecutor(threads) if parallel else nullcontext() as pool:
        resume = 0
        for chunk in chunks:
            found, resume = _demodulate_chunk(chunk, known, resume, pool, counts)
            yield from found
            if found:
                known.prune(found[-1].t_s)
            if progress:
                yield Progress((chunk.start + chunk.end_owned) / SAMPLE_RATE_HZ)
