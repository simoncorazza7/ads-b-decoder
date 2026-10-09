"""Compiled inner loops for the fast demodulator.

Each function re-states one of demod.py's inner loops over plain NumPy arrays so
that Numba can compile it, doing the same arithmetic in the same order; demod.py
remains the readable statement of what is computed, and tests/test_demod_fast.py
checks the results agree. Without Numba (it is the optional "fast" extra) the
same functions run as ordinary Python: correct, just slow.

Complex arithmetic is sometimes written out on separate real and imaginary
arrays. That is the same arithmetic (a complex product is ac - bd and ad + bc
either way), but it lets the compiler use vector instructions.

The kernels that demod_fast runs on several threads at once are compiled with
nogil=True, so they run without holding Python's global interpreter lock.
"""

import cmath
import math
from typing import NamedTuple

import numpy as np

try:
    from numba import njit

    COMPILED = True
except ImportError:  # pragma: no cover - exercised only without the fast extra
    COMPILED = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        """No-op stand-in for numba.njit."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda function: function


PREAMBLE_SAMPLES = 16
SLOT_REACH = 3  # must match demod.SLOT_REACH
TAPS = 2 * SLOT_REACH + 1
LONG_BITS = 112
ROUNDS = 3  # demod._try_message's slicings: decision feedback, then coherent twice
# matched_filter looks at slots from -1 - SLOT_REACH upwards; this keeps indices >= 0.
OCCUPIED_OFFSET = SLOT_REACH + 1


# --- Per chunk: interpolation and preamble detection --------------------------------


@njit(cache=True, nogil=True)
def half_sample_shift(
    samples_re: np.ndarray,
    samples_im: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
    start: int,
    stop: int,
) -> None:
    """demod.half_sample_shift on float32 real and imaginary parts, for output
    samples start .. stop - 1 (out_re and out_im start as zeros).

    Each output sample adds the taps in offset order starting from zero, with
    the complex64 products written out, exactly as the reference's NumPy loop
    does it. Output samples are independent, so separate ranges can be computed
    by separate threads. Within a range the taps go outermost and the samples
    innermost (through slice views, whose indices the compiler knows are in
    range), so the inner loop is plain vector arithmetic.
    """
    n = samples_re.shape[0]
    for t in range(offsets.shape[0]):
        weight = np.complex64(weights[t])
        a, b = weight.real, weight.imag
        offset = offsets[t]
        lo, hi = max(start, -offset), min(stop, n - offset)
        if lo >= hi:
            continue
        dst_re, dst_im = out_re[lo:hi], out_im[lo:hi]
        src_re = samples_re[lo + offset : hi + offset]
        src_im = samples_im[lo + offset : hi + offset]
        for i in range(hi - lo):
            c, d = src_re[i], src_im[i]
            dst_re[i] += a * c - b * d
            dst_im[i] += a * d + b * c


@njit(cache=True)
def _is_preamble(m: np.ndarray, j: int, min_level: float) -> bool:
    """demod._is_preamble on a float64 array: antirez's comparisons, the noise
    gate and the quiet gaps, with the same arithmetic. Every test is evaluated
    (with & rather than `and`), which gives the same answer without branches."""
    m0, m1, m2, m3, m4 = m[j], m[j + 1], m[j + 2], m[j + 3], m[j + 4]
    m5, m6, m7, m8, m9 = m[j + 5], m[j + 6], m[j + 7], m[j + 8], m[j + 9]
    shape = (
        (m0 > m1)
        & (m1 < m2)
        & (m2 > m3)
        & (m3 < m0)
        & (m4 < m0)
        & (m5 < m0)
        & (m6 < m0)
        & (m7 > m8)
        & (m8 < m9)
        & (m9 > m6)
    )
    pulses = m0 + m2 + m7 + m9
    loud = not (pulses / 4 < min_level)
    quiet = pulses / 6
    gaps = (
        (m4 < quiet)
        & (m5 < quiet)
        & (m[j + 11] < quiet)
        & (m[j + 12] < quiet)
        & (m[j + 13] < quiet)
        & (m[j + 14] < quiet)
    )
    return shape & loud & gaps


@njit(cache=True, nogil=True)
def preamble_mask(m: np.ndarray, min_level: float, mask: np.ndarray, start: int, stop: int) -> None:
    """mask[j] = _is_preamble(m, j, min_level) for j = start .. stop - 1. Each j
    is independent, so separate ranges can be filled by separate threads."""
    for j in range(start, stop):
        mask[j] = _is_preamble(m, j, min_level)


RADIX = 1 << 16  # selection works on 16 bits of the key at a time


@njit(cache=True)
def _rank_in(counts: np.ndarray, rank: int) -> tuple[int, int]:
    """The bin holding the rank-th smallest key (0-based), and how many keys lie below it."""
    below, b = 0, 0
    while below + counts[b] <= rank:
        below += counts[b]
        b += 1
    return b, below


@njit(cache=True)
def order_statistics(keys: np.ndarray, first: int, second: int) -> tuple[int, int, bool]:
    """The first-th and second-th smallest (0-based) of `keys`, the bit patterns
    (uint32) of non-negative float32 values, by radix selection.

    For non-negative floats the bit patterns sort exactly as the values do. So a
    histogram of the top 16 bits says which bin holds each wanted rank, and a
    histogram of the low 16 bits of the keys in that bin finds the key itself:
    two passes over the data instead of the partial sort np.median does. Returns
    the two keys and True, or False if any value is negative, infinite or NaN.
    """
    high = np.zeros(RADIX, dtype=np.int64)
    for i in range(keys.shape[0]):
        if keys[i] >= 0x7F800000:  # sign bit set, or all-ones exponent
            return 0, 0, False
        high[keys[i] >> 16] += 1
    found = np.zeros(2, dtype=np.int64)
    ranks = (first, second)
    low = np.zeros(RADIX, dtype=np.int64)
    low_bin = -1
    for t in range(2):
        b, below = _rank_in(high, ranks[t])
        if b != low_bin:
            low[:] = 0
            for i in range(keys.shape[0]):
                if keys[i] >> 16 == b:
                    low[keys[i] & (RADIX - 1)] += 1
            low_bin = b
        lo, _ = _rank_in(low, ranks[t] - below)
        found[t] = (b << 16) | lo
    return found[0], found[1], True


# --- Per candidate: the retry chain ------------------------------------------------


@njit(cache=True)
def fit_preamble_phase(
    m: np.ndarray, j: int, phase_grid: np.ndarray, templates: np.ndarray
) -> tuple[int, float]:
    """demod.fit_preamble_phase: least squares over the phase grid, ties broken as
    Python's tuple comparison of (residual, phi, amplitude) does. Returns the
    index of the best phi in phase_grid, and the amplitude."""
    best_residual, best_phi, best_amplitude, best = np.inf, 0.0, 0.0, 0
    for g in range(phase_grid.shape[0]):
        dot = 0.0
        norm = 0.0
        for i in range(templates.shape[1]):
            dot += m[j - 1 + i] * templates[g, i]
        for i in range(templates.shape[1]):
            norm += templates[g, i] * templates[g, i]
        amplitude = dot / norm
        residual = 0.0
        for i in range(templates.shape[1]):
            residual += (m[j - 1 + i] - amplitude * templates[g, i]) ** 2
        phi = phase_grid[g]
        if residual < best_residual or (
            residual == best_residual
            and (phi < best_phi or (phi == best_phi and amplitude < best_amplitude))
        ):
            best_residual, best_phi, best_amplitude, best = residual, phi, amplitude, g
    return best, best_amplitude


@njit(cache=True)
def fit_preambles(
    m: np.ndarray, starts: np.ndarray, phase_grid: np.ndarray, templates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """fit_preamble_phase at each of `starts`: (phase indices, amplitudes)."""
    indices = np.zeros(starts.shape[0], dtype=np.int64)
    amplitudes = np.zeros(starts.shape[0])
    for c in range(starts.shape[0]):
        indices[c], amplitudes[c] = fit_preamble_phase(m, starts[c], phase_grid, templates)
    return indices, amplitudes


@njit(cache=True)
def _occupancy(nbits: int) -> np.ndarray:
    """The preamble's pulses as 1, each data slot as 0.5 (undecided), as in demod."""
    occupancy = np.zeros(PREAMBLE_SAMPLES + 2 * nbits + SLOT_REACH + 1)
    occupancy[0] = occupancy[2] = occupancy[7] = occupancy[9] = 1.0
    for s in range(PREAMBLE_SAMPLES, PREAMBLE_SAMPLES + 2 * nbits):
        occupancy[s] = 0.5
    return occupancy


@njit(cache=True)
def _signed_real(weights: np.ndarray, occupancy: np.ndarray, n: int) -> float:
    """demod._signed for real weights; slots outside `occupancy` count as empty."""
    total = 0.0
    for i in range(TAPS):
        slot = n - (i - SLOT_REACH)
        value = occupancy[slot] if 0 <= slot < occupancy.shape[0] else 0.0
        total += weights[i] * value
    return total


@njit(cache=True)
def _signed_complex(
    weights_re: np.ndarray, weights_im: np.ndarray, occupancy: np.ndarray, n: int
) -> complex:
    """demod._signed for complex weights (a complex weight times a real occupancy)."""
    total_re = 0.0
    total_im = 0.0
    for i in range(TAPS):
        slot = n - (i - SLOT_REACH)
        value = occupancy[slot] if 0 <= slot < occupancy.shape[0] else 0.0
        total_re += weights_re[i] * value
        total_im += weights_im[i] * value
    return complex(total_re, total_im)


@njit(cache=True)
def decision_feedback_magnitude(
    observed: np.ndarray, nbits: int, phi: float, weights: np.ndarray, amplitude: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """demod.slice_with_phase's decision feedback. Returns (bits, confidences, pulses)."""
    occupancy = _occupancy(nbits)
    bits = np.zeros(nbits, dtype=np.uint8)
    confidences = np.zeros(nbits)
    pulses = np.zeros(nbits)
    for step in range(nbits):
        k = step if phi >= 0 else nbits - 1 - step
        first = PREAMBLE_SAMPLES + 2 * k
        a, b = observed[first], observed[first + 1]
        occupancy[first], occupancy[first + 1] = 1.0, 0.0
        err_one = (
            abs(a - amplitude * abs(_signed_real(weights, occupancy, first))) ** 2
            + abs(b - amplitude * abs(_signed_real(weights, occupancy, first + 1))) ** 2
        )
        occupancy[first], occupancy[first + 1] = 0.0, 1.0
        err_zero = (
            abs(a - amplitude * abs(_signed_real(weights, occupancy, first))) ** 2
            + abs(b - amplitude * abs(_signed_real(weights, occupancy, first + 1))) ** 2
        )
        bits[k] = 1 if err_one < err_zero else 0
        if bits[k]:
            occupancy[first], occupancy[first + 1] = 1.0, 0.0
        else:
            occupancy[first], occupancy[first + 1] = 0.0, 1.0
        confidences[k] = abs(a - b)
        pulses[k] = max(abs(a), abs(b))
    return bits, confidences, pulses


@njit(cache=True)
def decision_feedback_coherent(
    observed: np.ndarray,
    nbits: int,
    phi: float,
    weights_re: np.ndarray,
    weights_im: np.ndarray,
    c: complex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """demod.slice_coherent's decision feedback. Returns (bits, confidences, pulses)."""
    occupancy = _occupancy(nbits)
    bits = np.zeros(nbits, dtype=np.uint8)
    confidences = np.zeros(nbits)
    pulses = np.zeros(nbits)
    for step in range(nbits):
        k = step if phi >= 0 else nbits - 1 - step
        first = PREAMBLE_SAMPLES + 2 * k
        a, b = observed[first], observed[first + 1]
        occupancy[first], occupancy[first + 1] = 1.0, 0.0
        err_one = (
            abs(a - c * _signed_complex(weights_re, weights_im, occupancy, first)) ** 2
            + abs(b - c * _signed_complex(weights_re, weights_im, occupancy, first + 1)) ** 2
        )
        occupancy[first], occupancy[first + 1] = 0.0, 1.0
        err_zero = (
            abs(a - c * _signed_complex(weights_re, weights_im, occupancy, first)) ** 2
            + abs(b - c * _signed_complex(weights_re, weights_im, occupancy, first + 1)) ** 2
        )
        bits[k] = 1 if err_one < err_zero else 0
        if bits[k]:
            occupancy[first], occupancy[first + 1] = 1.0, 0.0
        else:
            occupancy[first], occupancy[first + 1] = 0.0, 1.0
        confidences[k] = abs(a - b)
        pulses[k] = max(abs(a), abs(b))
    return bits, confidences, pulses


@njit(cache=True)
def _occupied(bits: np.ndarray, n_samples: int) -> np.ndarray:
    """1.0 where a slot holds a pulse (the preamble's four, then one per bit),
    indexed by slot + OCCUPIED_OFFSET for slots -1 - SLOT_REACH upwards."""
    occupied = np.zeros(n_samples + 2 * OCCUPIED_OFFSET)
    occupied[0 + OCCUPIED_OFFSET] = occupied[2 + OCCUPIED_OFFSET] = 1.0
    occupied[7 + OCCUPIED_OFFSET] = occupied[9 + OCCUPIED_OFFSET] = 1.0
    for k in range(bits.shape[0]):
        slot = PREAMBLE_SAMPLES + 2 * k + (0 if bits[k] else 1)
        occupied[slot + OCCUPIED_OFFSET] = 1.0
    return occupied


@njit(cache=True)
def matched_filter(
    z: np.ndarray,
    bits: np.ndarray,
    weights_re: np.ndarray,
    weights_im: np.ndarray,
    rotations_re: np.ndarray,
    rotations_im: np.ndarray,
    shapes: np.ndarray,
) -> tuple[int, complex]:
    """The best frequency for demod.estimate_carrier's matched filter.

    z: samples n = 0 .. N-1 (slot index n - 1); bits: the decode being tested;
    weights: (k, omega), split into real and imaginary parts; rotations: (n, omega),
    likewise. Returns (index of the best omega, its matched sum). Sums run sample
    by sample, so they round differently from NumPy's matrix products in the last
    bits.

    A sample's predicted shape only depends on which of its 7 neighbouring slots
    hold pulses, so the shape is computed once per pattern seen, not per sample.
    The loops put omega innermost, over contiguous real and imaginary arrays, so
    the compiler can use vector instructions. `shapes` is scratch space for the
    shapes, (3, 2**7, at least n_omega), reused between calls: allocating it
    afresh each time costs more than the arithmetic, and on Windows large
    allocations from many threads at once queue up for the operating system.
    """
    n_samples, n_omega = z.shape[0], weights_re.shape[1]
    occupied = _occupied(bits, n_samples)
    patterns = np.zeros(n_samples, dtype=np.int64)
    for n in range(n_samples):
        pattern = 0
        for i in range(TAPS):
            slot = (n - 1) - (i - SLOT_REACH)
            if occupied[slot + OCCUPIED_OFFSET] != 0.0:
                pattern |= 1 << i
        patterns[n] = pattern

    shape_re, shape_im, shape_energy = shapes[0], shapes[1], shapes[2]
    done = np.zeros(1 << TAPS, dtype=np.bool_)
    for n in range(n_samples):
        pattern = patterns[n]
        if done[pattern]:
            continue
        done[pattern] = True
        sr = shape_re[pattern, :n_omega]
        si = shape_im[pattern, :n_omega]
        se = shape_energy[pattern, :n_omega]
        sr[:] = 0.0
        si[:] = 0.0
        for i in range(TAPS):
            if pattern & (1 << i):
                wr, wi = weights_re[i], weights_im[i]
                for o in range(n_omega):
                    sr[o] += wr[o]
                    si[o] += wi[o]
        for o in range(n_omega):
            se[o] = sr[o] * sr[o] + si[o] * si[o]

    matched_re = np.zeros(n_omega)
    matched_im = np.zeros(n_omega)
    energy = np.zeros(n_omega)
    for n in range(n_samples):
        a, b = z[n].real, z[n].imag
        pattern = patterns[n]
        sr = shape_re[pattern, :n_omega]
        si = shape_im[pattern, :n_omega]
        se = shape_energy[pattern, :n_omega]
        rr, ri = rotations_re[n], rotations_im[n]
        for o in range(n_omega):
            # z[n] * rotation, then times conj(shape)
            x = a * rr[o] - b * ri[o]
            y = a * ri[o] + b * rr[o]
            matched_re[o] += x * sr[o] + y * si[o]
            matched_im[o] += y * sr[o] - x * si[o]
            energy[o] += se[o]

    best, best_metric = 0, -1.0
    for o in range(n_omega):
        metric = (matched_re[o] * matched_re[o] + matched_im[o] * matched_im[o]) / energy[o]
        if metric > best_metric:
            best, best_metric = o, metric
    return best, complex(matched_re[best], matched_im[best])


class RetryTables(NamedTuple):
    """demod's weights and rotations for the retries, as arrays (demod_fast._Tables
    builds them). Weights are indexed by phase (PHASE_GRID's index) first."""

    phase_grid: np.ndarray  # PHASE_GRID
    real_weights: np.ndarray  # (phase, k): demod._weights
    coarse_re: np.ndarray  # (phase, k, omega): demod._coarse_weights, transposed
    coarse_im: np.ndarray
    fine_re: np.ndarray  # (phase, coarse, k, offset): _complex_weights on the fine grids
    fine_im: np.ndarray
    rotations_re: np.ndarray  # (n, omega): demod._rotations' coarse rotations
    rotations_im: np.ndarray
    offsets_re: np.ndarray  # (n, offset): demod._rotations' offset rotations
    offsets_im: np.ndarray
    freq_grid: np.ndarray  # FREQ_GRID
    fine_offsets: np.ndarray  # FINE_OFFSETS


class Chains(NamedTuple):
    """Retries to compute: one (start, length) each, with its preamble fit."""

    starts: np.ndarray  # j0
    lengths: np.ndarray  # n, 56 or 112
    phase_indices: np.ndarray  # the fit's phi, as an index into PHASE_GRID
    amplitudes: np.ndarray  # the fit's amplitude


class ChainResults(NamedTuple):
    """Each chain's rounds. `words` packs a round's bits: bits 1-56 in word 0,
    bits 57-112 in word 1, most significant first."""

    words: np.ndarray  # (chain, round, 2), int64
    confidences: np.ndarray  # (chain, round, bit); a short message fills the first 56
    pulses: np.ndarray


def chain_results(count: int) -> ChainResults:
    return ChainResults(
        np.zeros((count, ROUNDS, 2), dtype=np.int64),
        np.zeros((count, ROUNDS, LONG_BITS)),
        np.zeros((count, ROUNDS, LONG_BITS)),
    )


@njit(cache=True)
def coherent_round(
    samples: np.ndarray,
    j: int,
    nbits: int,
    g: int,
    amplitude: float,
    previous: np.ndarray,
    tables: RetryTables,
    shapes: np.ndarray,
    fine_rotations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """demod.estimate_carrier from the bits `previous`, then demod.slice_coherent,
    for phase index g. The rotations are _rotations for the longest message
    (shorter ones use its first rows). `shapes` and `fine_rotations` (2, samples,
    offsets) are scratch space.
    """
    length = PREAMBLE_SAMPLES + 2 * nbits + 1  # samples j - 1 onwards
    z = np.empty(length, dtype=np.complex128)
    for n in range(length):
        z[n] = samples[j - 1 + n]
    rotations_re, rotations_im = tables.rotations_re, tables.rotations_im
    coarse, _ = matched_filter(
        z,
        previous,
        tables.coarse_re[g],
        tables.coarse_im[g],
        rotations_re[:length],
        rotations_im[:length],
        shapes,
    )
    # The fine grid's rotations: the coarse column times the offsets' rotations.
    offsets_re, offsets_im = tables.offsets_re, tables.offsets_im
    fine_re, fine_im = fine_rotations[0, :length], fine_rotations[1, :length]
    for n in range(length):
        a, b = rotations_re[n, coarse], rotations_im[n, coarse]
        for o in range(offsets_re.shape[1]):
            c, d = offsets_re[n, o], offsets_im[n, o]
            fine_re[n, o] = a * c - b * d
            fine_im[n, o] = a * d + b * c
    weights_re, weights_im = tables.fine_re[g, coarse], tables.fine_im[g, coarse]
    fine, matched = matched_filter(z, previous, weights_re, weights_im, fine_re, fine_im, shapes)
    theta0 = math.atan2(matched.imag, matched.real)  # cmath.phase
    omega = tables.freq_grid[coarse] + tables.fine_offsets[fine]

    # slice_coherent: take the carrier out, then decision feedback.
    span = PREAMBLE_SAMPLES + 2 * nbits
    observed = np.empty(span, dtype=np.complex128)
    for n in range(span):
        rotation = cmath.exp(complex(0.0, -omega * n))  # np.exp(-1j * omega * n)
        observed[n] = np.complex128(samples[j + n]) * rotation
    c = complex(amplitude * math.cos(theta0), amplitude * math.sin(theta0))
    return decision_feedback_coherent(
        observed,
        nbits,
        tables.phase_grid[g],
        np.ascontiguousarray(weights_re[:, fine]),
        np.ascontiguousarray(weights_im[:, fine]),
        c,
    )


@njit(cache=True)
def _pack(bits: np.ndarray, words: np.ndarray) -> None:
    """Bits 1-56 into words[0], bits 57 onwards into words[1], first bit highest."""
    words[0] = words[1] = 0
    for k in range(bits.shape[0]):
        words[k // 56] = (words[k // 56] << 1) | bits[k]


@njit(cache=True)
def _retry_chain(
    c: int,
    original: np.ndarray,
    samples: np.ndarray,
    chains: Chains,
    tables: RetryTables,
    results: ChainResults,
    shapes: np.ndarray,
    fine_rotations: np.ndarray,
) -> None:
    """Chain c's rounds, written into row c of `results`.

    A coherent round depends only on the bits of the round before it. So when a
    round reproduces the bits it started from, the next round would repeat it
    exactly, and is copied instead of computed.
    """
    j, nbits, g = chains.starts[c], chains.lengths[c], chains.phase_indices[c]
    amplitude = chains.amplitudes[c]
    observed = original[j : j + PREAMBLE_SAMPLES + 2 * nbits]
    bits, confidences, pulses = decision_feedback_magnitude(
        observed, nbits, tables.phase_grid[g], tables.real_weights[g], amplitude
    )
    repeated = False
    for r in range(ROUNDS):
        if r > 0 and not repeated:
            previous = bits
            bits, confidences, pulses = coherent_round(
                samples, j, nbits, g, amplitude, previous, tables, shapes, fine_rotations
            )
            repeated = np.array_equal(bits, previous)
        _pack(bits, results.words[c, r])
        results.confidences[c, r, :nbits] = confidences
        results.pulses[c, r, :nbits] = pulses


@njit(cache=True, nogil=True)
def retry_chains(
    first: int,
    stop: int,
    original: np.ndarray,
    samples: np.ndarray,
    chains: Chains,
    tables: RetryTables,
    results: ChainResults,
) -> None:
    """Every round of demod._try_message's retries for chains first .. stop - 1,
    written into their rows of `results` (see chain_results).

    Round 0 is decision feedback on the magnitudes; rounds 1 and 2 are coherent,
    each estimating the carrier from the round before. Each chain is independent
    of the others, and this runs without Python's global interpreter lock, so
    several threads can each work on their own range of chains at once.
    """
    shapes = np.empty((3, 1 << TAPS, tables.coarse_re.shape[2]))
    fine_rotations = np.empty((2, tables.rotations_re.shape[0], tables.offsets_re.shape[1]))
    for c in range(first, stop):
        _retry_chain(c, original, samples, chains, tables, results, shapes, fine_rotations)
