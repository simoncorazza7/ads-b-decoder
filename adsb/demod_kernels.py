"""Compiled inner loops for the fast demodulator.

Each function re-states one of demod.py's inner loops over plain NumPy arrays so
that Numba can compile it, doing the same arithmetic in the same order; demod.py
remains the readable statement of what is computed, and tests/test_demod_fast.py
checks the results agree. Without Numba (it is the optional "fast" extra) the
same functions run as ordinary Python: correct, just slow.
"""

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised only without the fast extra

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        """No-op stand-in for numba.njit."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda function: function


PREAMBLE_SAMPLES = 16
SLOT_REACH = 3  # must match demod.SLOT_REACH
# matched_filter looks at slots from -1 - SLOT_REACH upwards; this keeps indices >= 0.
OCCUPIED_OFFSET = SLOT_REACH + 1


@njit(cache=True)
def _signed_real(weights: np.ndarray, occupancy: np.ndarray, n: int) -> float:
    """demod._signed for real weights; slots outside `occupancy` count as empty."""
    total = 0.0
    for i in range(2 * SLOT_REACH + 1):
        slot = n - (i - SLOT_REACH)
        value = occupancy[slot] if 0 <= slot < occupancy.shape[0] else 0.0
        total += weights[i] * value
    return total


@njit(cache=True)
def _signed_complex(weights: np.ndarray, occupancy: np.ndarray, n: int) -> complex:
    """demod._signed for complex weights."""
    total = 0j
    for i in range(2 * SLOT_REACH + 1):
        slot = n - (i - SLOT_REACH)
        value = occupancy[slot] if 0 <= slot < occupancy.shape[0] else 0.0
        total += weights[i] * value
    return total


@njit(cache=True)
def _occupancy(nbits: int) -> np.ndarray:
    """The preamble's pulses as 1, each data slot as 0.5 (undecided), as in demod."""
    occupancy = np.zeros(PREAMBLE_SAMPLES + 2 * nbits + SLOT_REACH + 1)
    occupancy[0] = occupancy[2] = occupancy[7] = occupancy[9] = 1.0
    for s in range(PREAMBLE_SAMPLES, PREAMBLE_SAMPLES + 2 * nbits):
        occupancy[s] = 0.5
    return occupancy


@njit(cache=True)
def decision_feedback_magnitude(
    observed: np.ndarray, nbits: int, phi: float, weights: np.ndarray, amplitude: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """demod.slice_with_phase's decision feedback. Returns (bits, confidences, pulses)."""
    occupancy = _occupancy(nbits)
    bits = np.zeros(nbits, dtype=np.int64)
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
    observed: np.ndarray, nbits: int, phi: float, weights: np.ndarray, c: complex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """demod.slice_coherent's decision feedback. Returns (bits, confidences, pulses)."""
    occupancy = _occupancy(nbits)
    bits = np.zeros(nbits, dtype=np.int64)
    confidences = np.zeros(nbits)
    pulses = np.zeros(nbits)
    for step in range(nbits):
        k = step if phi >= 0 else nbits - 1 - step
        first = PREAMBLE_SAMPLES + 2 * k
        a, b = observed[first], observed[first + 1]
        occupancy[first], occupancy[first + 1] = 1.0, 0.0
        err_one = (
            abs(a - c * _signed_complex(weights, occupancy, first)) ** 2
            + abs(b - c * _signed_complex(weights, occupancy, first + 1)) ** 2
        )
        occupancy[first], occupancy[first + 1] = 0.0, 1.0
        err_zero = (
            abs(a - c * _signed_complex(weights, occupancy, first)) ** 2
            + abs(b - c * _signed_complex(weights, occupancy, first + 1)) ** 2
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
def fit_preamble_phase(
    m: np.ndarray, j: int, phase_grid: np.ndarray, templates: np.ndarray
) -> tuple[float, float]:
    """demod.fit_preamble_phase: least squares over the phase grid, ties broken as
    Python's tuple comparison of (residual, phi, amplitude) does."""
    best_residual, best_phi, best_amplitude = np.inf, 0.0, 0.0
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
            best_residual, best_phi, best_amplitude = residual, phi, amplitude
    return best_phi, best_amplitude


@njit(cache=True)
def matched_filter(
    z: np.ndarray, occupied: np.ndarray, weights: np.ndarray, rotations: np.ndarray
) -> tuple[int, complex]:
    """The best frequency for demod.estimate_carrier's matched filter.

    z: samples n = 0 .. N-1 (slot index n - 1); occupied: 1.0 where a slot holds
    a pulse, indexed by slot + OCCUPIED_OFFSET; weights: (omega, k); rotations: (n, omega).
    Returns (index of the best omega, its matched sum). Sums run sample by sample,
    so they round differently from NumPy's matrix products in the last bits.
    """
    best, best_metric, best_matched = 0, -1.0, 0j
    for o in range(weights.shape[0]):
        matched = 0j
        energy = 0.0
        for n in range(z.shape[0]):
            shape = 0j
            for i in range(2 * SLOT_REACH + 1):
                slot = (n - 1) - (i - SLOT_REACH)
                if occupied[slot + OCCUPIED_OFFSET] != 0.0:
                    shape += weights[o, i]
            matched += z[n] * rotations[n, o] * np.conj(shape)
            energy += shape.real * shape.real + shape.imag * shape.imag
        metric = (matched.real * matched.real + matched.imag * matched.imag) / energy
        if metric > best_metric:
            best, best_metric, best_matched = o, metric, matched
    return best, best_matched
