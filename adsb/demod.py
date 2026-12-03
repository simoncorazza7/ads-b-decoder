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

Messages half a sample off
--------------------------
Real signals aren't sample-aligned. When a message arrives half a sample off,
every sample straddles two slots: the preamble's samples come out nearly flat,
so step 3's comparisons fail, and each bit's two samples share a slot. Measured
on synthetic signals at 20 dB, steps 1-5 alone decode everything within 0.2
samples of alignment and nothing at 0.4-0.5.

antirez's answer, applyPhaseCorrection() (by Oliver Jowett), rescales each
sample by its neighbour's decoded bit and retries. But it only runs after a
preamble has passed step 3, so it can't rescue the messages whose preambles
fail, which is every one beyond about 0.3 samples. (dump1090-fa and readsb
sidestep the problem by sampling at 2.4 MS/s and trying several phases.)

Our answer has three parts, each found necessary by measuring.

1. Finding the preamble: a second stream. The samples are band-limited (the
   receiver passes about +-1 MHz), so the signal halfway between samples can be
   rebuilt by interpolating the complex samples: half_sample_shift(x)[k] is x at
   k + 1/2. A preamble half a sample off in the original stream is aligned in
   the shifted one. Positions are scanned in half-sample steps, alternating
   streams; once one decodes, the next two are tried too and the best kept.

2. Slicing with the timing known. Interpolation can't rebuild everything: a run
   of equal bits makes pulses in alternating slots, a pattern at exactly the
   Nyquist frequency, which samples on the slot edges see as flat. What
   survives is in the transitions. So when plain slicing fails the CRC,
   fit_preamble_phase measures phi (where the slot centres sit relative to the
   samples) and slice_with_phase predicts each sample from a model of the
   receiver (slot_response: one slot seen through a +-1 MHz low-pass) and the
   bits already decided, picking for each bit the hypothesis that predicts its
   samples better. This is applyPhaseCorrection's idea made explicit.

3. Keeping the sign: coherent slicing. A sample is a sum of pulses through the
   receiver, and its tails (slot_response(1.5) = -0.14) can make that sum
   negative. A magnitude folds -0.33 onto +0.33, next to a real +0.44, so some
   bit patterns become ambiguous half a sample off. estimate_carrier finds the
   carrier's frequency and phase from the whole message (a matched filter on
   the model, with the frequency offset built into the kernel), and
   slice_coherent repeats step 2 on the carrier-aligned complex samples.

Measured at 20 dB with random timing, phase and +-100 kHz offsets: 97.8% of
messages with parts 1-2, 99.8% with all three, and 100% at every tenth of a
sample from 0 to 0.5 (test_demod.py). The CRC still decides; a result's `phase`
says where its preamble's first slot centre sits relative to `sample`, so its
time is (sample + phase) / 2 MS/s.
"""

import cmath
import functools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from adsb.io import SAMPLE_RATE_HZ, Chunk
from adsb.message import (
    ADDRESS_PARITY_DFS,
    KnownAddresses,
    Message,
    check_message,
    message_length,
)

PREAMBLE_SAMPLES = 16
PREAMBLE_PULSES = (0, 2, 7, 9)
PREAMBLE_MIN_SNR = 2.0  # pulses' mean over the noise floor; tuned by docs/snr_sweep.py
FULL_SCALE = 127.5  # ADC counts: an RSSI of 0 dBFS
HALF_SHIFT_TAPS = 16  # needs io.CHUNK_HISTORY >= 7 and CHUNK_OVERLAP >= 240 + 8


@dataclass(frozen=True)
class Demodulated:
    sample: int  # stream index of the preamble's first pulse
    phase: float  # 0 from the original stream, 0.5 from the half-shifted one
    t_s: float  # (sample + phase) / 2 MS/s
    message: Message
    rssi_dbfs: float
    confidence: float  # mean |a - b| over the message's bits, in counts


@dataclass
class PreambleCounts:
    """How the scan fared, for stats.json (stats.py) as dump1090-fa counts it:

    - preambles: positions where the scan stopped because a preamble passed
      (dump1090-fa's "modes"). A message's best-of-three neighbours, and the
      positions inside a message, aren't counted again.
    - unknown_icao: preambles that gave no message, whose plain slicing read as
      an address/parity reply (DF 0, 4, 5, 16, 20, 21, or 24 and up, which
      dump1090-fa treats as one), so we could only have accepted it from an
      address we already knew.
    - bad: the other preambles that gave no message.

    So preambles = messages + unknown_icao + bad. dump1090-fa classifies a
    failure by the best of its tries; here it is the plain slicing's DF.
    """

    preambles: int = 0
    bad: int = 0
    unknown_icao: int = 0

    def failed(self, df: int) -> None:
        """A preamble that gave no message; df is what its plain slicing read."""
        self.preambles += 1
        if df in ADDRESS_PARITY_DFS or df >= 24:
            self.unknown_icao += 1
        else:
            self.bad += 1


@dataclass(frozen=True)
class Progress:
    """A mark among demodulate_chunks' messages (with progress=True): every
    message whose preamble starts before t_s has now been output, and every
    message still to come starts at or after it.

    On live input a quiet sky produces no messages for a while; the marks are
    how whoever reads the messages (tracker.replay) knows time has moved on.
    """

    t_s: float


def magnitude(samples: np.ndarray) -> np.ndarray:
    """|s| of each complex sample, as float32 counts."""
    return np.abs(samples).astype(np.float32)


def _half_shift_taps() -> tuple[np.ndarray, np.ndarray]:
    """Sample offsets -7..8 and Hamming-windowed sinc weights for a half-sample delay."""
    offsets = np.arange(HALF_SHIFT_TAPS) - (HALF_SHIFT_TAPS // 2 - 1)
    weights = np.sinc(offsets - 0.5) * np.hamming(HALF_SHIFT_TAPS)
    return offsets, weights / weights.sum()


def half_sample_shift(samples: np.ndarray) -> np.ndarray:
    """The band-limited signal halfway between samples: result[k] is x at k + 1/2.

    Samples beyond either end count as zero, so the first 7 and last 8 results
    are approximate; chunk history and overlap keep those out of use.
    """
    offsets, weights = _half_shift_taps()
    n = len(samples)
    shifted = np.zeros(n, dtype=np.complex64)
    for offset, weight in zip(offsets.tolist(), weights.tolist(), strict=True):
        # shifted[k] += weight * samples[k + offset], where that index exists
        lo, hi = max(0, -offset), min(n, n - offset)
        if lo < hi:
            shifted[lo:hi] += np.complex64(weight) * samples[lo + offset : hi + offset]
    return shifted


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


SLOT_REACH = 3  # slots further than this from a sample are ignored
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(16)


def slot_response(distance: float) -> float:
    """What a sample sees of a unit pulse in a slot whose centre is `distance`
    samples away, through an ideal 1 MHz receiver.

    At 2 MS/s an ideal +-1 MHz low-pass is sinc(t) = sin(pi t) / (pi t) with t
    in samples, so the answer is the integral of sinc over the slot,
    [distance - 1/2, distance + 1/2]: 0.87 at the centre, 0.59 half a sample
    away, and small but not negligible tails (-0.14 at 1.5 samples).
    """
    tau = distance + 0.5 * _GAUSS_NODES  # Gauss-Legendre nodes mapped onto the slot
    return float(0.5 * np.sum(_GAUSS_WEIGHTS * np.sinc(tau)))


def _weights(phi: float) -> list[float]:
    """slot_response(k - phi) for k = -SLOT_REACH .. SLOT_REACH: what the sample at
    slot index n sees of the slot at index n - k, when slot centres sit phi samples
    after their nominal samples."""
    return [slot_response(k - phi) for k in range(-SLOT_REACH, SLOT_REACH + 1)]


def _signed(weights: Sequence[complex], occupancy: dict[int, float], n: int) -> complex:
    """The signal at slot index n for unit amplitude, before taking its magnitude.
    Pulses within a message share one carrier, so their contributions add; the
    receiver's tails can make the sum negative."""
    total = 0.0
    for k, w in zip(range(-SLOT_REACH, SLOT_REACH + 1), weights, strict=True):
        total += w * occupancy.get(n - k, 0.0)
    return total


def _predict(weights: list[float], occupancy: dict[int, float], n: int, amplitude: float) -> float:
    """The magnitude expected at slot index n."""
    return amplitude * abs(_signed(weights, occupancy, n))


# The preamble as samples j-1 .. j+15 see it, for each phase on the grid.
PHASE_GRID = tuple(round(-0.5 + 0.05 * k, 2) for k in range(21))
_PREAMBLE = {s: 1.0 for s in PREAMBLE_PULSES}
_PREAMBLE_TEMPLATES = tuple(
    tuple(_predict(_weights(phi), _PREAMBLE, n, 1.0) for n in range(-1, 16)) for phi in PHASE_GRID
)


def fit_preamble_phase(m: list[float], j: int) -> tuple[float, float]:
    """Return (phi, amplitude): where the preamble's slot centres sit relative to
    their nominal samples (slot 0's centre is at j + phi), and the pulse amplitude
    before the receiver, by least squares over PHASE_GRID. Needs samples j-1 .. j+15."""
    observed = m[j - 1 : j + 16]
    best = (math.inf, 0.0, 0.0)
    for phi, template in zip(PHASE_GRID, _PREAMBLE_TEMPLATES, strict=True):
        amplitude = sum(o * t for o, t in zip(observed, template, strict=True)) / sum(
            t * t for t in template
        )
        residual = sum((o - amplitude * t) ** 2 for o, t in zip(observed, template, strict=True))
        best = min(best, (residual, phi, amplitude))
    return best[1], best[2]


def _decision_feedback(
    observed: Sequence[complex],
    nbits: int,
    phi: float,
    weights: Sequence[complex],
    predict: Callable[[Sequence[complex], dict[int, float], int], complex],
) -> tuple[int, list[float], list[float]]:
    """Decide bits one at a time. `observed[n]` is the value at slot index n
    (16 is the first data slot); `predict(weights, occupancy, n)` models it.

    Slots already decided count as 0 or 1, slots still undecided as 0.5 (each
    bit has exactly one pulse in its two slots). Bits are decided in the
    direction where the nearest neighbour, half a sample away when |phi| is
    large, is already known: forward from the preamble if phi >= 0 (samples see
    the previous slot), backward from the silence after the message if phi < 0
    (samples see the next slot). For each bit, the hypothesis whose predictions
    for its two samples are closer wins: pulse-then-gap (1) or gap-then-pulse (0).
    """
    data_slots = range(PREAMBLE_SAMPLES, PREAMBLE_SAMPLES + 2 * nbits)
    occupancy = {s: 1.0 for s in PREAMBLE_PULSES} | {s: 0.5 for s in data_slots}
    bits = [0] * nbits
    confidences, pulses = [0.0] * nbits, [0.0] * nbits

    order = range(nbits) if phi >= 0 else reversed(range(nbits))
    for k in order:
        first = PREAMBLE_SAMPLES + 2 * k
        a, b = observed[first], observed[first + 1]
        errors = []
        for pattern in ((1.0, 0.0), (0.0, 1.0)):  # bit 1, then bit 0
            occupancy[first], occupancy[first + 1] = pattern
            errors.append(
                abs(a - predict(weights, occupancy, first)) ** 2
                + abs(b - predict(weights, occupancy, first + 1)) ** 2
            )
        bits[k] = int(errors[0] < errors[1])
        occupancy[first], occupancy[first + 1] = (1.0, 0.0) if bits[k] else (0.0, 1.0)
        confidences[k], pulses[k] = abs(a - b), max(abs(a), abs(b))

    raw = 0
    for bit in bits:
        raw = (raw << 1) | bit
    return raw, confidences, pulses


def slice_with_phase(
    m: list[float], j: int, nbits: int, phi: float, amplitude: float
) -> tuple[int, list[float], list[float]]:
    """Decision-feedback slicing on magnitudes for a message whose slot centres sit
    phi samples after their nominal samples. Returns what _slice returns."""
    observed = m[j : j + PREAMBLE_SAMPLES + 2 * nbits]
    return _decision_feedback(
        observed, nbits, phi, _weights(phi), lambda w, occ, n: amplitude * abs(_signed(w, occ, n))
    )


FREQ_GRID = np.linspace(-0.5, 0.5, 201)  # carrier advance, rad/sample: +-160 kHz at 2 MS/s
_STEP = FREQ_GRID[1] - FREQ_GRID[0]
FINE_OFFSETS = np.linspace(-_STEP, _STEP, 41)  # refined around the coarse peak


def _complex_weights(phi: float, omegas: np.ndarray) -> np.ndarray:
    """slot_response with a carrier offset, for each omega and k = -SLOT_REACH .. SLOT_REACH.

    A pulse's energy at time t reaches the sample at n through the receiver, but
    the carrier has advanced omega (n - t) between them. Measured against the
    carrier at n, the slot whose centre is d samples away contributes
    integral over [d - 1/2, d + 1/2] of sinc(tau) exp(-j omega tau). With
    omega = 0 this is slot_response.
    """
    ks = np.arange(-SLOT_REACH, SLOT_REACH + 1)
    tau = (ks - phi)[:, None] + 0.5 * _GAUSS_NODES[None, :]  # (k, node)
    integrand = np.sinc(tau)[None, :, :] * np.exp(-1j * omegas[:, None, None] * tau[None, :, :])
    return 0.5 * np.einsum("okn,n->ok", integrand, _GAUSS_WEIGHTS)


@functools.cache
def _coarse_weights(phi: float) -> np.ndarray:
    """_complex_weights on FREQ_GRID; phi always comes from PHASE_GRID, so 21 of these."""
    return _complex_weights(phi, FREQ_GRID)


@functools.cache
def _rotations(length: int) -> tuple[np.ndarray, np.ndarray]:
    """exp(-j omega n) for samples n = -1 .. length - 2: on FREQ_GRID, and on FINE_OFFSETS."""
    n = np.arange(-1, length - 1)
    return np.exp(-1j * np.outer(n, FREQ_GRID)), np.exp(-1j * np.outer(n, FINE_OFFSETS))


def _occupancy_matrix(raw: int, nbits: int, span: range) -> np.ndarray:
    """occupancy[n - k] for each slot index n in span and k = -SLOT_REACH .. SLOT_REACH."""
    occupied = set(PREAMBLE_PULSES)
    for k in range(nbits):
        bit = (raw >> (nbits - 1 - k)) & 1
        occupied.add(PREAMBLE_SAMPLES + 2 * k + (0 if bit else 1))
    ks = range(-SLOT_REACH, SLOT_REACH + 1)
    return np.array([[1.0 if n - k in occupied else 0.0 for k in ks] for n in span])


def estimate_carrier(
    samples: np.ndarray, j: int, nbits: int, phi: float, raw: int
) -> tuple[float, float]:
    """Return (theta0, omega): the carrier's phase at sample j and its advance per
    sample, given a first (possibly flawed) decode `raw`.

    For each omega on FREQ_GRID the model predicts the complex signal over the
    whole message, sum over slots of occupancy times _complex_weights, up to an
    unknown complex amplitude c. The omega whose prediction best matches the
    samples once its rotation exp(j omega n) is taken out (a matched filter
    over the full message, so a long baseline) wins, and c's angle is theta0.
    """
    span = range(-1, PREAMBLE_SAMPLES + 2 * nbits)
    z = samples[j - 1 : j + PREAMBLE_SAMPLES + 2 * nbits]
    occupancy = _occupancy_matrix(raw, nbits, span)

    gram = occupancy.T @ occupancy  # (k, k)

    def best_on(grid: np.ndarray, weights: np.ndarray, rotations: np.ndarray) -> tuple[float, int]:
        # The predicted shape is occupancy @ weights.T, (n, omega). Rather than
        # build it, sum over n first: matched = sum_k conj(W) * (occupancy.T @
        # (z * rotations)), energy = W^H (occupancy.T @ occupancy) W. Same result,
        # a fraction of the arithmetic.
        per_slot = occupancy.T @ (z[:, None] * rotations)  # (k, omega)
        matched = np.sum(np.conj(weights.T) * per_slot, axis=0)
        energy = np.einsum("ok,kl,ol->o", np.conj(weights), gram, weights).real
        best = int(np.argmax(np.abs(matched) ** 2 / energy))
        return float(np.angle(matched[best])), best

    # Coarse, then fine: a frequency error accumulates over the message, so
    # theta0 at its start needs omega to better than the coarse step. The
    # rotations exp(-j omega n) only depend on the message length, so they are
    # computed once (_rotations); the fine grid's are the coarse column times
    # a fixed set of small offsets.
    coarse_rotations, offset_rotations = _rotations(len(span))
    _, i = best_on(FREQ_GRID, _coarse_weights(phi), coarse_rotations)
    fine_grid = FREQ_GRID[i] + FINE_OFFSETS
    fine_rotations = coarse_rotations[:, i : i + 1] * offset_rotations
    theta0, k = best_on(fine_grid, _complex_weights(phi, fine_grid), fine_rotations)
    return theta0, float(fine_grid[k])


def slice_coherent(
    samples: np.ndarray,
    j: int,
    nbits: int,
    phi: float,
    amplitude: float,
    theta0: float,
    omega: float,
) -> tuple[int, list[float], list[float]]:
    """Decision-feedback slicing on the complex samples, with the carrier taken out.
    Returns what _slice returns.

    Rotating sample n by -(omega n) leaves amplitude exp(j theta0) times the sum
    of pulses through _complex_weights. Comparing complex values keeps the sign
    that the receiver's tails give a sum, which magnitudes throw away; that sign
    is what separates some bit patterns when a message is half a sample off.
    """
    span = PREAMBLE_SAMPLES + 2 * nbits
    n = np.arange(span)
    observed = (samples[j : j + span] * np.exp(-1j * omega * n)).tolist()
    weights = _complex_weights(phi, np.array([omega]))[0].tolist()
    c = amplitude * cmath.exp(1j * theta0)
    return _decision_feedback(
        observed, nbits, phi, weights, lambda w, occ, k: c * _signed(w, occ, k)
    )


def _accept(
    m: list[float],
    j: int,
    sliced: tuple[int, list[float], list[float]],
    nbits: int,
    known: KnownAddresses,
    sample: int,
    phase: float,
) -> Demodulated | None:
    """Step 5 for one slicing: check it, and build the result if it passes."""
    raw, confidences, pulses = sliced
    t_s = (sample + phase) / SAMPLE_RATE_HZ
    accepted = check_message(raw, nbits, known.at(t_s))  # learn only from the chosen one
    if accepted is None:
        return None
    preamble = [m[j + k] for k in PREAMBLE_PULSES]
    return Demodulated(
        sample=sample,
        phase=phase,
        t_s=t_s,
        message=accepted,
        rssi_dbfs=rssi_dbfs(preamble + pulses),
        confidence=sum(confidences) / nbits,
    )


def _try_message(
    streams: tuple[list[float], list[float]],
    samples: np.ndarray,
    j: int,
    half: int,
    min_level: float,
    known: KnownAddresses,
    chunk_start: int,
) -> Demodulated | None:
    """Steps 3-5 at index j of stream `half` (0 original, 1 shifted). If plain
    slicing fails the CRC, retry on the original stream at the nearest samples:
    decision feedback on magnitudes, then coherently (twice, re-estimating the
    carrier from the better bits)."""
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
        phi, amplitude = fit_preamble_phase(original, j0)
        for n in (nbits, 168 - nbits):  # the plain DF may be wrong; try the other length too
            if j0 + PREAMBLE_SAMPLES + 2 * n > len(original):
                continue
            sliced = slice_with_phase(original, j0, n, phi, amplitude)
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


def _quality(d: Demodulated) -> tuple[bool, float]:
    """Rank candidates: a clean decode beats a corrected one (or a DF11 with an
    IID, which may really be a bit error in its last 7 bits); then confidence."""
    m = d.message
    clean = m.corrected_bit is None and (m.df != 11 or m.confirms_address)
    return clean, d.confidence


def _demodulate_chunk(
    chunk: Chunk, known: KnownAddresses, resume: int, counts: PreambleCounts | None = None
) -> tuple[list[Demodulated], int]:
    """Messages whose preambles this chunk owns, and the stream index to resume from.

    Positions are scanned in half-sample steps: (j, original), (j, shifted),
    (j + 1, original), ... A message near a quarter-sample offset decodes at
    neighbouring positions too, often with an error at the worse one. So once a
    position decodes, the next two are tried as well and the best is kept.
    """
    original = magnitude(chunk.samples)
    min_level = PREAMBLE_MIN_SNR * noise_floor(original)
    streams = (original.tolist(), magnitude(half_sample_shift(chunk.samples)).tolist())

    def attempt(position: int) -> Demodulated | None:
        j, half = divmod(position, 2)
        return _try_message(streams, chunk.samples, j, half, min_level, known, chunk.start)

    def count_failure(position: int) -> None:
        """If a preamble passed at this position (the test _try_message starts
        with), count it as failed (PreambleCounts)."""
        j, half = divmod(position, 2)
        m = streams[half]
        if j + PREAMBLE_SAMPLES + 2 * 56 <= len(m) and _is_preamble(m, j, min_level):
            assert counts is not None
            counts.failed(_slice(m, j, 5)[0])

    found = []
    position = 2 * max(chunk.first_owned, resume - chunk.start)
    while position < 2 * chunk.end_owned:
        first = attempt(position)
        if first is None:
            if counts is not None:
                count_failure(position)
            position += 1
            continue
        if counts is not None:
            counts.preambles += 1
        candidates = [first, attempt(position + 1), attempt(position + 2)]
        best = max((c for c in candidates if c is not None), key=_quality)
        found.append(best)
        if best.message.confirms_address:
            known.confirm(best.message.icao, best.t_s)
        position = 2 * (best.sample - chunk.start + PREAMBLE_SAMPLES + 2 * best.message.nbits)
    return found, max(resume, chunk.start + position // 2)


def demodulate_chunks(
    chunks: Iterable[Chunk],
    known: KnownAddresses | None = None,
    *,
    progress: bool = False,
    counts: PreambleCounts | None = None,
) -> Iterator[Demodulated | Progress]:
    """Demodulate a stream of chunks in order, sharing one set of known addresses.

    With progress=True, a Progress mark follows each chunk's messages. A chunk
    owns the preamble starts up to its end_owned, and the next chunk carries on
    from there, so the mark is at that point's time. `counts`, if given, counts
    the preambles (PreambleCounts) as each chunk is scanned.
    """
    known = KnownAddresses() if known is None else known
    resume = 0
    for chunk in chunks:
        found, resume = _demodulate_chunk(chunk, known, resume, counts)
        yield from found
        if found:
            known.prune(found[-1].t_s)
        if progress:
            yield Progress((chunk.start + chunk.end_owned) / SAMPLE_RATE_HZ)
