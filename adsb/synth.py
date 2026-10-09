"""Synthetic 1090 MHz IQ signals, written to files only. Nothing here transmits.

The signal model
----------------
A Mode S reply is pulse-position modulated in 0.5 us "slots", which at 2 MS/s
is one output sample each:

    preamble   pulses in slots 0, 2, 7 and 9 (0, 1.0, 3.5 and 4.5 us)
    data       from slot 16 (8 us), two slots per bit: a pulse in the first
               slot is a 1, a pulse in the second slot is a 0

Each burst is built at 20 MS/s (10 high-rate samples per slot) as rectangular
pulses, then

1. multiplied by the carrier left after tuning: a random phase per message
   and a small frequency offset (transponders may be up to 1 MHz off; RTL-SDR
   crystals add a few kHz);
2. low-pass filtered at 1 MHz with a windowed-sinc FIR, standing in for the
   RTL-SDR's bandwidth. This is why real pulses spill into neighbouring
   samples;
3. decimated by 10 to 2 MS/s.

Timing: output sample n is the instant n * 0.5 us. A burst's start is given in
20 MS/s samples, so it can fall between output samples in 0.05 us steps. When a
sample falls at the centre of each slot the message is "aligned"; when samples
fall on slot edges it is half a sample off, the hard case for a demodulator.

Bursts are added into the output, so overlapping messages superpose as two
real transponders' signals do. Complex Gaussian noise is added at 2 MS/s.

SNR is defined as the pulse amplitude before the receiver filter, squared, over
the complex noise power per 2 MS/s sample: A = noise_rms * 10**(snr_db / 20).
The filter costs a little: the centre sample of an aligned, isolated 0.5 us
pulse reaches about 0.87 A (-1.2 dB). Pulses 1 us apart pull each other down a
few percent more (the first preamble pulse reaches about 0.85 A), and a
frequency offset changes pulse shapes by about 0.2% of A per 10 kHz, because
it moves the spectrum against the filter's edges.
"""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from adsb.bits import bits

OVERSAMPLE = 10  # 20 MS/s build rate / 2 MS/s output rate
HI_RATE_HZ = 20_000_000
PREAMBLE_SLOTS = (0, 2, 7, 9)
DATA_START_SLOT = 16
RECEIVER_CUTOFF_HZ = 1_000_000
FILTER_TAPS = 129  # odd, so the filter has a whole-sample delay


@dataclass(frozen=True)
class Transmission:
    """One message on the air."""

    start_hi: int  # preamble leading edge, in 20 MS/s samples from the start of the file
    msg: int
    nbits: int
    amplitude: float  # pulse amplitude before the receiver filter, in ADC counts
    phase_rad: float
    freq_offset_hz: float


def amplitude_for_snr(snr_db: float, noise_rms: float) -> float:
    """Pulse amplitude giving `snr_db` against complex noise of RMS `noise_rms` (see above)."""
    return noise_rms * 10 ** (snr_db / 20)


def ppm_slots(msg: int, nbits: int) -> np.ndarray:
    """Return which 0.5 us slots hold a pulse: the preamble, then two slots per bit."""
    slots = np.zeros(DATA_START_SLOT + 2 * nbits, dtype=bool)
    slots[list(PREAMBLE_SLOTS)] = True
    for k in range(nbits):
        bit = bits(msg, nbits, k + 1, k + 1)
        slots[DATA_START_SLOT + 2 * k + (0 if bit else 1)] = True
    return slots


def ppm_envelope(msg: int, nbits: int) -> np.ndarray:
    """The pulse envelope at 20 MS/s: OVERSAMPLE * slots + 1 samples.

    Slot k's pulse covers 20 MS/s samples 10k .. 10k + 10, with half weight on
    both ends: a rectangle sampled by the trapezoidal rule. Its centre is then
    exactly 10k + 5, the slot's centre. (Ten full-weight samples 10k .. 10k + 9
    would centre it at 10k + 4.5, putting every message 0.05 output samples
    early.) Adjacent pulses meet at weight 0.5 + 0.5 = 1.
    """
    envelope = np.zeros(len(ppm_slots(msg, nbits)) * OVERSAMPLE + 1)
    for k in np.flatnonzero(ppm_slots(msg, nbits)).tolist():
        start = k * OVERSAMPLE
        envelope[start] += 0.5
        envelope[start + 1 : start + OVERSAMPLE] += 1.0
        envelope[start + OVERSAMPLE] += 0.5
    return envelope


def lowpass_taps(
    cutoff_hz: float = RECEIVER_CUTOFF_HZ, rate_hz: float = HI_RATE_HZ, ntaps: int = FILTER_TAPS
) -> np.ndarray:
    """A windowed-sinc low-pass FIR (Hamming window), normalised to unity gain at DC."""
    n = np.arange(ntaps) - (ntaps - 1) / 2
    fc = cutoff_hz / rate_hz
    taps = 2 * fc * np.sinc(2 * fc * n) * np.hamming(ntaps)
    return taps / taps.sum()


def _pad(taps: np.ndarray) -> int:
    """High-rate samples of margin each side of a burst for the filter's ringing."""
    delay = (len(taps) - 1) // 2
    return math.ceil(delay / OVERSAMPLE) * OVERSAMPLE


def render_burst(tx: Transmission, taps: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """Return (index of the first output sample, complex64 samples at 2 MS/s) for one burst."""
    taps = lowpass_taps() if taps is None else taps
    delay = (len(taps) - 1) // 2
    pad = _pad(taps)
    base, subsample = divmod(tx.start_hi, OVERSAMPLE)

    envelope = ppm_envelope(tx.msg, tx.nbits)
    lead = pad + subsample  # high-rate index of the preamble's leading edge
    n_hi = math.ceil((lead + len(envelope) + pad) / OVERSAMPLE) * OVERSAMPLE
    x = np.zeros(n_hi, dtype=complex)
    x[lead : lead + len(envelope)] = envelope

    t_s = (np.arange(n_hi) - lead) / HI_RATE_HZ  # time since the preamble's leading edge
    x *= tx.amplitude * np.exp(1j * (2 * np.pi * tx.freq_offset_hz * t_s + tx.phase_rad))

    # The full convolution's sample i is the filtered signal at x index i - delay,
    # so x index 10k, which is output sample k, is at i = 10k + delay.
    filtered = np.convolve(x, taps)
    samples = filtered[delay : delay + n_hi : OVERSAMPLE].astype(np.complex64)
    return base - pad // OVERSAMPLE, samples


def render(
    transmissions: Sequence[Transmission],
    n_samples: int,
    *,
    noise_rms: float,
    rng: np.random.Generator,
    chunk_samples: int = 1_000_000,
) -> Iterator[np.ndarray]:
    """Yield the 2 MS/s signal in chunks: noise plus every burst, cut off at `n_samples`.

    Bursts are made only when needed, so long files never sit in memory whole.
    """
    taps = lowpass_taps()
    pad_out = _pad(taps) // OVERSAMPLE
    pending = sorted(transmissions, key=lambda t: t.start_hi)
    next_tx = 0
    active: list[tuple[int, np.ndarray]] = []  # bursts that may still reach later chunks

    for c0 in range(0, n_samples, chunk_samples):
        c1 = min(c0 + chunk_samples, n_samples)
        noise = rng.standard_normal((2, c1 - c0)) * (noise_rms / math.sqrt(2))
        out = (noise[0] + 1j * noise[1]).astype(np.complex64)

        while next_tx < len(pending) and pending[next_tx].start_hi // OVERSAMPLE - pad_out < c1:
            active.append(render_burst(pending[next_tx], taps))
            next_tx += 1
        for first, samples in active:
            lo, hi = max(first, c0), min(first + len(samples), c1)
            if lo < hi:
                out[lo - c0 : hi - c0] += samples[lo - first : hi - first]
        active = [(first, s) for first, s in active if first + len(s) > c1]
        yield out
