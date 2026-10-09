"""The synthetic PPM waveform: pulses, receiver filter, impairments, rendering."""

import numpy as np
import pytest

from adsb.bits import bits
from adsb.synth import (
    OVERSAMPLE,
    Transmission,
    amplitude_for_snr,
    lowpass_taps,
    ppm_envelope,
    ppm_slots,
    render,
    render_burst,
)
from tests.vectors import ALL_VECTORS, DF11_ACQ, DF11_IID, DF18_KLM

MESSAGES = [(int(v.msg_hex, 16), 112) for v in ALL_VECTORS] + [
    (int(DF18_KLM.msg_hex, 16), 112),
    (int(DF11_ACQ.msg_hex, 16), 56),
    (int(DF11_IID.msg_hex, 16), 56),
]
KLM = MESSAGES[0]
HI_RATE_HZ = 20e6


def aligned_start(n0: int) -> int:
    """The 20 MS/s start that puts output sample n0 at the centre of preamble slot 0."""
    return OVERSAMPLE * n0 - OVERSAMPLE // 2


def tx(msg_nbits: tuple[int, int], start_hi: int, **kw: float) -> Transmission:
    msg, nbits = msg_nbits
    return Transmission(
        start_hi=start_hi,
        msg=msg,
        nbits=nbits,
        amplitude=kw.get("amplitude", 50.0),
        phase_rad=kw.get("phase_rad", 0.0),
        freq_offset_hz=kw.get("freq_offset_hz", 0.0),
    )


def silent_render(txs: list[Transmission], n: int, chunk: int = 1_000_000) -> np.ndarray:
    chunks = render(txs, n, noise_rms=0.0, rng=np.random.default_rng(0), chunk_samples=chunk)
    return np.concatenate(list(chunks))


# --- Pulse pattern ----------------------------------------------------------


@pytest.mark.parametrize("msg_nbits", MESSAGES, ids=lambda m: f"{m[0]:X}")
def test_ppm_slots_follow_the_spec(msg_nbits: tuple[int, int]) -> None:
    msg, nbits = msg_nbits
    slots = ppm_slots(msg, nbits)
    assert slots.dtype == bool and len(slots) == 16 + 2 * nbits
    assert [i for i in range(16) if slots[i]] == [0, 2, 7, 9]
    for k in range(nbits):
        first, second = slots[16 + 2 * k], slots[17 + 2 * k]
        assert first != second  # exactly one pulse per bit
        assert first == bool(bits(msg, nbits, k + 1, k + 1))  # pulse first means 1


def test_envelope_pulses_are_centred_on_their_slots() -> None:
    # Regression: ten full-weight samples per slot centred each pulse 0.05
    # output samples early. Each pulse now has half-weight ends.
    slots = ppm_slots(*KLM)
    env = ppm_envelope(*KLM)
    assert len(env) == OVERSAMPLE * len(slots) + 1
    assert env.sum() == pytest.approx(OVERSAMPLE * slots.sum())  # area 1 slot per pulse
    assert set(np.unique(env).tolist()) <= {0.0, 0.5, 1.0}
    lone = [
        k for k in range(1, len(slots) - 1) if slots[k] and not slots[k - 1] and not slots[k + 1]
    ]
    for k in lone[:10]:
        window = env[k * OVERSAMPLE : (k + 1) * OVERSAMPLE + 1]
        centre = np.sum(np.arange(len(window)) * window) / window.sum()
        assert centre == pytest.approx(OVERSAMPLE / 2)


# --- Receiver filter --------------------------------------------------------


def response_db(taps: np.ndarray, freq_hz: float) -> float:
    n = np.arange(len(taps))
    h = np.sum(taps * np.exp(-2j * np.pi * freq_hz * n / HI_RATE_HZ))
    return 20 * np.log10(abs(h))


def test_filter_is_symmetric_with_unity_dc_gain() -> None:
    taps = lowpass_taps()
    assert len(taps) % 2 == 1
    assert np.allclose(taps, taps[::-1])
    assert taps.sum() == pytest.approx(1.0)


def test_filter_passes_the_band_and_stops_above_it() -> None:
    taps = lowpass_taps()
    assert response_db(taps, 0.3e6) > -0.5
    assert response_db(taps, 3e6) < -40
    assert response_db(taps, 5e6) < -40


# --- One burst ----------------------------------------------------------------


@pytest.mark.parametrize("msg_nbits", MESSAGES, ids=lambda m: f"{m[0]:X}")
def test_aligned_clean_burst_carries_the_message(msg_nbits: tuple[int, int]) -> None:
    # A minimal slicer, only to show the waveform encodes the message; M4 builds
    # the real demodulator.
    msg, nbits = msg_nbits
    n0 = 100
    mag = np.abs(silent_render([tx(msg_nbits, aligned_start(n0))], n0 + 300))
    high, low = mag[n0 + np.array([0, 2, 7, 9])], mag[n0 + np.array([1, 3, 4, 5, 6, 8])]
    assert high.min() > 2 * low.max()
    data = mag[n0 + 16 : n0 + 16 + 2 * nbits]
    sliced = int(
        "".join("1" if a > b else "0" for a, b in zip(data[0::2], data[1::2], strict=True)), 2
    )
    assert sliced == msg


def test_lone_pulse_sees_the_documented_filter_loss() -> None:
    # The centre sample of an aligned, isolated 0.5 us pulse is the sum of the
    # taps under it (half weight at the ends): about 0.87 of the amplitude (-1.2 dB).
    taps = lowpass_taps()
    c = (len(taps) - 1) // 2
    gain = taps[c - 4 : c + 5].sum() + 0.5 * (taps[c - 5] + taps[c + 5])
    assert gain == pytest.approx(0.87, abs=0.01)


def test_preamble_pulse_sees_its_neighbour_too() -> None:
    # The first preamble pulse isn't isolated: the second, 1 us later, adds a
    # slightly negative filter tail, so its centre sample is about 0.85 A.
    n0 = 100
    mag = np.abs(silent_render([tx(KLM, aligned_start(n0), amplitude=50.0)], n0 + 300))
    assert mag[n0] / 50.0 == pytest.approx(0.85, abs=0.01)


def test_carrier_phase_leaves_the_magnitude_alone() -> None:
    # A constant phase factor passes straight through the linear filter.
    plain = np.abs(render_burst(tx(KLM, 12_345))[1])
    turned = np.abs(render_burst(tx(KLM, 12_345, phase_rad=2.0))[1])
    assert np.allclose(plain, turned, atol=1e-5 * 50.0)


def test_frequency_offset_barely_changes_the_magnitude() -> None:
    # An offset moves the spectrum against the filter's edges, so pulse shapes
    # change a little: about 0.2% of the amplitude per 10 kHz. At the default
    # 100 kHz maximum the change stays under 2% of the amplitude.
    plain = np.abs(render_burst(tx(KLM, 12_345))[1])
    shifted = np.abs(render_burst(tx(KLM, 12_345, freq_offset_hz=100e3, phase_rad=2.0))[1])
    assert np.max(np.abs(plain - shifted)) < 0.02 * 50.0


def test_shifting_by_one_output_sample_shifts_the_burst_exactly() -> None:
    first, samples = render_burst(tx(KLM, 12_345, freq_offset_hz=50e3, phase_rad=1.0))
    first_later, samples_later = render_burst(
        tx(KLM, 12_345 + OVERSAMPLE, freq_offset_hz=50e3, phase_rad=1.0)
    )
    assert first_later == first + 1
    assert np.array_equal(samples, samples_later)


@pytest.mark.parametrize("subsample", range(OVERSAMPLE))
def test_every_subsample_phase_lands_in_the_same_place(subsample: int) -> None:
    first, samples = render_burst(tx(KLM, 1000 + subsample))
    peak = first + int(np.argmax(np.abs(samples)))
    assert 100 <= peak <= 100 + 16 + 2 * 112  # within the message's span


# --- Rendering a file ---------------------------------------------------------


def test_overlapping_bursts_add() -> None:
    a = tx(KLM, aligned_start(100))
    b = tx(MESSAGES[3], aligned_start(100) + 377, phase_rad=1.3, freq_offset_hz=-40e3)
    both = silent_render([a, b], 800)
    assert np.allclose(both, silent_render([a], 800) + silent_render([b], 800), atol=1e-4)


def test_chunk_size_does_not_change_the_output() -> None:
    txs = [tx(MESSAGES[i % len(MESSAGES)], 997 * i + 3 * i) for i in range(40)]
    whole = silent_render(txs, 6000)
    assert np.array_equal(whole, silent_render(txs, 6000, chunk=257))


def test_bursts_past_the_end_are_cut_off() -> None:
    out = silent_render([tx(KLM, aligned_start(90))], 150)
    assert len(out) == 150


def test_noise_has_the_requested_power() -> None:
    chunks = render([], 1_000_000, noise_rms=5.0, rng=np.random.default_rng(1))
    noise = np.concatenate(list(chunks))
    assert np.mean(np.abs(noise) ** 2) == pytest.approx(25.0, rel=0.01)
    assert abs(np.mean(noise)) < 0.05


def test_same_seed_same_output() -> None:
    txs = [tx(KLM, 5000)]

    def run(seed: int) -> np.ndarray:
        return np.concatenate(
            list(render(txs, 20_000, noise_rms=5.0, rng=np.random.default_rng(seed)))
        )

    assert np.array_equal(run(7), run(7))
    assert not np.array_equal(run(7), run(8))


def test_amplitude_for_snr() -> None:
    assert amplitude_for_snr(20.0, noise_rms=5.0) == pytest.approx(50.0)
    assert amplitude_for_snr(0.0, noise_rms=5.0) == pytest.approx(5.0)
