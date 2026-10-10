"""The demodulator, tested on synthetic signals whose contents we know exactly."""

import math

import numpy as np
import pytest

from adsb.bits import flip_bit
from adsb.crc import remainder
from adsb.demod import (
    Demodulated,
    Progress,
    demodulate_chunks,
    estimate_carrier,
    fit_preamble_phase,
    half_sample_shift,
    magnitude,
    noise_floor,
    rssi_dbfs,
    slice_coherent,
    slice_with_phase,
    slot_response,
)
from adsb.encode import encode_all_call
from adsb.io import SAMPLE_RATE_HZ, chunked
from adsb.message import KnownAddresses, check_message, from_hex
from adsb.scenario import random_aircraft, schedule
from adsb.synth import OVERSAMPLE, Transmission, amplitude_for_snr, render
from tests.vectors import ALL_VECTORS, DF0_AP, DF11_ACQ, DF11_IID, DF18_KLM, DF20_AP

NOISE_RMS = 5.0
GAP = 400  # output samples between message starts: longer than any message


def aligned_start(n0: int) -> int:
    """20 MS/s start putting output sample n0 at the centre of preamble slot 0."""
    return OVERSAMPLE * n0 - OVERSAMPLE // 2


def signal(
    messages: list[tuple[int, int]],
    *,
    amplitude: float = 100.0,
    noise_rms: float = NOISE_RMS,
    first: int = 300,
    gap: int = GAP,
    seed: int = 0,
) -> tuple[np.ndarray, list[int]]:
    """Aligned messages `gap` samples apart; returns samples and the preamble sample of each."""
    rng = np.random.default_rng(seed)
    starts = [first + i * gap for i in range(len(messages))]
    txs = [
        Transmission(aligned_start(s), msg, nbits, amplitude, rng.uniform(0, 2 * math.pi), 0.0)
        for s, (msg, nbits) in zip(starts, messages, strict=True)
    ]
    n = starts[-1] + gap if starts else 10_000
    samples = np.concatenate(list(render(txs, n, noise_rms=noise_rms, rng=rng)))
    return samples, starts


def demod(samples: np.ndarray, chunk_samples: int = 1 << 20) -> list[Demodulated]:
    return list(demodulate_chunks(chunked([samples], chunk_samples), KnownAddresses()))


def hexes(found: list[Demodulated]) -> list[str]:
    return [f"{d.message.raw:0{d.message.nbits // 4}X}" for d in found]


# --- Building blocks --------------------------------------------------------


def test_magnitude() -> None:
    m = magnitude(np.array([3 + 4j, -1 + 0j], dtype=np.complex64))
    assert m.dtype == np.float32 and m.tolist() == [5.0, 1.0]


def test_noise_floor_is_the_median_magnitude() -> None:
    # For complex Gaussian noise of RMS s, |n| is Rayleigh with median s * sqrt(ln 2).
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(200_000) + 1j * rng.standard_normal(200_000)) * (
        NOISE_RMS / 2**0.5
    )
    assert noise_floor(magnitude(noise)) == pytest.approx(
        NOISE_RMS * math.sqrt(math.log(2)), rel=0.02
    )


def test_rssi_is_dbfs_of_the_pulse_samples() -> None:
    assert rssi_dbfs([127.5, 127.5]) == pytest.approx(0.0)
    assert rssi_dbfs([12.75]) == pytest.approx(-20.0)


# --- Decoding ---------------------------------------------------------------


def test_every_vector_is_recovered_when_aligned() -> None:
    # Acquisition squitters first, so the DF11 IID and address/parity replies
    # find their addresses already confirmed.
    confirmations = [encode_all_call(a) for a in (0x484FDE, 0x4B18FE, 0xEF614D)]
    messages = [(m, 56) for m in confirmations] + [
        from_hex(h)
        for h in [v.msg_hex for v in ALL_VECTORS]
        + [DF18_KLM.msg_hex, DF11_ACQ.msg_hex, DF11_IID.msg_hex, DF0_AP.msg_hex, DF20_AP.msg_hex]
    ]
    samples, starts = signal(messages)
    found = demod(samples)
    assert hexes(found) == [f"{m:0{n // 4}X}" for m, n in messages]
    assert [d.sample for d in found] == starts


def test_timestamps_come_from_the_sample_index() -> None:
    samples, starts = signal([from_hex(ALL_VECTORS[0].msg_hex)], first=123_456)
    (found,) = demod(samples)
    assert found.t_s == starts[0] / 2_000_000


def test_rssi_matches_the_amplitude() -> None:
    samples, _ = signal([from_hex(ALL_VECTORS[0].msg_hex)], amplitude=40.0, noise_rms=0.0)
    (found,) = demod(samples)
    # Aligned pulse samples sit at about 0.83-0.87 of the pre-filter amplitude.
    assert found.rssi_dbfs == pytest.approx(20 * math.log10(0.85 * 40.0 / 127.5), abs=1.0)


def test_corrupted_message_comes_back_corrected() -> None:
    msg, nbits = from_hex(ALL_VECTORS[2].msg_hex)
    samples, _ = signal([(flip_bit(msg, nbits, 70), nbits)])
    (found,) = demod(samples)
    assert found.message.raw == msg and found.message.corrected_bit == 70


def test_messages_straddling_chunk_boundaries_are_found_once() -> None:
    messages = [from_hex(v.msg_hex) for v in ALL_VECTORS] * 6
    samples, starts = signal(messages, gap=337)
    whole = demod(samples)
    assert [d.sample for d in whole] == starts
    for chunk_samples in (1000, 997, 241):
        assert demod(samples, chunk_samples) == whole


def test_every_output_message_passes_the_crc_policy() -> None:
    messages = [from_hex(v.msg_hex) for v in ALL_VECTORS] * 4
    samples, _ = signal(messages, amplitude=20.0)
    known = KnownAddresses()
    for d in demodulate_chunks(chunked([samples]), known):
        # The output is the corrected message, so re-checking it finds it clean.
        recheck = check_message(d.message.raw, d.message.nbits, known.at(d.t_s))
        assert recheck is not None
        assert (recheck.raw, recheck.df, recheck.icao) == (
            d.message.raw,
            d.message.df,
            d.message.icao,
        )
        if d.message.df in (17, 18):
            assert remainder(d.message.raw, d.message.nbits) == 0


def test_pure_noise_gives_no_messages() -> None:
    rng = np.random.default_rng(42)
    noise = np.concatenate(list(render([], 4_000_000, noise_rms=NOISE_RMS, rng=rng)))
    assert demod(noise) == []


# --- Sub-sample timing (the half-sample problem) ------------------------------


def scenario_pool(seed: int = 1) -> list[tuple[int, int]]:
    """Realistic messages (DF17 position/velocity/ident, DF11) from a scenario."""
    rng = np.random.default_rng(seed)
    fleet = random_aircraft(30, (52.0, 4.5), 30.0, rng=rng)
    return [(tx.msg, tx.nbits) for tx, _ in schedule(fleet, 30.0, amplitude=1.0, rng=rng)]


@pytest.mark.parametrize("offset_tenths", range(-5, 5))
def test_decode_rate_at_every_subsample_offset(offset_tenths: int) -> None:
    # 20 dB, every message offset by the same fraction of a sample from alignment.
    rng = np.random.default_rng(100 + offset_tenths)
    pool = scenario_pool()
    messages = [pool[i] for i in rng.choice(len(pool), 200)]
    starts = [300 + GAP * i for i in range(len(messages))]
    amplitude = amplitude_for_snr(20.0, NOISE_RMS)
    txs = [
        Transmission(
            aligned_start(s) + offset_tenths,
            msg,
            nbits,
            amplitude,
            rng.uniform(0, 2 * math.pi),
            rng.uniform(-100e3, 100e3),
        )
        for s, (msg, nbits) in zip(starts, messages, strict=True)
    ]
    samples = np.concatenate(list(render(txs, starts[-1] + GAP, noise_rms=NOISE_RMS, rng=rng)))
    found = demod(samples)
    # Match by message *and* time: identical messages recur (a DF11 squitter, or
    # velocity at constant speed). A match must be timed within half a sample of
    # the true preamble centre.
    sent = [(m, s + offset_tenths / OVERSAMPLE) for s, m in zip(starts, messages, strict=True)]
    got = [((d.message.raw, d.message.nbits), d.sample + d.phase) for d in found]
    matched = [any(m == gm and abs(t - gt) <= 0.5 for gm, gt in got) for m, t in sent]
    assert sum(matched) / len(sent) >= 0.99
    assert len(found) == sum(matched)  # nothing extra, nothing mistimed


@pytest.mark.parametrize("freq_hz", [0.0, 100e3, 300e3, -450e3])
def test_half_sample_shift_interpolates_a_band_limited_signal(freq_hz: float) -> None:
    n = np.arange(400)
    tone = np.exp(2j * np.pi * freq_hz * n / 2e6).astype(np.complex64)
    shifted = half_sample_shift(tone)
    exact = np.exp(2j * np.pi * freq_hz * (n + 0.5) / 2e6)
    interior = slice(16, -16)  # away from the zero-padded ends
    assert np.max(np.abs(shifted[interior] - exact[interior])) < 0.02


# --- Phase-aware slicing ---------------------------------------------------------


@pytest.mark.parametrize("offset_tenths", range(-5, 6))
def test_preamble_phase_fit_finds_the_offset(offset_tenths: int) -> None:
    # A clean burst offset by offset_tenths/10 of a sample: its preamble's first
    # pulse centre is at n0 + offset. The fit should find it to within 0.15.
    n0 = 300
    msg_nbits = from_hex(ALL_VECTORS[0].msg_hex)
    tx = Transmission(aligned_start(n0) + offset_tenths, *msg_nbits, 100.0, 0.7, 0.0)
    mag = magnitude(
        np.concatenate(list(render([tx], 700, noise_rms=0.0, rng=np.random.default_rng(0))))
    )
    j0 = n0 + (1 if offset_tenths > 5 else 0)
    phi, amplitude = fit_preamble_phase(mag.tolist(), j0)
    assert phi == pytest.approx(offset_tenths / 10 - (j0 - n0), abs=0.15)
    assert 50 < amplitude < 130


@pytest.mark.parametrize("offset_tenths", range(-5, 6))
@pytest.mark.parametrize(
    "vector", [ALL_VECTORS[0], ALL_VECTORS[3], DF11_ACQ], ids=["id", "vel", "df11"]
)
def test_phase_aware_slicer_recovers_clean_bursts_at_any_offset(offset_tenths: int, vector) -> None:
    n0 = 300
    msg, nbits = from_hex(vector.msg_hex)
    tx = Transmission(aligned_start(n0) + offset_tenths, msg, nbits, 100.0, 1.1, 0.0)
    mag = magnitude(
        np.concatenate(list(render([tx], 700, noise_rms=0.0, rng=np.random.default_rng(0))))
    ).tolist()
    j0 = n0 + (1 if offset_tenths > 5 else 0)
    phi, amplitude = fit_preamble_phase(mag, j0)
    raw, _, _ = slice_with_phase(mag, j0, nbits, phi, amplitude)
    assert raw == msg


def test_slot_response_is_a_slot_seen_through_a_1_mhz_receiver() -> None:
    # The integral of sinc over one slot, at a sample d samples from its centre.
    assert slot_response(0.0) == pytest.approx(0.8729, abs=1e-3)
    assert slot_response(0.5) == pytest.approx(0.5895, abs=1e-3)
    assert slot_response(1.5) == pytest.approx(-0.1381, abs=1e-3)
    for d in (0.0, 0.3, 0.5, 1.25, 2.0):
        assert slot_response(d) == pytest.approx(slot_response(-d))
    # A slot's energy is all accounted for: whole-sample shifts sum to one.
    for offset in (0.0, 0.2, 0.5):
        assert sum(slot_response(k + offset) for k in range(-200, 201)) == pytest.approx(
            1.0, abs=2e-3
        )


# --- Coherent slicing ------------------------------------------------------------


def burst_samples(
    msg_nbits: tuple[int, int],
    offset_tenths: int,
    *,
    freq_hz: float,
    phase: float,
    noise_rms: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    tx = Transmission(aligned_start(300) + offset_tenths, *msg_nbits, 100.0, phase, freq_hz)
    return np.concatenate(
        list(render([tx], 700, noise_rms=noise_rms, rng=np.random.default_rng(seed)))
    )


@pytest.mark.parametrize("freq_hz", [0.0, 37e3, -100e3])
@pytest.mark.parametrize("offset_tenths", [-5, -3, 0, 4, 5])
def test_carrier_estimate_tracks_phase_and_frequency(freq_hz: float, offset_tenths: int) -> None:
    msg_nbits = from_hex(ALL_VECTORS[0].msg_hex)
    x = burst_samples(msg_nbits, offset_tenths, freq_hz=freq_hz, phase=2.0)
    j0 = 300 if offset_tenths < 5 else 300  # phi in [-0.5, 0.5] relative to sample 300
    phi, _ = fit_preamble_phase(magnitude(x).tolist(), j0)
    theta0, omega = estimate_carrier(x, j0, msg_nbits[1], phi, msg_nbits[0])
    assert omega == pytest.approx(2 * math.pi * freq_hz / 2e6, abs=0.01)
    # The burst's carrier phase at sample j0 (phase 2.0 at the preamble's leading edge).
    expected = 2.0 + 2 * math.pi * freq_hz * (j0 - (300 + offset_tenths / 10 - 0.5)) / 2e6
    assert abs(math.remainder(theta0 - expected, 2 * math.pi)) < 0.1


@pytest.mark.parametrize("offset_tenths", range(-5, 6))
@pytest.mark.parametrize(
    "vector", [ALL_VECTORS[0], ALL_VECTORS[3], DF11_ACQ], ids=["id", "vel", "df11"]
)
def test_coherent_slicer_recovers_clean_bursts(offset_tenths: int, vector) -> None:
    msg_nbits = from_hex(vector.msg_hex)
    x = burst_samples(msg_nbits, offset_tenths, freq_hz=-83e3, phase=0.4)
    phi, amplitude = fit_preamble_phase(magnitude(x).tolist(), 300)
    theta0, omega = estimate_carrier(x, 300, msg_nbits[1], phi, msg_nbits[0])
    raw, _, _ = slice_coherent(x, 300, msg_nbits[1], phi, amplitude, theta0, omega)
    assert raw == msg_nbits[0]


# --- Progress marks, for live input --------------------------------------------------


def test_progress_marks_follow_each_chunk() -> None:
    samples, _ = signal([from_hex(v.msg_hex) for v in ALL_VECTORS] * 6, gap=337)
    chunks = list(chunked([samples], 997))
    items = list(demodulate_chunks(chunks, KnownAddresses(), progress=True))
    marks = [i for i in items if isinstance(i, Progress)]
    assert [m.t_s for m in marks] == [(c.start + c.end_owned) / SAMPLE_RATE_HZ for c in chunks]
    # A mark promises that every message before it has been output, and none after.
    previous, upcoming = 0.0, iter(m.t_s for m in marks)
    next_mark = next(upcoming)
    for item in items:
        if isinstance(item, Progress):
            previous, next_mark = item.t_s, next(upcoming, math.inf)
        else:
            assert previous <= item.t_s < next_mark
    messages = [i for i in items if not isinstance(i, Progress)]
    assert len(messages) == 30
    assert messages == list(demodulate_chunks(chunks, KnownAddresses()))
