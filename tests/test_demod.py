"""The demodulator, tested on synthetic signals whose contents we know exactly."""

import math

import numpy as np
import pytest

from adsb.bits import flip_bit
from adsb.crc import remainder
from adsb.demod import (
    Demodulated,
    demodulate_chunks,
    magnitude,
    noise_floor,
    rssi_dbfs,
)
from adsb.encode import encode_all_call
from adsb.io import chunked
from adsb.message import KnownAddresses, check_message, from_hex
from adsb.synth import OVERSAMPLE, Transmission, render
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
