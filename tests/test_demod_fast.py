"""The fast demodulator must produce exactly what the reference produces.

"Identical" (agreed for M6): the same messages in the same order, with equal
sample, phase, time and Message (raw bits, length, DF, address, corrected bit,
confirms_address). RSSI and confidence are float sums that may round in a
different order, so they agree to 1e-9.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adsb import demod, demod_fast
from adsb.bits import flip_bit
from adsb.crc import remainder, remainder_by_table
from adsb.io import chunked, read_chunks
from adsb.message import KnownAddresses, from_hex
from adsb.scenario import from_messages
from adsb.synth import Transmission, amplitude_for_snr, render
from tests.test_demod import GAP, NOISE_RMS, aligned_start, scenario_pool, signal
from tests.vectors import ALL_VECTORS

ROOT = Path(__file__).resolve().parents[1]


def assert_identical(samples: np.ndarray, chunk_samples: int = 1 << 20) -> int:
    ref = list(demod.demodulate_chunks(chunked([samples], chunk_samples), KnownAddresses()))
    fast = list(demod_fast.demodulate_chunks(chunked([samples], chunk_samples), KnownAddresses()))
    assert_same_results(ref, fast)
    return len(ref)


def assert_same_results(ref: list[demod.Demodulated], fast: list[demod.Demodulated]) -> None:
    assert len(fast) == len(ref)
    for r, f in zip(ref, fast, strict=True):
        assert (f.sample, f.phase, f.t_s, f.message) == (r.sample, r.phase, r.t_s, r.message)
        assert f.rssi_dbfs == pytest.approx(r.rssi_dbfs, abs=1e-9)
        assert f.confidence == pytest.approx(r.confidence, abs=1e-9)


def offset_signal(offset_tenths: int, snr_db: float, count: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pool = scenario_pool()
    messages = [pool[i] for i in rng.choice(len(pool), count)]
    starts = [300 + GAP * i for i in range(count)]
    txs = [
        Transmission(
            aligned_start(s) + offset_tenths,
            msg,
            nbits,
            amplitude_for_snr(snr_db, NOISE_RMS),
            rng.uniform(0, 2 * math.pi),
            rng.uniform(-100e3, 100e3),
        )
        for s, (msg, nbits) in zip(starts, messages, strict=True)
    ]
    return np.concatenate(list(render(txs, starts[-1] + GAP, noise_rms=NOISE_RMS, rng=rng)))


# --- The table CRC -------------------------------------------------------------------

messages = st.sampled_from([56, 112]).flatmap(
    lambda n: st.tuples(st.integers(0, (1 << n) - 1), st.just(n))
)


@given(messages)
def test_table_crc_equals_the_long_division(case: tuple[int, int]) -> None:
    msg, nbits = case
    assert remainder_by_table(msg, nbits) == remainder(msg, nbits)


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_table_crc_on_the_vectors(vec) -> None:
    assert remainder_by_table(int(vec.msg_hex, 16), 112) == 0


# --- Identity on synthetic signals ----------------------------------------------------


def test_aligned_vectors() -> None:
    samples, _ = signal([from_hex(v.msg_hex) for v in ALL_VECTORS] * 3)
    assert assert_identical(samples) == 15


@pytest.mark.parametrize("offset_tenths", range(-5, 5))
def test_every_subsample_offset(offset_tenths: int) -> None:
    assert assert_identical(offset_signal(offset_tenths, 20.0, seed=offset_tenths + 10)) > 50


@pytest.mark.parametrize("snr_db", [9.0, 11.0, 13.0])
def test_low_snr_where_retries_do_the_work(snr_db: float) -> None:
    assert_identical(offset_signal(-5, snr_db, count=80, seed=int(snr_db)))


def test_corrupted_messages() -> None:
    msgs = [from_hex(v.msg_hex) for v in ALL_VECTORS]
    corrupted = [(flip_bit(m, n, 20 + 7 * i), n) for i, (m, n) in enumerate(msgs)]
    samples, _ = signal(corrupted * 2)
    assert assert_identical(samples) == 10


@pytest.mark.parametrize("chunk_samples", [241, 997, 5000])
def test_chunk_boundaries(chunk_samples: int) -> None:
    samples, _ = signal([from_hex(v.msg_hex) for v in ALL_VECTORS] * 6, gap=337)
    assert assert_identical(samples, chunk_samples) == 30


def test_pure_noise() -> None:
    noise = np.concatenate(
        list(render([], 1_000_000, noise_rms=NOISE_RMS, rng=np.random.default_rng(3)))
    )
    assert assert_identical(noise) == 0


def test_overlapping_messages() -> None:
    rng = np.random.default_rng(4)
    pool = scenario_pool()
    plan = from_messages(
        [pool[i] for i in rng.choice(len(pool), 150)],
        gap_s=4e-4,
        overlap=0.3,
        amplitude=amplitude_for_snr(18.0, NOISE_RMS),
        max_freq_offset_hz=100e3,
        rng=rng,
    )
    n = round((plan[-1][0].start_hi / 20e6 + 1e-3) * 2e6)
    samples = np.concatenate(list(render([tx for tx, _ in plan], n, noise_rms=NOISE_RMS, rng=rng)))
    assert assert_identical(samples) > 50  # about 80 of 150 survive 30% overlaps


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    snr_db=st.floats(8.0, 30.0),
    overlap=st.floats(0.0, 0.5),
    count=st.integers(1, 25),
)
def test_random_files(seed: int, snr_db: float, overlap: float, count: int) -> None:
    rng = np.random.default_rng(seed)
    pool = scenario_pool()
    plan = from_messages(
        [pool[i] for i in rng.choice(len(pool), count)],
        gap_s=3e-4,
        overlap=overlap,
        amplitude=amplitude_for_snr(snr_db, NOISE_RMS),
        max_freq_offset_hz=100e3,
        rng=rng,
    )
    n = round((plan[-1][0].start_hi / 20e6 + 1e-3) * 2e6)
    samples = np.concatenate(list(render([tx for tx, _ in plan], n, noise_rms=NOISE_RMS, rng=rng)))
    assert_identical(samples, chunk_samples=int(rng.integers(300, 20_000)))


# --- Identity on recordings -----------------------------------------------------------


def recording(name: str) -> Path:
    path = ROOT / "data" / name
    if not path.is_file():
        how = "data/README.md" if name == "modes1.bin" else "`python docs/m6_benchmark.py`"
        pytest.fail(f"data/{name} is missing; make or fetch it as {how} describes")
    return path


def test_modes1_bin() -> None:
    path = recording("modes1.bin")
    ref = list(demod.demodulate_chunks(read_chunks(path), KnownAddresses()))
    fast = list(demod_fast.demodulate_chunks(read_chunks(path), KnownAddresses()))
    assert len(ref) == 335
    assert_same_results(ref, fast)


def test_a_stretch_of_the_benchmark_recording() -> None:
    path = recording("bench60.bin")
    raw = np.fromfile(path, dtype=np.uint8, count=2 * 600_000, offset=2 * 7_000_000)
    from adsb.io import from_uint8_iq

    assert assert_identical(from_uint8_iq(raw)) > 30
