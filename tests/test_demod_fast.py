"""The fast demodulator must produce exactly what the reference produces.

"Identical" (agreed for M6): the same messages in the same order, with equal
sample, phase, time and Message (raw bits, length, DF, address, corrected bit,
confirms_address). RSSI and confidence are float sums that may round in a
different order, so they agree to 1e-9. The preamble counts stats.json reports
(demod.PreambleCounts) must be equal too.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adsb import demod, demod_fast
from adsb.bits import flip_bit
from adsb.crc import PI_MASK, parity, remainder, remainder_by_table
from adsb.io import chunked, read_chunks
from adsb.message import KnownAddresses, check_message, from_hex, message_length
from adsb.scenario import from_messages
from adsb.synth import Transmission, amplitude_for_snr, render
from tests.test_demod import GAP, NOISE_RMS, aligned_start, scenario_pool, signal
from tests.vectors import ALL_VECTORS

ROOT = Path(__file__).resolve().parents[1]


def assert_identical(samples: np.ndarray, chunk_samples: int = 1 << 20) -> int:
    ref_counts, fast_counts = demod.PreambleCounts(), demod.PreambleCounts()
    ref = list(
        demod.demodulate_chunks(
            chunked([samples], chunk_samples), KnownAddresses(), counts=ref_counts
        )
    )
    fast = list(
        demod_fast.demodulate_chunks(
            chunked([samples], chunk_samples), KnownAddresses(), counts=fast_counts
        )
    )
    assert_same_results(ref, fast)
    assert_same_counts(ref_counts, fast_counts, len(ref))
    return len(ref)


def assert_same_counts(
    ref: demod.PreambleCounts, fast: demod.PreambleCounts, messages: int
) -> None:
    assert fast == ref
    # Every preamble the scan stops at gives a message or a failure of one kind.
    assert ref.preambles == messages + ref.bad + ref.unknown_icao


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


# --- The fast path's building blocks ------------------------------------------------


@settings(deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    size=st.integers(1, 3001),
    scale=st.sampled_from([1.0, 1e-30, 1e30]),
    levels=st.sampled_from([None, 2, 50]),
)
def test_noise_floor_is_the_median(seed: int, size: int, scale: float, levels: int | None) -> None:
    rng = np.random.default_rng(seed)
    values = rng.integers(0, levels, size) if levels else rng.random(size)  # with ties, or not
    mag = (values * scale).astype(np.float32)
    assert demod_fast.noise_floor(mag) == demod.noise_floor(mag)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_noise_floor_falls_back_on_values_selection_cannot_rank(bad: float) -> None:
    mag = np.array([3, 1, bad, 2, 5], dtype=np.float32)
    assert demod_fast.noise_floor(mag) == pytest.approx(demod.noise_floor(mag), nan_ok=True)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), size=st.integers(1, 3 * demod_fast.BLOCK))
def test_half_sample_shift_is_bit_for_bit_the_reference(seed: int, size: int) -> None:
    rng = np.random.default_rng(seed)
    samples = (rng.integers(0, 256, (size, 2)) - 127.5).astype(np.float32)
    samples = samples[:, 0] + 1j * samples[:, 1]
    ref = demod.half_sample_shift(samples)
    with ThreadPoolExecutor(4) as pool:
        for fast in (
            demod_fast.half_sample_shift(samples),
            demod_fast.half_sample_shift(samples, pool),
        ):
            assert fast.dtype == ref.dtype
            assert np.array_equal(fast.view(np.uint32), ref.view(np.uint32))


def test_preamble_mask_is_the_reference_test_everywhere() -> None:
    samples, _ = signal([from_hex(v.msg_hex) for v in ALL_VECTORS] * 40, gap=337)
    m = demod.magnitude(samples).astype(np.float64)
    level = 2.0 * demod.noise_floor(m.astype(np.float32))
    as_list = m.tolist()
    ref = [
        demod._is_preamble(as_list, j, level) for j in range(len(m) - demod_fast.SHORTEST_SPAN + 1)
    ]
    assert sum(ref) >= 200
    with ThreadPoolExecutor(4) as pool:
        for fast in (demod_fast.preamble_mask(m, level), demod_fast.preamble_mask(m, level, pool)):
            assert fast.tolist() == ref


@settings(deadline=None)  # the first use of each phase fills its table (~0.15 s)
@given(
    g=st.integers(0, len(demod.PHASE_GRID) - 1),
    coarse=st.integers(0, len(demod.FREQ_GRID) - 1),
    fine=st.integers(0, len(demod.FINE_OFFSETS) - 1),
)
def test_coherent_slicing_reuses_exactly_the_reference_weights(
    g: int, coarse: int, fine: int
) -> None:
    # demod.slice_coherent computes _complex_weights for its one omega; the fast
    # path takes that row from the fine grid's table instead.
    tables = demod_fast._tables()
    tables.ensure_fine([g])
    omega = float(demod.FREQ_GRID[coarse] + demod.FINE_OFFSETS[fine])
    ref = demod._complex_weights(demod.PHASE_GRID[g], np.array([omega]))[0]
    assert np.array_equal(tables.retry.fine_re[g, coarse][:, fine], ref.real)
    assert np.array_equal(tables.retry.fine_im[g, coarse][:, fine], ref.imag)


ACCEPTED_DFS = sorted({0, 4, 5, 11, 16, 17, 18, 20, 21})


@st.composite
def nearly_valid(draw: st.DrawFn) -> tuple[int, int]:
    """A message whose remainder is 0, an IID, an address, or one of those plus a bit error."""
    df = draw(st.sampled_from(ACCEPTED_DFS))
    nbits = message_length(df)
    msg = (df << (nbits - 5)) | draw(st.integers(0, (1 << (nbits - 5)) - 1))
    msg = (msg & ~PI_MASK) | parity(msg, nbits)
    msg ^= draw(st.sampled_from([0, draw(st.integers(1, 127)), draw(st.integers(0, PI_MASK))]))
    if draw(st.booleans()):
        msg = flip_bit(msg, nbits, draw(st.integers(6, nbits)))
    return msg, nbits


@given(nearly_valid(), st.sets(st.integers(0, 0xFFFFFF), max_size=3), st.booleans())
def test_accepted_with_no_known_addresses_means_accepted_whatever_is_known(
    case: tuple[int, int], others: set[int], include_own: bool
) -> None:
    # demod_fast skips the retries for a position whose plain slicing passes with
    # no known addresses, because knowing addresses can only accept more.
    msg, nbits = case
    alone = check_message(msg, nbits, demod_fast.NO_ADDRESSES)
    if alone is None:
        return
    known = set(others) | ({alone.icao, remainder(msg, nbits)} if include_own else set())
    assert check_message(msg, nbits, known) == alone


def test_the_number_of_threads_changes_nothing() -> None:
    samples = offset_signal(-5, 13.0, count=60, seed=7)  # half a sample off: retries matter
    one = list(demod_fast.demodulate_chunks(chunked([samples], 3000), threads=1))
    many = list(demod_fast.demodulate_chunks(chunked([samples], 3000), threads=6))
    assert len(one) > 20
    assert_same_results(one, many)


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


def test_progress_marks_are_the_same() -> None:
    samples = offset_signal(-5, 13.0, count=60, seed=7)
    ref = list(demod.demodulate_chunks(chunked([samples], 3000), progress=True))
    fast = list(demod_fast.demodulate_chunks(chunked([samples], 3000), progress=True))
    kinds = [type(i).__name__ for i in ref]
    assert kinds == [type(i).__name__ for i in fast]
    assert kinds.count("Progress") > 5
    assert [i for i in ref if isinstance(i, demod.Progress)] == [
        i for i in fast if isinstance(i, demod.Progress)
    ]
    assert_same_results(
        [i for i in ref if not isinstance(i, demod.Progress)],
        [i for i in fast if not isinstance(i, demod.Progress)],
    )


# --- Identity on recordings -----------------------------------------------------------


def recording(name: str) -> Path:
    path = ROOT / "data" / name
    if not path.is_file():
        how = "data/README.md" if name == "modes1.bin" else "`python docs/m6_benchmark.py`"
        pytest.fail(f"data/{name} is missing; make or fetch it as {how} describes")
    return path


def test_modes1_bin() -> None:
    path = recording("modes1.bin")
    ref_counts, fast_counts = demod.PreambleCounts(), demod.PreambleCounts()
    ref = list(demod.demodulate_chunks(read_chunks(path), KnownAddresses(), counts=ref_counts))
    fast = list(
        demod_fast.demodulate_chunks(read_chunks(path), KnownAddresses(), counts=fast_counts)
    )
    assert len(ref) == 335
    assert_same_results(ref, fast)
    assert_same_counts(ref_counts, fast_counts, len(ref))
    assert ref_counts.bad > 0 and ref_counts.unknown_icao > 0


def test_a_stretch_of_the_benchmark_recording() -> None:
    path = recording("bench60.bin")
    raw = np.fromfile(path, dtype=np.uint8, count=2 * 600_000, offset=2 * 7_000_000)
    from adsb.io import from_uint8_iq

    assert assert_identical(from_uint8_iq(raw)) > 30
