"""The RTL-SDR byte format and file reading."""

import io
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.io import (
    CENTRE,
    CHUNK_OVERLAP,
    SAMPLE_RATE_HZ,
    WallClock,
    chunked,
    from_uint8_iq,
    read_chunks,
    read_iq_file,
    read_stream,
    to_uint8_iq,
    write_iq_file,
)

in_range = st.floats(-127.0, 127.0)


def test_centre_is_127_5() -> None:
    assert CENTRE == 127.5


def test_bytes_are_interleaved_i_then_q_around_127_5() -> None:
    samples = from_uint8_iq(np.array([0, 255, 127, 128], dtype=np.uint8))
    assert samples.dtype == np.complex64
    assert samples.tolist() == [complex(-127.5, 127.5), complex(-0.5, 0.5)]


def test_writing_interleaves_i_then_q() -> None:
    raw = to_uint8_iq(np.array([complex(-127.5, 127.5), complex(-0.5, 0.5)]))
    assert raw.dtype == np.uint8
    assert raw.tolist() == [0, 255, 127, 128]


def test_writing_clips_to_the_byte_range() -> None:
    assert to_uint8_iq(np.array([complex(200, -300)])).tolist() == [255, 0]


@given(st.lists(st.tuples(in_range, in_range), min_size=1, max_size=50))
def test_round_trip_within_half_a_count(pairs: list[tuple[float, float]]) -> None:
    samples = np.array([complex(i, q) for i, q in pairs])
    back = from_uint8_iq(to_uint8_iq(samples))
    assert np.all(np.abs(back.real - samples.real) <= 0.5)
    assert np.all(np.abs(back.imag - samples.imag) <= 0.5)


def test_odd_byte_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        from_uint8_iq(np.array([1, 2, 3], dtype=np.uint8))


def test_non_byte_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        from_uint8_iq(np.array([1, 2], dtype=np.int16))


@pytest.mark.parametrize("as_str", [False, True])
def test_read_iq_file(tmp_path: Path, as_str: bool) -> None:
    path = tmp_path / "tiny.bin"
    path.write_bytes(bytes([0, 255, 127, 128]))
    samples = read_iq_file(str(path) if as_str else path)
    assert samples.tolist() == [complex(-127.5, 127.5), complex(-0.5, 0.5)]


def test_write_iq_file_streams_chunks(tmp_path: Path) -> None:
    chunks = [np.array([complex(1.2, -3.7), complex(0, 0)]), np.array([complex(-127.5, 127.5)])]
    path = tmp_path / "out.bin"
    assert write_iq_file(path, iter(chunks)) == 3
    back = read_iq_file(path)
    assert back.tolist() == from_uint8_iq(to_uint8_iq(np.concatenate(chunks))).tolist()


# --- Chunking -------------------------------------------------------------


def blocks_of(samples: np.ndarray, cuts: list[int]) -> list[np.ndarray]:
    """Split samples at the given cut points, like reads from a stream."""
    edges = [0, *sorted(c for c in cuts if 0 < c < len(samples)), len(samples)]
    return [samples[a:b] for a, b in zip(edges, edges[1:], strict=False)]


@given(
    st.integers(0, 3000),
    st.integers(1, 700),
    st.integers(0, 300),
    st.integers(0, 20),
    st.lists(st.integers(0, 3000), max_size=8),
)
def test_chunks_tile_the_stream_with_lookahead_and_history(
    n: int, chunk: int, overlap: int, history: int, cuts: list[int]
) -> None:
    whole = (np.arange(n) + 1j * np.arange(n)).astype(np.complex64)
    chunks = list(chunked(blocks_of(whole, cuts), chunk, overlap=overlap, history=history))
    owned_start = 0
    for c in chunks:
        assert np.array_equal(c.samples, whole[c.start : c.start + len(c.samples)])
        assert c.start + c.first_owned == owned_start  # no gaps, no repeats
        assert 0 < c.end_owned - c.first_owned <= chunk
        assert c.first_owned == min(history, owned_start)
        owned_end = c.start + c.end_owned
        assert c.start + len(c.samples) == min(owned_end + overlap, n)
        owned_start = owned_end
    assert owned_start == n


def test_read_chunks_matches_the_whole_file(tmp_path: Path) -> None:
    raw = np.random.default_rng(0).integers(0, 256, 2 * 10_001, dtype=np.uint8)
    path = tmp_path / "x.bin"
    raw.tofile(path)
    whole = from_uint8_iq(raw)
    chunks = list(read_chunks(path, chunk_samples=1000))
    assert len(chunks) == 11
    for c in chunks:
        assert np.array_equal(c.samples, whole[c.start : c.start + len(c.samples)])
    assert chunks[0].end_owned - chunks[0].first_owned == 1000
    assert len(chunks[0].samples) == 1000 + CHUNK_OVERLAP


def test_overlap_covers_a_long_message() -> None:
    # 16 preamble samples + 112 bits x 2 samples = 240.
    assert CHUNK_OVERLAP >= 240


def test_empty_file_has_no_chunks(tmp_path: Path) -> None:
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    assert list(read_chunks(path)) == []


# --- Streams (stdin, a pipe from rtl_sdr) ---------------------------------------------


class Trickle(io.RawIOBase):
    """A pipe that hands over its bytes in reads of awkward sizes, odd ones included."""

    def __init__(self, data: bytes, sizes: list[int]) -> None:
        self.data, self.sizes, self.at, self.k = data, sizes, 0, 0

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        size = self.sizes[self.k % len(self.sizes)]
        self.k += 1
        piece = self.data[self.at : self.at + min(size, n if n >= 0 else size)]
        self.at += len(piece)
        return piece


def same_chunks(a, b) -> None:
    a, b = list(a), list(b)
    assert [(c.start, c.first_owned, c.end_owned) for c in a] == [
        (c.start, c.first_owned, c.end_owned) for c in b
    ]
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x.samples, y.samples)


@pytest.mark.parametrize("chunk_samples", [300, 1000, 1 << 20])
def test_a_stream_is_chunked_exactly_as_the_file(tmp_path: Path, chunk_samples: int) -> None:
    raw = np.random.default_rng(1).integers(0, 256, 2 * 5_003, dtype=np.uint8).tobytes()
    path = tmp_path / "x.bin"
    path.write_bytes(raw)
    with path.open("rb") as f:
        same_chunks(read_stream(f, chunk_samples), read_chunks(path, chunk_samples))


@given(st.lists(st.integers(1, 3_001), min_size=1, max_size=8))
def test_short_and_odd_reads_change_nothing(sizes: list[int]) -> None:
    raw = np.random.default_rng(2).integers(0, 256, 2 * 4_001, dtype=np.uint8).tobytes()
    whole = io.BytesIO(raw)
    same_chunks(read_stream(Trickle(raw, sizes), 700), read_stream(whole, 700))


def test_a_lone_byte_at_the_end_is_dropped() -> None:
    chunks = list(read_stream(io.BytesIO(bytes([0, 255, 127, 128, 9])), 10))
    assert [c.samples.size for c in chunks] == [2]


def test_an_empty_stream_has_no_chunks() -> None:
    assert list(read_stream(io.BytesIO(b""))) == []


def test_wall_clock_pins_sample_zero_by_the_first_chunk() -> None:
    raw = np.zeros(2 * 3_000, dtype=np.uint8).tobytes()
    arrivals = iter([100.0, 101.0])
    wall = WallClock(clock=lambda: next(arrivals))
    assert wall.epoch_s is None
    chunks = wall.watch(read_stream(io.BytesIO(raw), 1_000))
    first = next(chunks)
    # The first chunk's last sample arrived at 100.0, so sample 0 arrived earlier.
    assert wall.epoch_s == 100.0 - (first.start + first.samples.size) / SAMPLE_RATE_HZ
    assert len(list(chunks)) == 2  # the rest pass through, and the clock stays put
    assert wall.epoch_s == 100.0 - (first.start + first.samples.size) / SAMPLE_RATE_HZ
