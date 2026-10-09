"""The RTL-SDR byte format and file reading."""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.io import (
    CENTRE,
    CHUNK_OVERLAP,
    chunked,
    from_uint8_iq,
    read_chunks,
    read_iq_file,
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
