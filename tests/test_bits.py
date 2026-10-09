"""1-indexed, inclusive bit-field helpers."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import bits, flip_bit, me_bits, put_bits, put_me_bits
from tests.vectors import (
    ALL_VECTORS,
    IDENT_KLM1023,
    POS_EVEN,
    POS_ODD,
    VEL_AIR,
    VEL_GROUND,
    AirVelocityVector,
    GroundVelocityVector,
    PositionVector,
    Vector,
)


def as_bitstring(msg: int, nbits: int) -> str:
    """Independent oracle: character k-1 of the string is message bit k."""
    return format(msg, f"0{nbits}b")


@st.composite
def message_and_range(draw: st.DrawFn) -> tuple[int, int, int, int]:
    nbits = draw(st.sampled_from([56, 112]))
    msg = draw(st.integers(0, (1 << nbits) - 1))
    start = draw(st.integers(1, nbits))
    end = draw(st.integers(start, nbits))
    return msg, nbits, start, end


# --- Fields of the published vectors --------------------------------------


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_df_and_icao_of_vectors(vec: Vector) -> None:
    msg = int(vec.msg_hex, 16)
    assert bits(msg, 112, 1, 5) == 17
    assert bits(msg, 112, 9, 32) == int(vec.icao, 16)


def test_identification_type_code() -> None:
    assert me_bits(int(IDENT_KLM1023.msg_hex, 16), 1, 5) == IDENT_KLM1023.tc


@pytest.mark.parametrize("vec", [POS_EVEN, POS_ODD], ids=["even", "odd"])
def test_position_cpr_fields(vec: PositionVector) -> None:
    msg = int(vec.msg_hex, 16)
    assert me_bits(msg, 1, 5) == vec.tc
    assert me_bits(msg, 22, 22) == vec.cpr_format
    assert me_bits(msg, 23, 39) == vec.lat_cpr
    assert me_bits(msg, 40, 56) == vec.lon_cpr


@pytest.mark.parametrize("vec", [VEL_GROUND, VEL_AIR], ids=["ground", "air"])
def test_velocity_type_code_and_subtype(vec: GroundVelocityVector | AirVelocityVector) -> None:
    msg = int(vec.msg_hex, 16)
    assert me_bits(msg, 1, 5) == 19
    assert me_bits(msg, 6, 8) == vec.subtype


# --- Properties against the string oracle ---------------------------------


@given(message_and_range())
def test_bits_matches_string_slice(case: tuple[int, int, int, int]) -> None:
    msg, nbits, start, end = case
    assert bits(msg, nbits, start, end) == int(as_bitstring(msg, nbits)[start - 1 : end], 2)


@given(st.integers(0, (1 << 112) - 1), st.data())
def test_me_bits_is_bits_33_to_88(msg: int, data: st.DataObject) -> None:
    start = data.draw(st.integers(1, 56))
    end = data.draw(st.integers(start, 56))
    expected = int(as_bitstring(msg, 112)[32 + start - 1 : 32 + end], 2)
    assert me_bits(msg, start, end) == expected


@given(message_and_range())
def test_flip_bit_changes_exactly_that_bit(case: tuple[int, int, int, int]) -> None:
    msg, nbits, pos, _ = case
    before = as_bitstring(msg, nbits)
    after = as_bitstring(flip_bit(msg, nbits, pos), nbits)
    differing = [k + 1 for k in range(nbits) if before[k] != after[k]]
    assert differing == [pos]
    assert flip_bit(flip_bit(msg, nbits, pos), nbits, pos) == msg


# --- Bad arguments --------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end"),
    [(0, 5), (1, 57), (6, 5), (-1, 3)],
    ids=["start-0", "end-past-56", "start-after-end", "negative"],
)
def test_bits_rejects_bad_range(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        bits(0, 56, start, end)


@pytest.mark.parametrize(("start", "end"), [(0, 5), (1, 57), (10, 9)])
def test_me_bits_rejects_bad_range(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        me_bits(0, start, end)


@pytest.mark.parametrize("nbits", [0, 55, 57, 113])
def test_bits_rejects_bad_length(nbits: int) -> None:
    with pytest.raises(ValueError):
        bits(0, nbits, 1, 1)


@pytest.mark.parametrize("msg", [-1, 1 << 56])
def test_bits_rejects_message_wider_than_length(msg: int) -> None:
    with pytest.raises(ValueError):
        bits(msg, 56, 1, 5)


@pytest.mark.parametrize("pos", [0, 57])
def test_flip_bit_rejects_bad_position(pos: int) -> None:
    with pytest.raises(ValueError):
        flip_bit(0, 56, pos)


# --- Writing fields (the encoders' side) -----------------------------------


@given(message_and_range(), st.data())
def test_put_bits_then_bits_round_trips(
    case: tuple[int, int, int, int], data: st.DataObject
) -> None:
    _, nbits, start, end = case
    value = data.draw(st.integers(0, (1 << (end - start + 1)) - 1))
    placed = put_bits(value, nbits, start, end)
    assert bits(placed, nbits, start, end) == value
    # Nothing outside the field is touched.
    assert placed & ~(((1 << (end - start + 1)) - 1) << (nbits - end)) == 0


@given(st.data())
def test_put_me_bits_lands_where_me_bits_reads(data: st.DataObject) -> None:
    start = data.draw(st.integers(1, 56))
    end = data.draw(st.integers(start, 56))
    value = data.draw(st.integers(0, (1 << (end - start + 1)) - 1))
    me = put_me_bits(value, start, end)
    msg = put_bits(me, 112, 33, 88)
    assert me_bits(msg, start, end) == value


@pytest.mark.parametrize("value", [-1, 1 << 5])
def test_put_bits_rejects_value_that_does_not_fit(value: int) -> None:
    with pytest.raises(ValueError):
        put_bits(value, 112, 1, 5)


@pytest.mark.parametrize(("start", "end"), [(0, 5), (1, 113), (6, 5)])
def test_put_bits_rejects_bad_range(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        put_bits(0, 112, start, end)


def test_put_me_bits_rejects_bad_range() -> None:
    with pytest.raises(ValueError):
        put_me_bits(0, 1, 57)
