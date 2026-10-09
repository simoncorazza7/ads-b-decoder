"""The 12-bit altitude field (Q = 1; Gillham is stretch goal 1)."""

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import me_bits, put_me_bits
from adsb.decode.altitude import Q_BIT, decode_ac12
from adsb.encode import encode_extended_squitter
from adsb.encode.altitude import encode_ac12
from adsb.message import to_hex
from tests.vectors import POS_EVEN, POS_ODD, PositionVector

Q1_FIELDS = [f for f in range(1 << 12) if f & Q_BIT]
GILLHAM_FIELDS = [f for f in range(1, 1 << 12) if not f & Q_BIT]


def referee_altitude(field: int) -> int | None:
    """pyModeS's altitude for a TC 11 position message carrying `field`."""
    me = put_me_bits(11, 1, 5) | put_me_bits(field, 9, 20)
    return pyModeS.decode(to_hex(encode_extended_squitter(0x4840D6, me), 112))["altitude"]


@pytest.mark.parametrize("vec", [POS_EVEN, POS_ODD], ids=["even", "odd"])
def test_decodes_published_vectors(vec: PositionVector) -> None:
    assert decode_ac12(me_bits(int(vec.msg_hex, 16), 9, 20)) == vec.alt_baro_ft


def test_all_zeros_means_unavailable() -> None:
    assert decode_ac12(0) is None


def test_q_bit_is_bit_8_of_the_field() -> None:
    assert Q_BIT == 1 << (12 - 8)


def test_range_ends() -> None:
    assert decode_ac12(Q_BIT) == -1000  # N = 0
    assert decode_ac12(0xFFF) == 50175  # N = 2047


@pytest.mark.parametrize("field", [-1, 1 << 12])
def test_rejects_field_wider_than_12_bits(field: int) -> None:
    with pytest.raises(ValueError):
        decode_ac12(field)


def test_every_q1_field_matches_referee() -> None:
    mismatches = [f for f in Q1_FIELDS if decode_ac12(f) != referee_altitude(f)]
    assert mismatches == []


def test_gillham_fields_are_not_decoded_yet() -> None:
    assert all(decode_ac12(f) is None for f in GILLHAM_FIELDS)


@pytest.mark.xfail(strict=True, reason="Gillham altitude (Q = 0) is stretch goal 1")
def test_every_gillham_field_matches_referee() -> None:
    mismatches = [f for f in GILLHAM_FIELDS if decode_ac12(f) != referee_altitude(f)]
    assert mismatches == []


# --- Encoding -------------------------------------------------------------


@given(st.integers(0, 2047))
def test_round_trip_on_the_25_ft_grid(n: int) -> None:
    alt_ft = 25 * n - 1000
    field = encode_ac12(alt_ft)
    assert field & Q_BIT
    assert decode_ac12(field) == alt_ft


@given(st.floats(-1000, 50175))
def test_round_trip_within_half_a_step(alt_ft: float) -> None:
    decoded = decode_ac12(encode_ac12(alt_ft))
    assert decoded is not None
    assert abs(decoded - alt_ft) <= 12.5


@given(st.integers(0, 2047))
def test_pymodes_decodes_our_encoding(n: int) -> None:
    alt_ft = 25 * n - 1000
    assert referee_altitude(encode_ac12(alt_ft)) == alt_ft


def test_none_encodes_as_unavailable() -> None:
    assert encode_ac12(None) == 0


@pytest.mark.parametrize("alt_ft", [-1013, 50188, float("nan"), float("inf")])
def test_encoder_rejects_unrepresentable_altitude(alt_ft: float) -> None:
    with pytest.raises(ValueError):
        encode_ac12(alt_ft)
