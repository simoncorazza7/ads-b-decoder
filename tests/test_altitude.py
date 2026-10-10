"""The 12-bit altitude field: Q = 1 (25 ft steps) and Gillham code (Q = 0, 100 ft steps)."""

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import me_bits, put_me_bits
from adsb.decode import decode_extended_squitter
from adsb.decode.altitude import Q_BIT, decode_ac12
from adsb.decode.position import AirbornePosition
from adsb.encode import encode_extended_squitter
from adsb.encode.altitude import encode_ac12
from adsb.encode.position import airborne_position_me
from adsb.message import check_message, to_hex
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


def test_every_gillham_field_matches_referee() -> None:
    # All 2,047 nonzero Q = 0 fields, invalid codes (None) included.
    mismatches = [f for f in GILLHAM_FIELDS if decode_ac12(f) != referee_altitude(f)]
    assert mismatches == []


def field_with(*positions: int) -> int:
    """A 12-bit field with ones at these bit positions (1 = most significant)."""
    return sum(1 << (12 - p) for p in positions)


def test_gillham_zero_feet() -> None:
    # 0 ft is 13 hundred-foot steps above -1300 ft: 500 ft count 2 (Gray 011, so
    # B2 and B4) and 100 ft count 3 (Gray 010, so C2). C2 is field bit 3, B2 bit 9,
    # B4 bit 11.
    assert decode_ac12(field_with(3, 9, 11)) == 0


def test_gillham_100_ft_codes_0_5_and_6_are_invalid() -> None:
    # C1 C2 C4 all zero (count 0) is never sent; nor are Gray 111 (5) and 101 (6).
    for c_bits in [(), (1, 3, 5), (1, 5)]:
        assert decode_ac12(field_with(*c_bits, 9, 11)) is None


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
    assert encode_ac12(None, gillham=True) == 0


GILLHAM_ALTITUDES = range(-1200, 126_701, 100)


def test_gillham_round_trip_at_every_100_ft() -> None:
    for alt_ft in GILLHAM_ALTITUDES:
        field = encode_ac12(alt_ft, gillham=True)
        assert not field & Q_BIT
        assert decode_ac12(field) == alt_ft


def test_neighbouring_gillham_altitudes_differ_in_one_bit() -> None:
    # Why the code exists: an altimeter's encoder read part-way between two
    # steps can only be one step out, never wildly wrong.
    fields = [encode_ac12(alt_ft, gillham=True) for alt_ft in GILLHAM_ALTITUDES]
    assert all(bin(a ^ b).count("1") == 1 for a, b in zip(fields, fields[1:], strict=False))


def test_pymodes_decodes_our_gillham_encoding() -> None:
    wrong = [a for a in GILLHAM_ALTITUDES if referee_altitude(encode_ac12(a, gillham=True)) != a]
    assert wrong == []


@given(st.floats(-1249, 126_749))
def test_gillham_encoding_rounds_to_the_nearest_100_ft(alt_ft: float) -> None:
    decoded = decode_ac12(encode_ac12(alt_ft, gillham=True))
    assert decoded is not None
    assert abs(decoded - alt_ft) <= 50


@pytest.mark.parametrize("alt_ft", [-1013, 50188, float("nan"), float("inf")])
def test_encoder_rejects_unrepresentable_altitude(alt_ft: float) -> None:
    with pytest.raises(ValueError):
        encode_ac12(alt_ft)


@pytest.mark.parametrize("alt_ft", [-1251, 126_751, float("nan"), float("inf")])
def test_gillham_encoder_rejects_unrepresentable_altitude(alt_ft: float) -> None:
    with pytest.raises(ValueError):
        encode_ac12(alt_ft, gillham=True)


def test_a_gillham_position_message_decodes_end_to_end() -> None:
    me = airborne_position_me(52.3, 4.8, 36_100, odd=False, gillham=True)
    msg = encode_extended_squitter(0x4840D6, me)
    payload = decode_extended_squitter(check_message(msg, 112, frozenset()))
    assert isinstance(payload, AirbornePosition)
    assert payload.alt_baro_ft == 36_100
    assert pyModeS.decode(to_hex(msg, 112))["altitude"] == 36_100
