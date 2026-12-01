"""Type-code dispatch for extended squitters."""

import pytest

from adsb.bits import put_me_bits
from adsb.decode import decode_extended_squitter
from adsb.decode.ident import Identification
from adsb.decode.position import AirbornePosition
from adsb.decode.status import AircraftStatus, OperationalStatus, TargetState
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.encode import encode_extended_squitter
from adsb.message import Message, check_message, from_hex
from tests.vectors import (
    DF11_ACQ,
    DF18_KLM,
    IDENT_KLM1023,
    POS_EVEN,
    POS_ODD,
    VEL_AIR,
    VEL_GROUND,
)

NOBODY: frozenset[int] = frozenset()


def accepted(msg: int, nbits: int = 112) -> Message:
    message = check_message(msg, nbits, NOBODY)
    assert message is not None
    return message


def from_vector(msg_hex: str) -> Message:
    return accepted(*from_hex(msg_hex))


def es_with_tc(tc: int, *, df: int = 17, ca: int = 5, subtype: int = 0) -> Message:
    me = put_me_bits(tc, 1, 5) | put_me_bits(subtype, 6, 8)
    return accepted(encode_extended_squitter(0x4840D6, me, df=df, ca=ca))


@pytest.mark.parametrize(
    ("msg_hex", "kind"),
    [
        (IDENT_KLM1023.msg_hex, Identification),
        (POS_EVEN.msg_hex, AirbornePosition),
        (POS_ODD.msg_hex, AirbornePosition),
        (VEL_GROUND.msg_hex, GroundVelocity),
        (VEL_AIR.msg_hex, AirVelocity),
        (DF18_KLM.msg_hex, Identification),
    ],
)
def test_vectors_dispatch_to_the_right_decoder(msg_hex: str, kind: type) -> None:
    assert isinstance(decode_extended_squitter(from_vector(msg_hex)), kind)


def test_dispatch_returns_the_type_decoders_result() -> None:
    decoded = decode_extended_squitter(from_vector(IDENT_KLM1023.msg_hex))
    assert decoded == Identification(tc=4, category=0, callsign="KLM1023")


@pytest.mark.parametrize("tc", [*range(1, 5), *range(5, 9), *range(9, 19), 19, *range(20, 23)])
def test_supported_type_codes(tc: int) -> None:
    subtype = 1 if tc == 19 else 0
    assert decode_extended_squitter(es_with_tc(tc, subtype=subtype)) is not None


@pytest.mark.parametrize("tc", [0, *range(23, 28), 30])
def test_unsupported_type_codes_return_none(tc: int) -> None:
    assert decode_extended_squitter(es_with_tc(tc)) is None


# es_with_tc puts `subtype` in ME bits 6-8; TC 29's subtype is only bits 6-7.
@pytest.mark.parametrize(
    ("tc", "bits_6_to_8", "kind"),
    [
        (28, 1, AircraftStatus),
        (29, 0b010, TargetState),
        (31, 0, OperationalStatus),
        (31, 1, OperationalStatus),
    ],
)
def test_status_type_codes(tc: int, bits_6_to_8: int, kind: type) -> None:
    assert isinstance(decode_extended_squitter(es_with_tc(tc, subtype=bits_6_to_8)), kind)


@pytest.mark.parametrize(("tc", "bits_6_to_8"), [(28, 0), (28, 2), (29, 0), (31, 2)])
def test_undecoded_status_subtypes_return_none(tc: int, bits_6_to_8: int) -> None:
    assert decode_extended_squitter(es_with_tc(tc, subtype=bits_6_to_8)) is None


def test_reserved_velocity_subtype_returns_none() -> None:
    assert decode_extended_squitter(es_with_tc(19, subtype=0)) is None


@pytest.mark.parametrize("cf", [0, 1])
def test_df18_adsb_control_fields_are_decoded(cf: int) -> None:
    assert decode_extended_squitter(es_with_tc(4, df=18, ca=cf)) is not None


@pytest.mark.parametrize("cf", [2, 3, 4, 5, 6, 7])
def test_df18_tisb_and_other_control_fields_are_not_decoded_yet(cf: int) -> None:
    assert decode_extended_squitter(es_with_tc(4, df=18, ca=cf)) is None


def test_non_extended_squitter_returns_none() -> None:
    assert decode_extended_squitter(accepted(*from_hex(DF11_ACQ.msg_hex))) is None
