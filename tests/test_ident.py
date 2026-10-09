"""Aircraft identification (TC 1-4): decoder, encoder and the ES message encoder."""

import string

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import put_me_bits
from adsb.crc import remainder
from adsb.decode.ident import CHARSET, Identification, decode_identification
from adsb.encode import encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.message import to_hex
from tests.vectors import DF18_KLM, IDENT_KLM1023

KLM = int(IDENT_KLM1023.msg_hex, 16)
VALID_CHARS = string.ascii_uppercase + string.digits + " "

callsigns = st.text(alphabet=VALID_CHARS, max_size=8)


def raw_ident(codes: list[int], tc: int = 4, category: int = 0) -> int:
    """A DF17 identification message built from raw 6-bit character codes."""
    me = put_me_bits(tc, 1, 5) | put_me_bits(category, 6, 8)
    for i, code in enumerate(codes):
        me |= put_me_bits(code, 9 + 6 * i, 14 + 6 * i)
    return encode_extended_squitter(0x4840D6, me)


# --- Decoding -------------------------------------------------------------


def test_decodes_published_vector() -> None:
    assert decode_identification(KLM) == Identification(tc=4, category=0, callsign="KLM1023")


def test_charset_matches_the_spec() -> None:
    expected = {i: chr(ord("A") + i - 1) for i in range(1, 27)}
    expected[32] = " "
    expected |= {48 + d: str(d) for d in range(10)}
    for code in range(64):
        assert CHARSET[code] == expected.get(code, "#"), code


def test_invalid_codes_show_as_hash_like_pymodes() -> None:
    msg = raw_ident([11, 12, 27, 49, 48, 50, 51, 32])
    assert decode_identification(msg).callsign == "KL#1023"


def test_trailing_invalid_code_is_kept() -> None:
    msg = raw_ident([11, 12, 13, 49, 48, 50, 51, 27])
    assert decode_identification(msg).callsign == "KLM1023#"


def test_outer_spaces_are_stripped_like_pymodes() -> None:
    assert decode_identification(raw_ident([1, 32, 2] + [32] * 5)).callsign == "A B"
    assert decode_identification(raw_ident([32, 32, 1] + [32] * 5)).callsign == "A"
    assert decode_identification(raw_ident([32] * 8)).callsign == ""


@pytest.mark.parametrize("tc", [0, 5, 19])
def test_decoder_rejects_other_type_codes(tc: int) -> None:
    with pytest.raises(ValueError):
        decode_identification(raw_ident([32] * 8, tc=tc))


# --- Encoding -------------------------------------------------------------


def test_encoders_reproduce_published_vector() -> None:
    me = identification_me("KLM1023", tc=4, category=0)
    assert encode_extended_squitter(0x4840D6, me) == KLM


def test_df18_encoding_reproduces_framing_vector() -> None:
    me = identification_me("KLM1023", tc=4, category=0)
    assert encode_extended_squitter(0x4840D6, me, df=18, ca=0) == int(DF18_KLM.msg_hex, 16)


@given(callsigns, st.integers(1, 4), st.integers(0, 7))
def test_round_trip(callsign: str, tc: int, category: int) -> None:
    msg = encode_extended_squitter(0xABCDEF, identification_me(callsign, tc, category))
    assert remainder(msg, 112) == 0
    assert decode_identification(msg) == Identification(tc, category, callsign.strip(" "))


@given(callsigns, st.integers(1, 4), st.integers(0, 7))
def test_pymodes_decodes_our_encoding(callsign: str, tc: int, category: int) -> None:
    msg = encode_extended_squitter(0xABCDEF, identification_me(callsign, tc, category))
    d = pyModeS.decode(to_hex(msg, 112))
    assert d["crc_valid"] is True
    assert d["typecode"] == tc
    assert d["category"] == category
    assert d["callsign"] == callsign.strip(" ")


@pytest.mark.parametrize("callsign", ["KLM10234X", "klm1023", "KL-1023", "KL#1023"])
def test_encoder_rejects_unencodable_callsign(callsign: str) -> None:
    with pytest.raises(ValueError):
        identification_me(callsign)


@pytest.mark.parametrize(("tc", "category"), [(0, 0), (5, 0), (4, 8), (4, -1)])
def test_encoder_rejects_bad_tc_or_category(tc: int, category: int) -> None:
    with pytest.raises(ValueError):
        identification_me("KLM1023", tc, category)


@pytest.mark.parametrize(
    ("kwargs", "icao", "me"),
    [({"df": 17}, 1 << 24, 0), ({"df": 11}, 0, 0), ({"ca": 8}, 0, 0), ({}, 0, 1 << 56)],
    ids=["icao-too-wide", "not-es-df", "ca-too-wide", "me-too-wide"],
)
def test_es_encoder_rejects_bad_fields(kwargs: dict, icao: int, me: int) -> None:
    with pytest.raises(ValueError):
        encode_extended_squitter(icao, me, **kwargs)
