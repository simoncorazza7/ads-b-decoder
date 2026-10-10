"""Replies with address/parity (DF0, 4, 5, 16, 20, 21): the 13-bit altitude and
identity codes (stretch goal 2), checked against pyModeS."""

from pathlib import Path

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import bits
from adsb.decode import decode_message
from adsb.decode.altitude import decode_ac12
from adsb.decode.commb import CommB
from adsb.decode.ident import Identification
from adsb.decode.surveillance import (
    ALTITUDE_DFS,
    IDENTITY_DFS,
    Identity,
    ReplyAltitude,
    decode_ac13,
    decode_id13,
)
from adsb.demod import demodulate_chunks
from adsb.encode.surveillance import encode_ac13, encode_id13, encode_reply
from adsb.io import read_chunks
from adsb.message import KnownAddresses, check_message, from_hex, message_length, to_hex
from tests.vectors import DF0_AP, DF11_ACQ, DF20_AP, IDENT_KLM1023

ROOT = Path(__file__).resolve().parents[1]
ICAO = 0x4840D6
ALL_CODES = range(1 << 13)


def referee(df: int, code: int) -> object:
    """pyModeS's altitude (DF4) or squawk (DF5) for a reply carrying `code`."""
    decoded = pyModeS.decode(to_hex(encode_reply(df, ICAO, code), 56))
    return decoded["altitude"] if df == 4 else decoded["squawk"]


def reply_part(payload: object) -> object:
    """A DF20/21's altitude or identity: decode_message wraps them in a CommB,
    with the Comm-B payload that stretch goal 4 reads."""
    return payload.reply if isinstance(payload, CommB) else payload


# --- The 13-bit altitude code (DF0, 4, 16, 20) ----------------------------------------


def test_every_altitude_code_matches_referee() -> None:
    # Q = 1 (25 ft), Gillham (Q = 0), metric (M = 1, which neither decodes) and zero.
    mismatches = [c for c in ALL_CODES if decode_ac13(c) != referee(4, c)]
    assert mismatches == []


@given(st.integers(0, (1 << 12) - 1))
def test_the_altitude_code_is_the_12_bit_field_with_m_inserted(field: int) -> None:
    # M goes in after the sixth bit (C1 A1 C2 A2 C4 A4 M B1 Q ...), and is 0 for feet.
    assert decode_ac13(((field >> 6) << 7) | (field & 0x3F)) == decode_ac12(field)


def test_metric_altitudes_are_not_decoded() -> None:
    m_bit = 1 << (13 - 7)
    assert all(decode_ac13(c) is None for c in ALL_CODES if c & m_bit)


@given(st.integers(-40, 2007))  # 25 ft steps, -1,000 to 50,175 ft
def test_altitude_round_trip_in_25_ft_steps(n: int) -> None:
    assert decode_ac13(encode_ac13(25 * n)) == 25 * n


def test_altitude_round_trip_in_gillham_code() -> None:
    for alt_ft in range(-1200, 126_701, 100):
        assert decode_ac13(encode_ac13(alt_ft, gillham=True)) == alt_ft


@given(st.integers(-10, 1265))
def test_pymodes_decodes_our_altitude_codes(n: int) -> None:
    alt_ft = 100 * n
    assert referee(4, encode_ac13(alt_ft, gillham=True)) == alt_ft
    if alt_ft <= 50_100:
        assert referee(4, encode_ac13(alt_ft)) == alt_ft


# --- The identity code, or squawk (DF5, 21) -----------------------------------------


def test_every_identity_code_matches_referee() -> None:
    mismatches = [c for c in ALL_CODES if decode_id13(c) != referee(5, c)]
    assert mismatches == []


@pytest.mark.parametrize(
    ("code", "squawk"),
    [
        # C1 A1 C2 A2 C4 A4 X B1 D1 B2 D2 B4 D4: 0x0808 sets bits 2 (A1) and 10 (B2).
        (0x0808, "1200"),
        # 0xAAA sets bits 2, 4, 6 (A1 A2 A4) and 8, 10, 12 (B1 B2 B4).
        (0x0AAA, "7700"),
        (0, "0000"),
    ],
)
def test_known_squawks(code: int, squawk: str) -> None:
    assert decode_id13(code) == squawk


def test_every_squawk_round_trips() -> None:
    squawks = [f"{n:04o}" for n in range(8**4)]  # 0000 to 7777 in octal
    assert all(decode_id13(encode_id13(s)) == s for s in squawks)


@pytest.mark.parametrize("bad", ["8000", "123", "12345", "12a4"])
def test_squawks_are_four_octal_digits(bad: str) -> None:
    with pytest.raises(ValueError):
        encode_id13(bad)


# --- Messages -------------------------------------------------------------------------


@pytest.mark.parametrize("df", sorted(ALTITUDE_DFS | IDENTITY_DFS))
def test_a_reply_carries_its_address_in_the_parity(df: int) -> None:
    msg = encode_reply(df, ICAO, 0x1234)
    nbits = message_length(df)
    assert bits(msg, nbits, 20, 32) == 0x1234
    accepted = check_message(msg, nbits, frozenset({ICAO}))
    assert accepted is not None and accepted.icao == ICAO
    assert check_message(msg, nbits, frozenset()) is None  # unknown address: rejected


@pytest.mark.parametrize("vec", [DF0_AP, DF20_AP], ids=["DF0", "DF20"])
def test_vectors_decode_as_pymodes_does(vec) -> None:
    msg, nbits = from_hex(vec.msg_hex)
    message = check_message(msg, nbits, frozenset({int(vec.icao, 16)}))
    payload = reply_part(decode_message(message))
    assert isinstance(payload, ReplyAltitude)
    assert payload.alt_baro_ft == pyModeS.decode(vec.msg_hex)["altitude"]
    assert payload.alt_baro_ft is not None


def test_decode_message_covers_extended_squitter_and_replies() -> None:
    def payload(msg: int, nbits: int):
        return reply_part(decode_message(check_message(msg, nbits, frozenset({ICAO}))))

    assert isinstance(payload(*from_hex(IDENT_KLM1023.msg_hex)), Identification)
    assert payload(*from_hex(DF11_ACQ.msg_hex)) is None
    assert payload(encode_reply(4, ICAO, encode_ac13(23_400)), 56) == ReplyAltitude(23_400)
    assert payload(encode_reply(21, ICAO, encode_id13("7000")), 112) == Identity("7000")


def test_replies_in_modes1_bin_agree_with_pymodes() -> None:
    path = ROOT / "data" / "modes1.bin"
    if not path.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it as data/README.md describes")
    checked = 0
    for d in demodulate_chunks(read_chunks(path), KnownAddresses()):
        m = d.message
        if m.df not in ALTITUDE_DFS | IDENTITY_DFS:
            continue
        theirs = pyModeS.decode(to_hex(m.raw, m.nbits))
        payload = reply_part(decode_message(m))
        if m.df in ALTITUDE_DFS:
            assert payload == ReplyAltitude(theirs["altitude"])
        else:
            assert payload == Identity(theirs["squawk"])
        checked += 1
    assert checked >= 40  # modes1.bin's DF0, 4, 5, 20 and 21 replies
