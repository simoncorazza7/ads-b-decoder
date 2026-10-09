"""Framing (DF, length, ICAO, hex I/O) and the per-DF CRC policy."""

from itertools import combinations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pyModeS import util

from adsb.bits import bits, flip_bit
from adsb.crc import parity
from adsb.message import Message, check_message, from_hex, message_length, to_hex
from tests.vectors import (
    ALL_VECTORS,
    DF0_AP,
    DF11_ACQ,
    DF11_IID,
    DF18_KLM,
    DF20_AP,
    FRAMING_VECTORS,
    IDENT_KLM1023,
    FramingVector,
)

NOBODY: frozenset[int] = frozenset()


def load(msg_hex: str) -> tuple[int, int]:
    return from_hex(msg_hex)


def icao_int(vec: FramingVector) -> int:
    return int(vec.icao, 16)


@st.composite
def framed_messages(draw: st.DrawFn) -> tuple[int, int]:
    """A random message whose length agrees with its DF."""
    df = draw(st.integers(0, 31))
    nbits = message_length(df)
    rest = draw(st.integers(0, (1 << (nbits - 5)) - 1))
    return (df << (nbits - 5)) | rest, nbits


# --- Length and hex I/O ---------------------------------------------------


@pytest.mark.parametrize("df", range(32))
def test_message_length_by_df(df: int) -> None:
    assert message_length(df) == (112 if df >= 16 else 56)


@pytest.mark.parametrize("df", [-1, 32])
def test_message_length_rejects_impossible_df(df: int) -> None:
    with pytest.raises(ValueError):
        message_length(df)


@pytest.mark.parametrize(
    "msg_hex", [v.msg_hex for v in ALL_VECTORS] + [v.msg_hex for v in FRAMING_VECTORS]
)
def test_hex_round_trip_of_vectors(msg_hex: str) -> None:
    assert to_hex(*from_hex(msg_hex)) == msg_hex


def test_leading_zero_survives_round_trip() -> None:
    msg, nbits = from_hex(DF0_AP.msg_hex)
    assert nbits == 56
    assert to_hex(msg, nbits) == "02E197B00179C3"


def test_from_hex_accepts_lowercase() -> None:
    assert from_hex(IDENT_KLM1023.msg_hex.lower()) == from_hex(IDENT_KLM1023.msg_hex)


@given(framed_messages())
def test_hex_round_trip(case: tuple[int, int]) -> None:
    msg, nbits = case
    text = to_hex(msg, nbits)
    assert text == text.upper()
    assert len(text) == nbits // 4
    assert from_hex(text) == (msg, nbits)


@pytest.mark.parametrize(
    "text",
    [
        "8D4840D6",  # too short
        "8D4840D6202CC371C32CE057609G",  # not hex
        "0x4840D6202CC371C32CE0576098",  # prefix
        "8D4840D6202CC371C32CE05760_8",  # int() would accept the underscore
        " 8D4840D6202CC371C32CE057609",  # int() would accept the space
        "02E197B00179C302E197B00179C3",  # DF0 needs 56 bits, not 112
        "8D4840D6202CC3",  # DF17 needs 112 bits, not 56
    ],
)
def test_from_hex_rejects_bad_input(text: str) -> None:
    with pytest.raises(ValueError):
        from_hex(text)


# --- DF and ICAO agree with the referee -----------------------------------


@pytest.mark.parametrize("vec", FRAMING_VECTORS, ids=lambda v: v.msg_hex)
def test_df_and_icao_match_referee(vec: FramingVector) -> None:
    msg, nbits = load(vec.msg_hex)
    accepted = check_message(msg, nbits, known_icaos={icao_int(vec)})
    assert accepted is not None
    assert accepted.df == util.df(vec.msg_hex)
    assert f"{accepted.icao:06X}" == util.icao(vec.msg_hex)


# --- Policy: DF17 ---------------------------------------------------------


def test_df17_clean_is_accepted_and_confirms_its_address() -> None:
    msg, nbits = load(IDENT_KLM1023.msg_hex)
    assert check_message(msg, nbits, NOBODY) == Message(
        raw=msg, nbits=112, df=17, icao=0x4840D6, corrected_bit=None, confirms_address=True
    )


@pytest.mark.parametrize("pos", [6, 20, 50, 100, 112])
def test_df17_single_bit_error_is_corrected_without_confirming(pos: int) -> None:
    msg, nbits = load(IDENT_KLM1023.msg_hex)
    accepted = check_message(flip_bit(msg, nbits, pos), nbits, NOBODY)
    assert accepted == Message(
        raw=msg, nbits=112, df=17, icao=0x4840D6, corrected_bit=pos, confirms_address=False
    )


def test_df17_two_bit_error_is_rejected() -> None:
    msg, nbits = load(IDENT_KLM1023.msg_hex)
    damaged = flip_bit(flip_bit(msg, nbits, 40), nbits, 41)
    assert check_message(damaged, nbits, {0x4840D6}) is None


@pytest.mark.parametrize("pos", range(1, 6))
def test_df17_with_damaged_df_field_is_not_rescued(pos: int) -> None:
    msg, nbits = load(IDENT_KLM1023.msg_hex)
    damaged = flip_bit(msg, nbits, pos)
    # The new DF may need a different length; either way, nothing is accepted.
    new_df = bits(damaged, nbits, 1, 5)
    if message_length(new_df) == nbits:
        assert check_message(damaged, nbits, {0x4840D6}) is None
    else:
        with pytest.raises(ValueError):
            check_message(damaged, nbits, {0x4840D6})


# --- Policy: DF18 ---------------------------------------------------------


def test_df18_clean_is_accepted_but_never_confirms() -> None:
    msg, nbits = load(DF18_KLM.msg_hex)
    accepted = check_message(msg, nbits, NOBODY)
    assert accepted == Message(
        raw=msg, nbits=112, df=18, icao=0x4840D6, corrected_bit=None, confirms_address=False
    )


def test_df18_single_bit_error_is_corrected() -> None:
    msg, nbits = load(DF18_KLM.msg_hex)
    accepted = check_message(flip_bit(msg, nbits, 70), nbits, NOBODY)
    assert accepted is not None
    assert (accepted.raw, accepted.corrected_bit) == (msg, 70)


# --- Policy: DF11 ---------------------------------------------------------


def test_df11_clean_with_iid_zero_is_accepted_and_confirms() -> None:
    msg, nbits = load(DF11_ACQ.msg_hex)
    assert check_message(msg, nbits, NOBODY) == Message(
        raw=msg, nbits=56, df=11, icao=0x484FDE, corrected_bit=None, confirms_address=True
    )


def test_df11_clean_with_iid_needs_a_known_address() -> None:
    msg, nbits = load(DF11_IID.msg_hex)
    assert check_message(msg, nbits, NOBODY) is None
    assert check_message(msg, nbits, {icao_int(DF11_IID)}) == Message(
        raw=msg, nbits=56, df=11, icao=0x484FDE, corrected_bit=None, confirms_address=False
    )


@pytest.mark.parametrize("pos", [6, 9, 20, 32, 40])
def test_df11_single_bit_error_needs_a_known_address(pos: int) -> None:
    # Positions 9-32 are in the address itself, so the address is read after correcting.
    msg, nbits = load(DF11_ACQ.msg_hex)
    damaged = flip_bit(msg, nbits, pos)
    assert check_message(damaged, nbits, NOBODY) is None
    assert check_message(damaged, nbits, {icao_int(DF11_ACQ)}) == Message(
        raw=msg, nbits=56, df=11, icao=0x484FDE, corrected_bit=pos, confirms_address=False
    )


def test_df11_two_bit_errors_are_rejected_even_when_known() -> None:
    msg, nbits = load(DF11_ACQ.msg_hex)
    known = {icao_int(DF11_ACQ)}
    # Bit 1 is skipped: flipping it makes DF >= 16, a length error that
    # test_length_must_agree_with_df covers. Flips in bits 2-5 give DFs 1-3,
    # 7-10, 13-15, none of which we accept.
    for a, b in combinations(range(2, 57), 2):
        damaged = flip_bit(flip_bit(msg, nbits, a), nbits, b)
        accepted = check_message(damaged, nbits, known)
        # A 2-bit error confined to the IID bits (50-56) reads as a clean reply
        # with a different IID, exactly as dump1090-fa and readsb read it.
        if a >= 50:
            assert accepted is not None and accepted.corrected_bit is None
        else:
            assert accepted is None, (a, b)


# --- Policy: address/parity -----------------------------------------------


@pytest.mark.parametrize("vec", [DF0_AP, DF20_AP], ids=["DF0", "DF20"])
def test_address_parity_needs_a_known_address(vec: FramingVector) -> None:
    msg, nbits = load(vec.msg_hex)
    assert check_message(msg, nbits, NOBODY) is None
    assert check_message(msg, nbits, {icao_int(vec)}) == Message(
        raw=msg,
        nbits=nbits,
        df=vec.df,
        icao=icao_int(vec),
        corrected_bit=None,
        confirms_address=False,
    )


@pytest.mark.parametrize("vec", [DF0_AP, DF20_AP], ids=["DF0", "DF20"])
def test_address_parity_is_never_corrected(vec: FramingVector) -> None:
    msg, nbits = load(vec.msg_hex)
    damaged = flip_bit(msg, nbits, 20)
    assert check_message(damaged, nbits, {icao_int(vec)}) is None


# --- Policy: everything else ----------------------------------------------


@pytest.mark.parametrize("df", [19, 22, 24, 31])
def test_unsupported_df_is_rejected_even_with_valid_parity(df: int) -> None:
    body = (df << 107) | (0x4840D6 << 80)
    msg = body | parity(body, 112)
    assert check_message(msg, 112, {0x4840D6}) is None


def test_all_zero_message_is_rejected() -> None:
    # DF0 with remainder 0 would otherwise claim address 000000.
    assert check_message(0, 56, {0}) is None


def test_length_must_agree_with_df() -> None:
    msg, _ = load(IDENT_KLM1023.msg_hex)
    with pytest.raises(ValueError):
        check_message(msg >> 56, 56, NOBODY)
