"""The DF11 acquisition squitter encoder."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pyModeS import util

from adsb.encode import encode_all_call
from adsb.message import Message, check_message, to_hex
from tests.vectors import DF11_ACQ


def test_reproduces_framing_vector() -> None:
    assert encode_all_call(0x484FDE, ca=5) == int(DF11_ACQ.msg_hex, 16)


@given(st.integers(1, (1 << 24) - 1), st.integers(0, 7))
def test_is_accepted_and_confirms_its_address(icao: int, ca: int) -> None:
    msg = encode_all_call(icao, ca=ca)
    assert check_message(msg, 56, frozenset()) == Message(
        raw=msg, nbits=56, df=11, icao=icao, corrected_bit=None, confirms_address=True
    )


@given(st.integers(1, (1 << 24) - 1))
def test_referee_agrees(icao: int) -> None:
    text = to_hex(encode_all_call(icao), 56)
    assert (util.df(text), util.icao(text), util.crc(text)) == (11, f"{icao:06X}", 0)


@pytest.mark.parametrize(("icao", "ca"), [(1 << 24, 5), (-1, 5), (0x484FDE, 8)])
def test_rejects_fields_that_do_not_fit(icao: int, ca: int) -> None:
    with pytest.raises(ValueError):
        encode_all_call(icao, ca=ca)
