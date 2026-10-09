"""AVR lines and one-line decoded summaries."""

import pytest

from adsb.decode import decode_extended_squitter
from adsb.demod import Demodulated
from adsb.message import check_message, from_hex
from adsb.output import avr_line, describe
from tests.vectors import DF11_ACQ, IDENT_KLM1023, POS_EVEN, VEL_AIR, VEL_GROUND


def demodulated(msg_hex: str, *, corrected_bit: int | None = None) -> Demodulated:
    message = check_message(*from_hex(msg_hex), frozenset())
    assert message is not None
    if corrected_bit is not None:
        message = message.__class__(**{**message.__dict__, "corrected_bit": corrected_bit})
    return Demodulated(
        sample=24_690, phase=0.25, t_s=0.012345, message=message, rssi_dbfs=-12.34, confidence=20.0
    )


@pytest.mark.parametrize("msg_hex", [IDENT_KLM1023.msg_hex, DF11_ACQ.msg_hex])
def test_avr_line_is_star_hex_semicolon(msg_hex: str) -> None:
    assert avr_line(demodulated(msg_hex).message) == f"*{msg_hex};"


@pytest.mark.parametrize(
    ("msg_hex", "expected"),
    [
        (IDENT_KLM1023.msg_hex, "DF17 4840D6 ident KLM1023 A0"),
        (POS_EVEN.msg_hex, "DF17 40621D position even 38000 ft cpr 93000,51372"),
        (VEL_GROUND.msg_hex, "DF17 485020 velocity gs 159.2 kt track 182.9 vrate -832 ft/min GNSS"),
        (VEL_AIR.msg_hex, "DF17 A05F21 velocity heading 244.0 TAS 375 kt vrate -2304 ft/min BARO"),
        (DF11_ACQ.msg_hex, "DF11 484FDE all-call"),
    ],
)
def test_describe(msg_hex: str, expected: str) -> None:
    d = demodulated(msg_hex)
    line = describe(d, decode_extended_squitter(d.message))
    assert line == f"t=0.012345 s  rssi -12.3 dBFS  {expected}"


def test_describe_flags_a_corrected_bit() -> None:
    d = demodulated(IDENT_KLM1023.msg_hex, corrected_bit=70)
    assert describe(d, decode_extended_squitter(d.message)).endswith("(fixed bit 70)")
