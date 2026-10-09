"""Encode aircraft identification (TC 1-4). See decode/ident.py for the layout."""

from adsb.bits import put_me_bits
from adsb.decode.ident import CHARSET, INVALID_CHAR

# The inverse of CHARSET, for the characters that have a code.
_CODE = {char: code for code, char in enumerate(CHARSET) if char != INVALID_CHAR}


def identification_me(callsign: str, tc: int = 4, category: int = 0) -> int:
    """Return the ME field for a callsign of up to 8 characters (A-Z, 0-9, space)."""
    if not 1 <= tc <= 4:
        raise ValueError(f"identification TC must be 1-4, not {tc}")
    if len(callsign) > 8:
        raise ValueError(f"callsign {callsign!r} is longer than 8 characters")
    bad = sorted(set(callsign) - _CODE.keys())
    if bad:
        raise ValueError(f"callsign {callsign!r} has characters with no code: {bad}")
    me = put_me_bits(tc, 1, 5) | put_me_bits(category, 6, 8)
    for i, char in enumerate(callsign.ljust(8)):
        me |= put_me_bits(_CODE[char], 9 + 6 * i, 14 + 6 * i)
    return me
