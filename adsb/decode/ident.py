"""Aircraft identification (TC 1-4): emitter category and callsign.

Reference: The 1090MHz Riddle, "Aircraft identification"
(https://mode-s.org/1090mhz/content/ads-b/2-identification.html).

ME bits:

    1-5    type code (1-4)
    6-8    category (CA); with the TC it names the emitter category, e.g. TC 4 + CA 3 = "A3"
    9-56   eight 6-bit characters

Character codes 1-26 are A-Z, 32 is a space and 48-57 are 0-9. Every other code
is invalid. Like pyModeS we show an invalid code as '#', so a damaged callsign
stays visibly damaged instead of being quietly shortened; the tracker (M5)
ignores callsigns that contain '#'. Spaces are stripped from both ends, as
pyModeS does (trailing spaces are padding; leading ones carry no meaning);
spaces inside the callsign are kept.
"""

from dataclasses import dataclass

from adsb.bits import me_bits

INVALID_CHAR = "#"


def _build_charset() -> str:
    chars = [INVALID_CHAR] * 64
    for i in range(26):
        chars[1 + i] = chr(ord("A") + i)
    chars[32] = " "
    for d in range(10):
        chars[48 + d] = str(d)
    return "".join(chars)


# CHARSET[code] is the character for a 6-bit code.
CHARSET = _build_charset()


@dataclass(frozen=True)
class Identification:
    tc: int
    category: int  # ME 6-8 (CA)
    callsign: str  # outer spaces stripped; '#' marks an invalid character


def decode_identification(msg: int) -> Identification:
    """Decode a 112-bit DF17/18 identification message (TC 1-4)."""
    tc = me_bits(msg, 1, 5)
    if not 1 <= tc <= 4:
        raise ValueError(f"TC {tc} is not an identification message")
    chars = (CHARSET[me_bits(msg, 9 + 6 * i, 14 + 6 * i)] for i in range(8))
    return Identification(tc=tc, category=me_bits(msg, 6, 8), callsign="".join(chars).strip(" "))
