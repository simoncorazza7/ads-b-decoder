"""The 12-bit altitude field (ME 9-20 of an airborne position message, TC 9-18).

Reference: The 1090MHz Riddle, "Airborne position", altitude decoding
(https://mode-s.org/1090mhz/content/ads-b/3-airborne-position.html), and for
the Gillham code ICAO Annex 10 Vol IV, where Mode C's altitude reply defines
it, and pyModeS's _altcode.py.

Field bits, numbered 1-12 from the most significant:

    1  2  3  4  5  6  7  8  9  10 11 12
    C1 A1 C2 A2 C4 A4 B1 Q  B2 D2 B4 D4

Bit 8, Q, chooses the encoding:

- Q = 1: delete Q and read the other 11 bits as an integer N. The altitude is
  25 N - 1000 ft, covering -1000 to 50,175 ft in 25 ft steps.
- Q = 0: Gillham code, in 100 ft steps, from older altitude encoders (and for
  altitudes above 50,175 ft). The letters above name its bits.

A field of all zeros means no altitude is available.

Gillham code
------------
An altitude encoder is a disc read by a row of sensors. If a reading caught
the disc between two steps and several bits changed at once, it could come out
wildly wrong; so the code is arranged so that each 100 ft step changes exactly
one bit (test_altitude.py checks this). It has two parts:

- A 500 ft count, n500: the eight bits D2 D4 A1 A2 A4 B1 B2 B4, in that order,
  are a reflected Gray code. Decoding a Gray code g: each binary bit is the XOR
  of g's bits from the top down to it. (D1, a ninth bit for still higher
  altitudes, isn't sent.)
- A 100 ft count within that 500 ft, n100: C1 C2 C4, also Gray-coded. Only five
  values occur: 1, 2, 3, 4 and 7 (which means 5). 0, 5 and 6 are invalid.

To keep one bit changing per step across a 500 ft boundary, the 100 ft count
runs up (1 to 5) when n500 is even and down (5 to 1) when it is odd; so for odd
n500 it is read as 6 - n100. Then

    altitude = 500 n500 + 100 n100 - 1300 ft,   from -1,200 to 126,700 ft.

pyModeS (the referee) decodes the same way; test_altitude.py compares all 2,048
Q = 0 fields with it, invalid ones included.

TC 20-22 carry GNSS height in this field instead. The referees disagree on how
to read that (pyModeS: meters; dump1090-fa: this same code, in feet), so it is
deliberately left undecoded for now.
"""

from collections.abc import Sequence

FIELD_BITS = 12
Q_BIT = 1 << (FIELD_BITS - 8)  # field bit 8, counted from the most significant

# Where each Gillham bit sits in the 12-bit field (1 = most significant).
GILLHAM_POSITIONS = {
    "C1": 1,
    "A1": 2,
    "C2": 3,
    "A2": 4,
    "C4": 5,
    "A4": 6,
    "B1": 7,
    "B2": 9,
    "D2": 10,
    "B4": 11,
    "D4": 12,
}
N500_BITS = ("D2", "D4", "A1", "A2", "A4", "B1", "B2", "B4")  # most significant first
N100_BITS = ("C1", "C2", "C4")


def gray_to_binary(gray: int) -> int:
    """Decode a reflected Gray code: each bit is the XOR of the bits above it and itself."""
    value = 0
    while gray:
        value ^= gray
        gray >>= 1
    return value


def _word(named: dict[str, int], names: Sequence[str]) -> int:
    """The named bits, as an integer with the first name most significant."""
    value = 0
    for name in names:
        value = (value << 1) | named[name]
    return value


def gillham_to_ft(named: dict[str, int]) -> int | None:
    """Altitude in feet from the Gillham bits, by name (A1 ... D4), or None if
    the 100 ft code is invalid. Kept separate from the field layout, so the
    13-bit altitude code of surveillance replies (stretch goal 2) can reuse it."""
    n500 = gray_to_binary(_word(named, N500_BITS))
    n100 = gray_to_binary(_word(named, N100_BITS))
    if n100 in (0, 5, 6):
        return None
    if n100 == 7:
        n100 = 5
    if n500 % 2:  # odd 500 ft count: the 100 ft count runs downwards
        n100 = 6 - n100
    return 500 * n500 + 100 * n100 - 1300


def decode_ac12(field: int) -> int | None:
    """Return the altitude in feet, or None if unavailable or not a valid code."""
    if not 0 <= field < 1 << FIELD_BITS:
        raise ValueError(f"altitude field {field} does not fit in 12 bits")
    if field == 0:
        return None
    if not field & Q_BIT:
        # Field bit p (1 = most significant) is (field >> (12 - p)) & 1.
        named = {name: (field >> (FIELD_BITS - p)) & 1 for name, p in GILLHAM_POSITIONS.items()}
        return gillham_to_ft(named)
    above_q = field >> 5  # field bits 1-7
    below_q = field & 0xF  # field bits 9-12
    n = (above_q << 4) | below_q
    return 25 * n - 1000
