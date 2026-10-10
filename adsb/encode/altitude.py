"""Encode the 12-bit altitude field: Q = 1 (25 ft steps) or Gillham code (Q = 0,
100 ft steps). See decode/altitude.py for the layout and the code."""

import math

from adsb.decode.altitude import (
    FIELD_BITS,
    GILLHAM_POSITIONS,
    N100_BITS,
    N500_BITS,
    Q_BIT,
)

GILLHAM_MIN_FT, GILLHAM_MAX_FT = -1200, 126_700


def binary_to_gray(value: int) -> int:
    """A reflected Gray code: neighbouring values differ in exactly one bit."""
    return value ^ (value >> 1)


def _gillham_field(alt_ft: float) -> int:
    """The Q = 0 field for `alt_ft`, rounded to the nearest 100 ft: decode/altitude.py's
    steps in reverse."""
    steps = round((alt_ft + 1300) / 100)  # 100 ft steps above -1300 ft: 1 to 1280
    if not (GILLHAM_MIN_FT + 1300) // 100 <= steps <= (GILLHAM_MAX_FT + 1300) // 100:
        raise ValueError(f"{alt_ft} ft is outside {GILLHAM_MIN_FT} to {GILLHAM_MAX_FT} ft")
    n500, n100 = divmod(steps - 1, 5)
    n100 += 1  # 1 to 5
    if n500 % 2:  # odd 500 ft count: the 100 ft count runs downwards
        n100 = 6 - n100
    if n100 == 5:
        n100 = 7
    named = {}
    for names, value in ((N500_BITS, binary_to_gray(n500)), (N100_BITS, binary_to_gray(n100))):
        for k, name in enumerate(names):
            named[name] = (value >> (len(names) - 1 - k)) & 1
    return sum(bit << (FIELD_BITS - GILLHAM_POSITIONS[name]) for name, bit in named.items())


def encode_ac12(alt_ft: float | None, *, gillham: bool = False) -> int:
    """Return the altitude field for `alt_ft`: rounded to the nearest 25 ft
    (Q = 1), or with gillham=True to the nearest 100 ft in Gillham code (Q = 0).

    None encodes as 0 (unavailable). Raises ValueError outside -1000 to 50,175 ft
    (Q = 1) or -1,200 to 126,700 ft (Gillham).
    """
    if alt_ft is None:
        return 0
    if not math.isfinite(alt_ft):
        raise ValueError(f"altitude must be finite, not {alt_ft}")
    if gillham:
        return _gillham_field(alt_ft)
    n = round((alt_ft + 1000) / 25)
    if not 0 <= n <= 2047:
        raise ValueError(f"{alt_ft} ft is outside -1000 to 50,175 ft")
    return ((n >> 4) << 5) | Q_BIT | (n & 0xF)
