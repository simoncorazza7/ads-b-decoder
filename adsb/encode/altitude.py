"""Encode the 12-bit altitude field with Q = 1. See decode/altitude.py for the layout."""

import math

from adsb.decode.altitude import Q_BIT


def encode_ac12(alt_ft: float | None) -> int:
    """Return the altitude field for `alt_ft`, rounded to the nearest 25 ft.

    None encodes as 0 (unavailable). Raises ValueError outside -1000 to 50,175 ft.
    """
    if alt_ft is None:
        return 0
    if not math.isfinite(alt_ft):
        raise ValueError(f"altitude must be finite, not {alt_ft}")
    n = round((alt_ft + 1000) / 25)
    if not 0 <= n <= 2047:
        raise ValueError(f"{alt_ft} ft is outside -1000 to 50,175 ft")
    return ((n >> 4) << 5) | Q_BIT | (n & 0xF)
