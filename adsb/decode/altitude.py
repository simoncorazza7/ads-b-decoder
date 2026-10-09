"""The 12-bit altitude field (ME 9-20 of an airborne position message, TC 9-18).

Reference: The 1090MHz Riddle, "Airborne position", altitude decoding
(https://mode-s.org/1090mhz/content/ads-b/3-airborne-position.html).

Field bits, numbered 1-12 from the most significant:

    1  2  3  4  5  6  7  Q  9  10 11 12

Bit 8, Q, chooses the encoding:

- Q = 1: delete Q and read the other 11 bits as an integer N. The altitude is
  25 N - 1000 ft, covering -1000 to 50,175 ft in 25 ft steps.
- Q = 0: Gillham (Gray-code) altitude in 100 ft steps, used above 50,175 ft
  and by older transponders. Not decoded yet (stretch goal 1), so it returns
  None, and test_altitude.py holds a strict xfail against pyModeS for it.

A field of all zeros means no altitude is available.

TC 20-22 carry GNSS height in this field instead. The referees disagree on how
to read that (pyModeS: meters; dump1090-fa: this same code, in feet), so it is
deliberately left undecoded for now.
"""

FIELD_BITS = 12
Q_BIT = 1 << (FIELD_BITS - 8)  # field bit 8, counted from the most significant


def decode_ac12(field: int) -> int | None:
    """Return the altitude in feet, or None if unavailable or Gillham-coded (Q = 0)."""
    if not 0 <= field < 1 << FIELD_BITS:
        raise ValueError(f"altitude field {field} does not fit in 12 bits")
    if field == 0 or not field & Q_BIT:
        return None
    above_q = field >> 5  # field bits 1-7
    below_q = field & 0xF  # field bits 9-12
    n = (above_q << 4) | below_q
    return 25 * n - 1000
