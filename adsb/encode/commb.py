"""Encode Comm-B registers BDS 2,0, 4,0, 5,0 and 6,0 as 56-bit MB fields: the
inverses of decode/commb.py's decoders (see there for the layouts). A field given
as None gets a clear status bit and zero value bits; values are rounded to the
register's steps. encode_reply (encode/surveillance.py) wraps an MB into a DF20/21.
"""

from adsb.decode.commb import (
    TARGET_ALT_SOURCES,
    HeadingAndSpeed,
    TrackAndTurn,
    VerticalIntention,
)
from adsb.encode.ident import _CODE

MB_BITS = 56


def _put(value: int, start: int, end: int) -> int:
    """`value` in MB bits start..end (1-indexed, inclusive)."""
    width = end - start + 1
    if not 0 <= value < 1 << width:
        raise ValueError(f"{value} does not fit in MB bits {start}-{end}")
    return value << (MB_BITS - end)


def _unsigned(value: float | None, step: float, status: int, start: int, end: int) -> int:
    """A status bit and an unsigned value in `step` units (nothing if None)."""
    if value is None:
        return 0
    return _put(1, status, status) | _put(round(value / step), start, end)


def _signed(value: float | None, step: float, status: int, sign: int, end: int) -> int:
    """A status bit, a sign bit and a magnitude: two's complement in sign..end."""
    if value is None:
        return 0
    width = end - sign  # magnitude bits
    raw = round(value / step)
    if not -(1 << width) <= raw < 1 << width:
        raise ValueError(f"{value} is out of range for MB bits {sign}-{end}")
    return _put(1, status, status) | _put(raw % (1 << (width + 1)), sign, end)


def _angle(value: float | None, step: float, status: int, sign: int, end: int) -> int:
    """An angle in degrees, sent as a signed number of `step`s (-180 to 180)."""
    if value is None:
        return 0
    steps = round(value % 360.0 / step)
    half = 1 << (end - sign)  # half a turn, in steps
    return _signed((steps - 2 * half if steps >= half else steps) * step, step, status, sign, end)


def identification_mb(callsign: str) -> int:
    """BDS 2,0 for a callsign of up to 8 characters (A-Z, 0-9, space)."""
    if len(callsign) > 8 or any(c not in _CODE for c in callsign):
        raise ValueError(f"callsign {callsign!r} can't be sent")
    mb = _put(0x20, 1, 8)
    for i, char in enumerate(callsign.ljust(8)):
        mb |= _put(_CODE[char], 9 + 6 * i, 14 + 6 * i)
    return mb


def vertical_intention_mb(report: VerticalIntention) -> int:
    """BDS 4,0. The three modes go together: all None, or all sent."""
    mb = _unsigned(report.selected_alt_mcp_ft, 16, 1, 2, 13)
    mb |= _unsigned(report.selected_alt_fms_ft, 16, 14, 15, 26)
    if report.qnh_hpa is not None:
        mb |= _put(1, 27, 27) | _put(round((report.qnh_hpa - 800.0) / 0.1), 28, 39)
    if report.vnav is not None:
        mb |= _put(1, 48, 48) | _put(int(report.vnav), 49, 49)
        mb |= _put(int(bool(report.alt_hold)), 50, 50) | _put(int(bool(report.approach)), 51, 51)
    if report.target_alt_source is not None:
        source = TARGET_ALT_SOURCES.index(report.target_alt_source)
        mb |= _put(1, 54, 54) | _put(source, 55, 56)
    return mb


def track_and_turn_mb(report: TrackAndTurn) -> int:
    """BDS 5,0."""
    return (
        _signed(report.roll_deg, 45.0 / 256.0, 1, 2, 11)
        | _angle(report.true_track_deg, 90.0 / 512.0, 12, 13, 23)
        | _unsigned(report.gs_kt, 2, 24, 25, 34)
        | _signed(report.track_rate_deg_s, 8.0 / 256.0, 35, 36, 45)
        | _unsigned(report.tas_kt, 2, 46, 47, 56)
    )


def heading_and_speed_mb(report: HeadingAndSpeed) -> int:
    """BDS 6,0."""
    return (
        _angle(report.mag_heading_deg, 90.0 / 512.0, 1, 2, 12)
        | _unsigned(report.ias_kt, 1, 13, 14, 23)
        | _unsigned(report.mach, 2.048 / 512.0, 24, 25, 34)
        | _signed(report.baro_rate_fpm, 32, 35, 36, 45)
        | _signed(report.inertial_rate_fpm, 32, 46, 47, 56)
    )
