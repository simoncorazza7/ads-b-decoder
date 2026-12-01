"""Encode surface positions (TC 5-8). See decode/surface.py for the layout."""

import math

from adsb.bits import put_me_bits
from adsb.decode.surface import (
    MOVEMENT_BANDS,
    MOVEMENT_STOPPED,
    MOVEMENT_TOP,
    SURFACE_TCS,
    TOP_SPEED_KT,
)
from adsb.encode.position import cpr_encode

MOVEMENT_MIN_KT = MOVEMENT_BANDS[0][1]  # below this: stopped


def encode_movement(gs_kt: float | None) -> int:
    """The movement code nearest a ground speed: 0 for None, 1 below 0.125 kt
    (stopped), 124 from 175 kt up."""
    if gs_kt is None:
        return 0
    if not math.isfinite(gs_kt) or gs_kt < 0:
        raise ValueError(f"ground speed must be a non-negative number, not {gs_kt}")
    if gs_kt < MOVEMENT_MIN_KT:
        return MOVEMENT_STOPPED
    if gs_kt >= TOP_SPEED_KT:
        return MOVEMENT_TOP
    first, speed, step = next(band for band in reversed(MOVEMENT_BANDS) if band[1] <= gs_kt)
    return first + math.floor((gs_kt - speed) / step + 0.5)  # may round up into the next band


def surface_position_me(
    lat: float,
    lon: float,
    *,
    odd: bool,
    gs_kt: float | None = None,
    track_deg: float | None = None,
    tc: int = 7,
) -> int:
    """Return the ME field of a surface position message. A track of None is sent
    as not valid; T is left 0."""
    if tc not in SURFACE_TCS:
        raise ValueError(f"TC {tc} is not a surface position type (5-8)")
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd, surface=True)
    me = (
        put_me_bits(tc, 1, 5)
        | put_me_bits(encode_movement(gs_kt), 6, 12)
        | put_me_bits(int(odd), 22, 22)
        | put_me_bits(lat_cpr, 23, 39)
        | put_me_bits(lon_cpr, 40, 56)
    )
    if track_deg is not None:
        code = math.floor(track_deg % 360 * 128 / 360 + 0.5) % 128
        me |= put_me_bits(1, 13, 13) | put_me_bits(code, 14, 20)
    return me
