"""Airborne velocity (TC 19), subtypes 1-4.

Reference: The 1090MHz Riddle, "Airborne velocity"
(https://mode-s.org/1090mhz/content/ads-b/5-airborne-velocity.html).

ME bits shared by every subtype:

    1-5    type code 19
    6-8    subtype
    11-13  NACv, the velocity's accuracy (NUCr in version 0; see decode/integrity.py)
    36     vertical-rate source: 0 GNSS, 1 barometric
    37     vertical-rate sign: 1 = descending
    38-46  vertical rate: (value - 1) * 64 ft/min; 0 = unavailable
    49     GNSS-minus-baro sign: 1 = GNSS height below the barometric altitude
    50-56  GNSS-minus-baro difference: (value - 1) * 25 ft; 0 = unavailable,
           127 = beyond 3,137.5 ft (no value, as pyModeS reads it)

The difference is how far the GNSS height lies above the barometric altitude.
Barometric altitude assumes a standard atmosphere, so the two drift apart with
the weather; readsb adds the difference to the barometric altitude to give a
geometric one (alt_geom), which the tracker does too.

Subtypes 1 and 2 give ground velocity as east and north components:

    14     E-W sign: 1 = flying west
    15-24  E-W speed: value - 1 kt; 0 = unavailable
    25     N-S sign: 1 = flying south
    26-35  N-S speed: value - 1 kt; 0 = unavailable

    gs = hypot(v_e, v_n),   track = degrees(atan2(v_e, v_n)) mod 360

atan2 takes the east component first because track is measured clockwise from
north, not anticlockwise from east as in maths.

Subtypes 3 and 4 give airspeed and magnetic heading (used when GNSS velocity
isn't available):

    14     heading available
    15-24  heading * 360/1024 degrees
    25     airspeed type: 0 IAS, 1 TAS
    26-35  airspeed: value - 1 kt; 0 = unavailable

Subtypes 2 and 4 are the supersonic versions: speeds are in 4 kt units.

Subtypes 0 and 5-7 are reserved and return None. dump1090-fa ignores them too;
pyModeS still reports their vertical rate. That difference is deliberate
(decided 2026-10-09).

Not decoded: intent change and IFR capability (bits 9-10).
"""

import math
from dataclasses import dataclass

from adsb.bits import me_bits

GROUND_SUBTYPES = (1, 2)
AIR_SUBTYPES = (3, 4)
SUPERSONIC_SUBTYPES = (2, 4)
SUPERSONIC_FACTOR = 4
VRATE_STEP_FPM = 64
HEADING_STEP_DEG = 360 / 1024
DIFF_STEP_FT = 25
DIFF_BEYOND = 127  # the GNSS-minus-baro difference is off the scale


@dataclass(frozen=True)
class GroundVelocity:
    subtype: int
    v_e_kt: int | None  # east positive
    v_n_kt: int | None  # north positive
    gs_kt: float | None  # None unless both components are available
    track_deg: float | None
    vrate_fpm: int | None  # climbing positive
    vrate_source: str  # "GNSS" or "BARO"
    gnss_minus_baro_ft: int | None = None
    nac_v: int = 0


@dataclass(frozen=True)
class AirVelocity:
    subtype: int
    heading_deg: float | None  # magnetic
    airspeed_kt: int | None
    airspeed_type: str  # "IAS" or "TAS"
    vrate_fpm: int | None
    vrate_source: str
    gnss_minus_baro_ft: int | None = None
    nac_v: int = 0


def _signed(magnitude_field: int, negative: int, scale: int) -> int | None:
    """A sign bit plus a "value - 1, 0 = unavailable" field, times `scale`."""
    if magnitude_field == 0:
        return None
    value = (magnitude_field - 1) * scale
    return -value if negative else value


def decode_velocity(msg: int) -> GroundVelocity | AirVelocity | None:
    """Decode a 112-bit DF17/18 airborne velocity message, or None for a reserved subtype."""
    tc = me_bits(msg, 1, 5)
    if tc != 19:
        raise ValueError(f"TC {tc} is not an airborne velocity message")
    subtype = me_bits(msg, 6, 8)
    if subtype not in GROUND_SUBTYPES + AIR_SUBTYPES:
        return None

    scale = SUPERSONIC_FACTOR if subtype in SUPERSONIC_SUBTYPES else 1
    vrate_source = "BARO" if me_bits(msg, 36, 36) else "GNSS"
    vrate_fpm = _signed(me_bits(msg, 38, 46), me_bits(msg, 37, 37), VRATE_STEP_FPM)
    diff_field = me_bits(msg, 50, 56)
    gnss_minus_baro_ft = (
        None
        if diff_field == DIFF_BEYOND
        else _signed(diff_field, me_bits(msg, 49, 49), DIFF_STEP_FT)
    )
    nac_v = me_bits(msg, 11, 13)

    if subtype in GROUND_SUBTYPES:
        v_e = _signed(me_bits(msg, 15, 24), me_bits(msg, 14, 14), scale)
        v_n = _signed(me_bits(msg, 26, 35), me_bits(msg, 25, 25), scale)
        gs_kt = track_deg = None
        if v_e is not None and v_n is not None:
            gs_kt = math.hypot(v_e, v_n)
            track_deg = math.degrees(math.atan2(v_e, v_n)) % 360
        return GroundVelocity(
            subtype, v_e, v_n, gs_kt, track_deg, vrate_fpm, vrate_source, gnss_minus_baro_ft, nac_v
        )

    heading_deg = me_bits(msg, 15, 24) * HEADING_STEP_DEG if me_bits(msg, 14, 14) else None
    airspeed_kt = _signed(me_bits(msg, 26, 35), 0, scale)
    airspeed_type = "TAS" if me_bits(msg, 25, 25) else "IAS"
    return AirVelocity(
        subtype,
        heading_deg,
        airspeed_kt,
        airspeed_type,
        vrate_fpm,
        vrate_source,
        gnss_minus_baro_ft,
        nac_v,
    )
