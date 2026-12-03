"""Encode airborne velocity (TC 19), subtypes 1-4. See decode/velocity.py for the layout.

Bits 9-10 (intent change, IFR capability) and 47-48 (reserved) are left 0.
"""

import math

from adsb.bits import put_me_bits
from adsb.decode.velocity import (
    DIFF_STEP_FT,
    HEADING_STEP_DEG,
    SUPERSONIC_FACTOR,
    VRATE_STEP_FPM,
)

MAX_FIELD = 1023  # 10-bit speed fields; value - 1 gives at most 1022 units
MAX_VRATE_FIELD = 511  # 9-bit vertical-rate field
MAX_DIFF_FIELD = 126  # 7-bit GNSS-minus-baro field; 127 means beyond 3,137.5 ft
VRATE_SOURCES = {"GNSS": 0, "BARO": 1}
AIRSPEED_TYPES = {"IAS": 0, "TAS": 1}


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, not {value}")


def _signed_field(name: str, value: float | None, step: float, max_field: int) -> tuple[int, int]:
    """Return (sign bit, "value - 1, 0 = unavailable" field) for a value in `step` units."""
    if value is None:
        return 0, 0
    _require_finite(name, value)
    field = round(abs(value) / step) + 1
    if field > max_field:
        raise ValueError(f"{name} {value} is beyond {(max_field - 1) * step}")
    return int(value < 0), field


def _shared_bits(
    vrate_fpm: float | None, vrate_source: str, gnss_minus_baro_ft: float | None, nac_v: int
) -> int:
    """The fields every subtype shares: NACv, vertical rate, and GNSS minus baro."""
    if not 0 <= nac_v <= 7:
        raise ValueError(f"NACv must be 0-7, not {nac_v}")
    if vrate_source not in VRATE_SOURCES:
        raise ValueError(f"vertical-rate source must be GNSS or BARO, not {vrate_source!r}")
    sign, field = _signed_field("vertical rate", vrate_fpm, VRATE_STEP_FPM, MAX_VRATE_FIELD)
    diff_sign, diff_field = _signed_field(
        "GNSS minus baro", gnss_minus_baro_ft, DIFF_STEP_FT, MAX_DIFF_FIELD
    )
    return (
        put_me_bits(nac_v, 11, 13)
        | put_me_bits(VRATE_SOURCES[vrate_source], 36, 36)
        | put_me_bits(sign, 37, 37)
        | put_me_bits(field, 38, 46)
        | put_me_bits(diff_sign, 49, 49)
        | put_me_bits(diff_field, 50, 56)
    )


def ground_velocity_me(
    v_e_kt: float | None,
    v_n_kt: float | None,
    *,
    vrate_fpm: float | None,
    vrate_source: str = "GNSS",
    supersonic: bool = False,
    gnss_minus_baro_ft: float | None = None,
    nac_v: int = 0,
) -> int:
    """Return the ME for a ground-velocity message (subtype 1, or 2 if supersonic).

    East and north are positive; None means unavailable. Speeds round to 1 kt
    (4 kt supersonic), the vertical rate to 64 ft/min, the GNSS-minus-baro
    difference to 25 ft. nac_v is the velocity's accuracy category, 0-7.
    """
    subtype, step = (2, SUPERSONIC_FACTOR) if supersonic else (1, 1)
    e_sign, e_field = _signed_field("east speed", v_e_kt, step, MAX_FIELD)
    n_sign, n_field = _signed_field("north speed", v_n_kt, step, MAX_FIELD)
    return (
        put_me_bits(19, 1, 5)
        | put_me_bits(subtype, 6, 8)
        | put_me_bits(e_sign, 14, 14)
        | put_me_bits(e_field, 15, 24)
        | put_me_bits(n_sign, 25, 25)
        | put_me_bits(n_field, 26, 35)
        | _shared_bits(vrate_fpm, vrate_source, gnss_minus_baro_ft, nac_v)
    )


def air_velocity_me(
    heading_deg: float | None,
    airspeed_kt: float | None,
    *,
    airspeed_type: str,
    vrate_fpm: float | None,
    vrate_source: str = "BARO",
    supersonic: bool = False,
    gnss_minus_baro_ft: float | None = None,
    nac_v: int = 0,
) -> int:
    """Return the ME for an airspeed message (subtype 3, or 4 if supersonic).

    The heading rounds to 360/1024 degrees and the airspeed to 1 kt (4 kt
    supersonic); None means unavailable. nac_v as for ground_velocity_me.
    """
    if airspeed_type not in AIRSPEED_TYPES:
        raise ValueError(f"airspeed type must be IAS or TAS, not {airspeed_type!r}")
    subtype, step = (4, SUPERSONIC_FACTOR) if supersonic else (3, 1)

    heading_available, heading_field = 0, 0
    if heading_deg is not None:
        _require_finite("heading", heading_deg)
        heading_available = 1
        heading_field = round((heading_deg % 360) / HEADING_STEP_DEG) % 1024

    if airspeed_kt is not None and airspeed_kt < 0:
        raise ValueError(f"airspeed must not be negative, not {airspeed_kt}")
    _, airspeed_field = _signed_field("airspeed", airspeed_kt, step, MAX_FIELD)

    return (
        put_me_bits(19, 1, 5)
        | put_me_bits(subtype, 6, 8)
        | put_me_bits(heading_available, 14, 14)
        | put_me_bits(heading_field, 15, 24)
        | put_me_bits(AIRSPEED_TYPES[airspeed_type], 25, 25)
        | put_me_bits(airspeed_field, 26, 35)
        | _shared_bits(vrate_fpm, vrate_source, gnss_minus_baro_ft, nac_v)
    )
