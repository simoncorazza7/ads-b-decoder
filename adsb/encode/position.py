"""Encode airborne positions (TC 9-18) and CPR. See decode/position.py for the idea."""

import math

from adsb.bits import put_me_bits
from adsb.decode.position import BARO_TCS, CPR_SCALE, GNSS_TCS, NL
from adsb.encode.altitude import encode_ac12


def cpr_encode(lat: float, lon: float, *, odd: bool, surface: bool = False) -> tuple[int, int]:
    """Return (LAT-CPR, LON-CPR) for a position, as an even or odd frame; with
    surface=True for a surface position, whose zones span 90 degrees, not 360
    (decode/surface.py).

    i = 0 even, 1 odd:

        dlat       = 360 / (60 - i)
        zone, rem  = divmod(lat, dlat)       # floor(lat / dlat) and lat mod dlat
        yz         = floor(2**17 * rem / dlat + 0.5)
        rlat       = dlat * (yz / 2**17 + zone)
        dlon       = 360 / max(NL(rlat) - i, 1)
        xz         = floor(2**17 * (lon mod dlon) / dlon + 0.5)

    rlat is the latitude the receiver will decode, so NL is taken there rather
    than at `lat`. Both fields are reduced mod 2**17: rounding up to a full zone
    wraps to 0.

    The zone and remainder must come from one divmod. Computed separately, the
    rounded floor(lat / dlat) and the exact `lat mod dlat` can disagree by one
    at a zone edge, which puts rlat a zone away; NL(rlat) is then wrong and so
    is the encoded longitude (by 15 degrees in one case found).
    """
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError(f"position must be finite, not ({lat}, {lon})")
    if not -90 <= lat <= 90:
        raise ValueError(f"latitude {lat} is outside -90 to 90")
    i = int(odd)
    span = 90 if surface else 360
    dlat = span / (60 - i)
    zone, rem = divmod(lat, dlat)
    yz = math.floor(CPR_SCALE * rem / dlat + 0.5)
    rlat = dlat * (yz / CPR_SCALE + zone)
    dlon = span / max(NL(rlat) - i, 1)
    xz = math.floor(CPR_SCALE * (lon % dlon) / dlon + 0.5)
    return yz % CPR_SCALE, xz % CPR_SCALE


def airborne_position_me(
    lat: float,
    lon: float,
    alt_ft: float | None,
    *,
    odd: bool,
    tc: int = 11,
    gillham: bool = False,
    nic_b: int = 0,
) -> int:
    """Return the ME field of an airborne position message: alt_ft is barometric
    altitude for TC 9-18 and GNSS height for TC 20-22, coded alike, in 25 ft
    steps, or with gillham=True in Gillham code (100 ft steps).

    nic_b is NIC supplement B (ME 8), 0 or 1. T and surveillance status are left 0.
    """
    if tc not in BARO_TCS and tc not in GNSS_TCS:
        raise ValueError(f"TC {tc} is not an airborne position type (9-18 or 20-22)")
    if nic_b not in (0, 1):
        raise ValueError(f"NIC-B must be 0 or 1, not {nic_b}")
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd)
    return (
        put_me_bits(tc, 1, 5)
        | put_me_bits(nic_b, 8, 8)
        | put_me_bits(encode_ac12(alt_ft, gillham=gillham), 9, 20)
        | put_me_bits(int(odd), 22, 22)
        | put_me_bits(lat_cpr, 23, 39)
        | put_me_bits(lon_cpr, 40, 56)
    )
