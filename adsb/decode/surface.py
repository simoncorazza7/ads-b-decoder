"""Surface position (TC 5-8): where an aircraft is on the ground, how fast it
moves and which way.

Reference: The 1090MHz Riddle, "Surface position"
(https://mode-s.org/1090mhz/content/ads-b/4-surface-position.html). The referee
is pyModeS: decoder/bds/bds06.py and position/_cpr.py.

ME bits:

    1-5    type code: 5-8 (the lower, the more accurate the position)
    6-12   movement: ground speed in a packed, non-linear code
    13     ground track status: 1 if the track is valid
    14-20  ground track: field * 360/128 degrees
    21     T: time synchronised to UTC
    22     F: CPR format, 0 even, 1 odd
    23-39  LAT-CPR
    40-56  LON-CPR

There is no altitude: the aircraft is on the ground.

Movement. Seven bits, spent where they matter: fine steps for taxiing, coarse
ones at take-off speed. 0 means no information, 1 stopped, 124 175 kt or more,
125-127 are reserved; in between, steps grow with speed:

    codes    2-8     9-12    13-38   39-93   94-108   109-123
    from     0.125   1       2       15      70       100      kt
    step     0.125   0.25    0.5     1       2        5        kt

Surface CPR. The same idea as airborne CPR (decode/position.py), with zones a
quarter the size: an even zone is 90/60 = 1.5 degrees of latitude, not 6, so the
same 17 bits give a quarter of the step, about 1.25 m. The price is ambiguity:
the zones repeat every 90 degrees, not 360, so a pair of frames fixes the
position only up to a choice of

- latitude: the decoded value in [0, 90), or that minus 90 (the other hemisphere);
- longitude: the decoded value plus 0, 90, 180 or 270 degrees.

Those candidates are thousands of kilometres apart, so any reference within a
few hundred, such as the receiver or the aircraft's last airborne fix, picks
the right one. The latitude is chosen first, by the newer frame's distance to
the reference, then the longitude, around the circle. A single frame decodes
locally, as in the air, but against a reference within half a zone: 45 NM.
"""

import math
from dataclasses import dataclass

from adsb.bits import me_bits
from adsb.decode.position import CPR_SCALE, NL

SURFACE_TCS = range(5, 9)
SURFACE_DLAT_EVEN = 90 / 60
SURFACE_DLAT_ODD = 90 / 59
# Movement codes: the first code of each band, its speed, and the step within it.
MOVEMENT_BANDS = (
    (2, 0.125, 0.125),
    (9, 1.0, 0.25),
    (13, 2.0, 0.5),
    (39, 15.0, 1.0),
    (94, 70.0, 2.0),
    (109, 100.0, 5.0),
)
MOVEMENT_STOPPED, MOVEMENT_TOP, TOP_SPEED_KT = 1, 124, 175.0


@dataclass(frozen=True)
class SurfacePosition:
    tc: int
    gs_kt: float | None  # None if unavailable
    track_deg: float | None  # ground track, true; None if not valid
    cpr_odd: bool
    lat_cpr: int
    lon_cpr: int

    @property
    def cpr(self) -> tuple[int, int]:
        """(LAT-CPR, LON-CPR), the form cpr_surface_global() takes."""
        return self.lat_cpr, self.lon_cpr


def decode_movement(mov: int) -> float | None:
    """Ground speed in knots from the 7-bit movement code, or None."""
    if mov == 0 or mov > MOVEMENT_TOP:
        return None
    if mov == MOVEMENT_STOPPED:
        return 0.0
    if mov == MOVEMENT_TOP:
        return TOP_SPEED_KT
    first, speed, step = next(band for band in reversed(MOVEMENT_BANDS) if band[0] <= mov)
    return speed + (mov - first) * step


def decode_surface_position(msg: int) -> SurfacePosition:
    """Decode the fields of a 112-bit DF17/18 surface position message."""
    tc = me_bits(msg, 1, 5)
    if tc not in SURFACE_TCS:
        raise ValueError(f"TC {tc} is not a surface position message")
    track_valid = me_bits(msg, 13, 13) == 1
    return SurfacePosition(
        tc=tc,
        gs_kt=decode_movement(me_bits(msg, 6, 12)),
        track_deg=me_bits(msg, 14, 20) * 360 / 128 if track_valid else None,
        cpr_odd=bool(me_bits(msg, 22, 22)),
        lat_cpr=me_bits(msg, 23, 39),
        lon_cpr=me_bits(msg, 40, 56),
    )


def cpr_surface_global(
    even: tuple[int, int],
    odd: tuple[int, int],
    *,
    odd_newer: bool,
    ref_lat: float,
    ref_lon: float,
) -> tuple[float, float] | None:
    """Decode an even/odd pair of surface (LAT-CPR, LON-CPR) fields into (lat, lon),
    choosing among the 90-degree repeats by a reference position.

    Returns None if the frames straddle an NL boundary. Checking that they are
    close enough in time is the caller's job.
    """
    lat_e, lon_e = even[0] / CPR_SCALE, even[1] / CPR_SCALE
    lat_o, lon_o = odd[0] / CPR_SCALE, odd[1] / CPR_SCALE

    j = math.floor(59 * lat_e - 60 * lat_o + 0.5)
    north = (SURFACE_DLAT_EVEN * (j % 60 + lat_e), SURFACE_DLAT_ODD * (j % 59 + lat_o))
    south = (north[0] - 90, north[1] - 90)
    newer = 1 if odd_newer else 0
    lat_even, lat_odd = min((north, south), key=lambda pair: abs(ref_lat - pair[newer]))
    if NL(lat_even) != NL(lat_odd):
        return None  # straddles an NL boundary

    if odd_newer:
        lat, nl = lat_odd, NL(lat_odd)
        ni, frac = max(nl - 1, 1), lon_o
    else:
        lat, nl = lat_even, NL(lat_even)
        ni, frac = max(nl, 1), lon_e
    m = math.floor(lon_e * (nl - 1) - lon_o * nl + 0.5)
    base = (90 / ni) * (m % ni + frac)
    candidates = [(base + quadrant + 180) % 360 - 180 for quadrant in (0, 90, 180, 270)]
    lon = min(candidates, key=lambda c: abs((c - ref_lon + 180) % 360 - 180))
    return lat, lon
