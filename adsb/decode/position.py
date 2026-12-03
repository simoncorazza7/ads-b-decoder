"""Airborne position (TC 9-18 and 20-22) and CPR position decoding.

Reference: The 1090MHz Riddle, "Airborne position"
(https://mode-s.org/1090mhz/content/ads-b/3-airborne-position.html).
The referee implementation is pyModeS's position/_cpr.py.

ME bits:

    1-5    type code: 9-18 barometric altitude, 20-22 GNSS height
    6-7    surveillance status
    8      NIC-B, NIC supplement B (a single-antenna flag before version 2;
           see decode/integrity.py)
    9-20   altitude (see decode/altitude.py)
    21     T: time synchronised to UTC
    22     F: CPR format, 0 even, 1 odd
    23-39  LAT-CPR
    40-56  LON-CPR

GNSS height (TC 20-22). These carry the height from satellite navigation (above
the WGS-84 ellipsoid) in place of the barometric altitude. Here the references
disagree about its encoding. pyModeS, and the Riddle by the same author, read
the 12 bits as a whole number of metres; dump1090-fa and readsb read them with
the barometric altitude code (decodeAC12Field: 25 ft steps, or Gillham code
when Q = 0). This decoder follows dump1090-fa and readsb, an exception to
pyModeS being the field referee, decided on 2026-12-03 and recorded in
CLAUDE.md: as metres, 12 bits can't exceed 4,095 m (13,435 ft), well below the
height an airliner cruises at.

Compact Position Reporting (CPR)
--------------------------------
Seventeen bits can't say where on Earth an aircraft is to within a few meters:
spread over 360 degrees, one step would be about 300 m. So CPR doesn't send the
latitude itself. It cuts the globe into latitude zones and sends only how far
through its current zone the aircraft is, as a 17-bit fraction (field / 2**17).
That gives about 5 m resolution, but on its own it says nothing about *which*
zone the aircraft is in.

Two zone sizes, read like a vernier. Even frames use 60 zones of 6 degrees; odd
frames use 59 zones of 360/59 degrees. A real latitude produces a particular
pair of fractions (lat_e, lat_o), and because the zone sizes differ, only one
zone index j around the full circle is consistent with both:

    j = floor(59 * lat_e - 60 * lat_o + 0.5)

Either frame's latitude follows from j. Results of 270 degrees or more are
southern latitudes (subtract 360). A result between 90 and 270 degrees is
impossible, so the pair is rejected.

Longitude zones and NL. Meridians converge towards the poles, so a fixed number
of longitude zones would make them tiny there. Instead the number of longitude
zones depends on latitude: NL(lat) is 59 at the equator and falls to 1 beyond
87 degrees. Even frames use NL zones and odd frames NL - 1, and the same vernier
trick gives the longitude zone index m. If the two frames' latitudes have
different NL (the aircraft crossed an NL boundary between them), their
longitude zones don't line up, so the pair is discarded and the next one tried.

Global vs local. A global decode needs one even and one odd frame close together
in time (at most 10 s apart, which the tracker enforces) and works anywhere on
Earth. A local decode needs only one frame plus a reference position within half
a zone (about 180 NM), such as the receiver or the aircraft's last fix: it
picks the zone index that puts the aircraft nearest the reference.

`mod` is floor modulo (Python's %), never C's fmod; they differ for negative
coordinates.

Longitudes come back in [-180, 180). pyModeS can return +180 for the same
meridian (it only wraps values above 180) and doesn't wrap local decodes, so
the tests compare longitudes modulo 360.
"""

import math
from dataclasses import dataclass

from adsb.bits import me_bits
from adsb.decode.altitude import decode_ac12

BARO_TCS = range(9, 19)
GNSS_TCS = range(20, 23)

NZ = 15  # latitude zones per quadrant, so 4 * NZ = 60 even zones
CPR_SCALE = 1 << 17  # a CPR field / CPR_SCALE is the fraction through the zone
DLAT_EVEN = 360 / 60
DLAT_ODD = 360 / 59


@dataclass(frozen=True)
class AirbornePosition:
    tc: int
    alt_baro_ft: int | None  # None if unavailable, an invalid code, or TC 20-22
    cpr_odd: bool
    lat_cpr: int
    lon_cpr: int
    alt_geom_ft: int | None = None  # TC 20-22's GNSS height, read as dump1090-fa reads it
    nic_b: int = 0

    @property
    def cpr(self) -> tuple[int, int]:
        """(LAT-CPR, LON-CPR), the form cpr_global() takes."""
        return self.lat_cpr, self.lon_cpr


def decode_airborne_position(msg: int) -> AirbornePosition:
    """Decode the fields of a 112-bit DF17/18 airborne position message.

    The altitude field is barometric altitude for TC 9-18 and GNSS height for
    TC 20-22, both read with the altitude code (see GNSS height above).
    """
    tc = me_bits(msg, 1, 5)
    if tc not in BARO_TCS and tc not in GNSS_TCS:
        raise ValueError(f"TC {tc} is not an airborne position message")
    altitude_ft = decode_ac12(me_bits(msg, 9, 20))
    gnss = tc in GNSS_TCS
    return AirbornePosition(
        tc=tc,
        alt_baro_ft=None if gnss else altitude_ft,
        cpr_odd=bool(me_bits(msg, 22, 22)),
        lat_cpr=me_bits(msg, 23, 39),
        lon_cpr=me_bits(msg, 40, 56),
        alt_geom_ft=altitude_ft if gnss else None,
        nic_b=me_bits(msg, 8, 8),
    )


def NL(lat: float) -> int:
    """Return the number of longitude zones at latitude `lat` (degrees).

        NL = floor(2 pi / acos(1 - (1 - cos(pi / (2 NZ))) / cos(pi |lat| / 180)**2))

    with NL(0) = 59, NL(+-87) = 2 and NL = 1 beyond 87 degrees.

    pyModeS looks NL up in a table of the 58 latitudes where it steps down
    instead of evaluating the formula. Computed from the formula on Windows, 4 of
    those boundaries land 1-3 ulps (at most 4e-14 degrees, about 5 nm on the
    ground) away from pyModeS's values, because math libraries round cos and
    acos differently. So NL here and in pyModeS can differ inside those slivers.
    No CPR decode or encode ever produces a latitude there: test_position.py
    checks every latitude CPR can compute near every boundary.
    """
    abs_lat = abs(lat)
    if abs_lat == 0:
        return 59
    if abs_lat == 87:
        return 2
    if abs_lat > 87:
        return 1
    a = 1 - math.cos(math.pi / (2 * NZ))
    cos_sq = math.cos(math.pi * abs_lat / 180) ** 2
    return math.floor(2 * math.pi / math.acos(1 - a / cos_sq))


def cpr_global(
    even: tuple[int, int], odd: tuple[int, int], *, odd_newer: bool
) -> tuple[float, float] | None:
    """Decode an even/odd pair of (LAT-CPR, LON-CPR) fields into (lat, lon).

    The newer frame decides which latitude is reported. Returns None if the
    frames straddle an NL boundary or the latitude is impossible. Checking that
    the frames are close enough in time is the caller's job.
    """
    lat_e, lon_e = even[0] / CPR_SCALE, even[1] / CPR_SCALE
    lat_o, lon_o = odd[0] / CPR_SCALE, odd[1] / CPR_SCALE

    j = math.floor(59 * lat_e - 60 * lat_o + 0.5)
    lat_even = DLAT_EVEN * (j % 60 + lat_e)
    lat_odd = DLAT_ODD * (j % 59 + lat_o)
    if lat_even >= 270:
        lat_even -= 360
    if lat_odd >= 270:
        lat_odd -= 360

    if NL(lat_even) != NL(lat_odd):
        return None  # straddles an NL boundary

    if odd_newer:
        lat, nl = lat_odd, NL(lat_odd)
        ni, frac = max(nl - 1, 1), lon_o
    else:
        lat, nl = lat_even, NL(lat_even)
        ni, frac = max(nl, 1), lon_e
    if abs(lat) > 90:
        return None  # a latitude between 90 and 270 degrees: corrupt pair

    m = math.floor(lon_e * (nl - 1) - lon_o * nl + 0.5)
    lon = (360 / ni) * (m % ni + frac)
    if lon >= 180:
        lon -= 360
    return lat, lon


def cpr_local(
    lat_cpr: int,
    lon_cpr: int,
    *,
    odd: bool,
    ref_lat: float,
    ref_lon: float,
    surface: bool = False,
) -> tuple[float, float]:
    """Decode one frame against a reference position within about 180 NM, or
    with surface=True a surface frame against one within 45 NM: surface zones
    span 90 degrees rather than 360 (decode/surface.py).

    The zone index is the one that puts the aircraft nearest the reference:

        j = floor(ref_lat / dlat - lat_cpr + 0.5)

    The Riddle and CLAUDE.md split this into floor(ref / d) + floor((ref mod d)
    / d - cpr + 0.5), which is equal on paper but not in floating point:
    `ref mod d` is exact while `ref / d` is rounded, so at a zone edge they can
    disagree by one and count the same zone twice, putting the aircraft a whole
    zone (hundreds of km) away. A single floor, as pyModeS uses, can't. Hypothesis
    found this at lon 179.99999999999997.
    """
    i = int(odd)
    lat_c, lon_c = lat_cpr / CPR_SCALE, lon_cpr / CPR_SCALE
    span = 90 if surface else 360

    dlat = span / (60 - i)
    j = math.floor(ref_lat / dlat - lat_c + 0.5)
    lat = dlat * (j + lat_c)

    dlon = span / max(NL(lat) - i, 1)
    m = math.floor(ref_lon / dlon - lon_c + 0.5)
    lon = dlon * (m + lon_c)
    return lat, (lon + 180) % 360 - 180
