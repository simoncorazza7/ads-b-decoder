"""Small geometry helpers for position tests."""

import math

EARTH_RADIUS_M = 6_371_008.8  # mean Earth radius; plenty for a 10 m check
METERS_PER_NM = 1852.0


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle (haversine) distance in meters. Handles the date line."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


def lon_diff_deg(a: float, b: float) -> float:
    """Signed difference a - b in degrees, wrapped into [-180, 180).

    +180 and -180 name the same meridian, so this is how longitudes are compared.
    """
    return (a - b + 180.0) % 360.0 - 180.0


def offset(lat: float, lon: float, north_nm: float, east_nm: float) -> tuple[float, float]:
    """A point roughly north_nm north and east_nm east of (lat, lon), lon wrapped."""
    new_lat = lat + north_nm / 60.0
    new_lon = lon + east_nm / (60.0 * math.cos(math.radians(lat)))
    return new_lat, (new_lon + 180.0) % 360.0 - 180.0
