"""The World Magnetic Model: the Earth's magnetic field, for magnetic declination.

Reference: Chulliat et al., The US/UK World Magnetic Model for 2025-2030:
Technical Report, NOAA NCEI (https://doi.org/10.25923/prbc-s316), section 1.2
and its equations, which this follows; the coefficients are in adsb/data/WMM.COF
(see adsb/data/README.md for their source).

Why it's here
-------------
Comm-B BDS 6,0 reports an aircraft's magnetic heading, but a wind needs its true
heading: true = magnetic + declination, the angle between magnetic and true
north there. Declination varies a lot from place to place (from about 0 to
over 20 degrees across Europe and North America) and slowly over the years, and
at 450 kt a degree of error is about 8 kt of wind. So it comes from the model
NOAA and the British Geological Survey publish for navigation, as readsb does.

How the model works
-------------------
Above the Earth's surface the main field has a potential V, which the model
writes as a sum of spherical harmonics up to degree 12:

    V = a sum_n (a/r)^(n+1) sum_m (g_nm cos(m lon) + h_nm sin(m lon)) P_nm(sin lat')

where a = 6371.2 km, r is the distance from the Earth's centre, lat' is
geocentric latitude, and P_nm are Schmidt semi-normalised associated Legendre
functions. The Gauss coefficients g_nm and h_nm change linearly with time:
g(t) = g + (t - epoch) g_dot.

The field is B = -grad V. Its north (X), east (Y) and down (Z) components, in
spherical coordinates with colatitude theta = 90 - lat':

    X' =  sum_n (a/r)^(n+2) sum_m (g cos m lon + h sin m lon) dP_nm/dtheta
    Y' =  sum_n (a/r)^(n+2) sum_m m (g sin m lon - h cos m lon) P_nm / sin theta
    Z' = -sum_n (n+1) (a/r)^(n+2) sum_m (g cos m lon + h sin m lon) P_nm

GPS latitude is geodetic (measured from the WGS 84 ellipsoid's normal), not
geocentric, so positions are converted first, and X and Z rotated back by the
difference between the two latitudes afterwards. Then

    declination D = atan2(Y, X),   inclination I = atan2(Z, H),   H = hypot(X, Y)

The Legendre functions come from the standard recurrences for the Schmidt
normalisation, P_nn from P_(n-1)(n-1) and P_nm from the two below it, with
their derivatives alongside.

At the geographic poles Y' is 0/0 (east isn't defined there), so latitudes are
kept a hair inside +-90 degrees. The model is valid from 2025.0 to 2030.0.
"""

import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

COEFFICIENTS = Path(__file__).resolve().parent / "data" / "WMM.COF"

REFERENCE_RADIUS_KM = 6371.2  # the model's a
WGS84_A_KM = 6378.137  # the ellipsoid's equatorial radius
WGS84_F = 1 / 298.257223563  # its flattening
WGS84_E2 = WGS84_F * (2 - WGS84_F)  # eccentricity squared
POLE_MARGIN_DEG = 1e-7


@dataclass(frozen=True)
class MagneticField:
    """The field at a place, in nT: north, east and down."""

    x_nt: float
    y_nt: float
    z_nt: float

    @property
    def h_nt(self) -> float:
        return math.hypot(self.x_nt, self.y_nt)

    @property
    def f_nt(self) -> float:
        return math.hypot(self.x_nt, self.y_nt, self.z_nt)

    @property
    def declination_deg(self) -> float:
        """Magnetic north's angle east of true north."""
        return math.degrees(math.atan2(self.y_nt, self.x_nt))

    @property
    def inclination_deg(self) -> float:
        return math.degrees(math.atan2(self.z_nt, self.h_nt))


def decimal_year(when: date | datetime) -> float:
    """A date as a decimal year, the time the model takes (2025.5 is mid-2025)."""
    start = date(when.year, 1, 1)
    days_in_year = (date(when.year + 1, 1, 1) - start).days
    day = (when.date() if isinstance(when, datetime) else when) - start
    seconds = 0.0
    if isinstance(when, datetime):
        seconds = when.hour * 3600 + when.minute * 60 + when.second + when.microsecond / 1e6
    return when.year + (day.days + seconds / 86400) / days_in_year


class WorldMagneticModel:
    def __init__(self, name: str, epoch: float, coefficients: dict) -> None:
        """coefficients[(n, m)] = (g, h, g_dot, h_dot), in nT and nT per year."""
        self.name, self.epoch, self.coefficients = name, epoch, coefficients
        self.max_degree = max(n for n, _ in coefficients)

    @classmethod
    def load(cls, path: Path = COEFFICIENTS) -> "WorldMagneticModel":
        """Read a WMM.COF file: a header (epoch, name, date), one line per (n, m),
        and two lines of 9s to end it."""
        lines = path.read_text(encoding="ascii").splitlines()
        epoch, name = lines[0].split()[:2]
        coefficients = {}
        for line in lines[1:]:
            if line.startswith("9999"):
                break
            n, m, g, h, g_dot, h_dot = line.split()
            coefficients[(int(n), int(m))] = (float(g), float(h), float(g_dot), float(h_dot))
        return cls(name, float(epoch), coefficients)

    def field(
        self, lat_deg: float, lon_deg: float, *, height_km: float, year: float
    ) -> MagneticField:
        """The main field at a geodetic position, `height_km` above the WGS 84 ellipsoid."""
        lat_deg = max(-90 + POLE_MARGIN_DEG, min(90 - POLE_MARGIN_DEG, lat_deg))
        lat, lon = math.radians(lat_deg), math.radians(lon_deg)

        # Geodetic to geocentric: distance r from the centre and latitude lat_c.
        rc = WGS84_A_KM / math.sqrt(1 - WGS84_E2 * math.sin(lat) ** 2)
        p = (rc + height_km) * math.cos(lat)
        z = (rc * (1 - WGS84_E2) + height_km) * math.sin(lat)
        r = math.hypot(p, z)
        lat_c = math.asin(z / r)
        cos_theta, sin_theta = math.sin(lat_c), math.cos(lat_c)  # theta: geocentric colatitude

        legendre, derivative = _schmidt_legendre(self.max_degree, cos_theta, sin_theta)
        dt = year - self.epoch
        north = east = down = 0.0
        for (n, m), (g, h, g_dot, h_dot) in self.coefficients.items():
            g, h = g + dt * g_dot, h + dt * h_dot
            scale = (REFERENCE_RADIUS_KM / r) ** (n + 2)
            cos_ml, sin_ml = math.cos(m * lon), math.sin(m * lon)
            north += scale * (g * cos_ml + h * sin_ml) * derivative[n][m]
            east += scale * m * (g * sin_ml - h * cos_ml) * legendre[n][m] / sin_theta
            down -= scale * (n + 1) * (g * cos_ml + h * sin_ml) * legendre[n][m]

        # Back from geocentric to geodetic axes: rotate by the latitude difference.
        psi = lat_c - lat
        return MagneticField(
            x_nt=north * math.cos(psi) - down * math.sin(psi),
            y_nt=east,
            z_nt=north * math.sin(psi) + down * math.cos(psi),
        )

    def declination_deg(
        self, lat_deg: float, lon_deg: float, *, height_km: float = 0.0, year: float
    ) -> float:
        """Degrees east of true north that a compass points, there and then."""
        return self.field(lat_deg, lon_deg, height_km=height_km, year=year).declination_deg


def _schmidt_legendre(
    max_degree: int, cos_theta: float, sin_theta: float
) -> tuple[list[list[float]], list[list[float]]]:
    """P_nm(cos theta) and dP_nm/dtheta, Schmidt semi-normalised, for n up to max_degree.

    P_00 = 1;  P_11 = sin theta;  P_nn = sqrt((2n - 1)/(2n)) sin theta P_(n-1)(n-1)
    P_nm = ((2n - 1) cos theta P_(n-1)m - sqrt((n-1)^2 - m^2) P_(n-2)m) / sqrt(n^2 - m^2)
    and the same with each side differentiated with respect to theta.
    """
    size = max_degree + 1
    p = [[0.0] * size for _ in range(size)]
    dp = [[0.0] * size for _ in range(size)]
    p[0][0] = 1.0
    for n in range(1, size):
        if n == 1:
            p[1][1], dp[1][1] = sin_theta, cos_theta
        else:
            k = math.sqrt((2 * n - 1) / (2 * n))
            p[n][n] = k * sin_theta * p[n - 1][n - 1]
            dp[n][n] = k * (cos_theta * p[n - 1][n - 1] + sin_theta * dp[n - 1][n - 1])
        for m in range(n):
            below = math.sqrt((n - 1) ** 2 - m**2) if n - 1 >= m else 0.0
            p_two = p[n - 2][m] if n >= 2 else 0.0
            dp_two = dp[n - 2][m] if n >= 2 else 0.0
            denominator = math.sqrt(n**2 - m**2)
            p[n][m] = ((2 * n - 1) * cos_theta * p[n - 1][m] - below * p_two) / denominator
            dp[n][m] = (
                (2 * n - 1) * (cos_theta * dp[n - 1][m] - sin_theta * p[n - 1][m]) - below * dp_two
            ) / denominator
    return p, dp
