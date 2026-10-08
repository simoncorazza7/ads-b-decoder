"""Ground-truth test vectors from CLAUDE.md, verified against pyModeS 3.6.

Hex strings are kept exactly as published, because they are I/O-boundary data.
Expected fields use our unit-suffixed names, so M1 and M2 tests can compare
our decoders against them directly. test_referee.py re-checks every value
against the installed pyModeS, so a typo here fails loudly.

Never edit an expected value or tolerance to get a pass (CLAUDE.md, rule 3).
"""

from dataclasses import dataclass

# Tolerances: half a unit in the last decimal place the table publishes.
LATLON_TOL_DEG = 0.5e-7
ANGLE_TOL_DEG = 0.5e-3
GS_TOL_KT = 0.5e-2
# pyModeS reports groundspeed as an integer, so the referee is compared within 1 kt.
REFEREE_GS_TOL_KT = 1.0


@dataclass(frozen=True)
class IdentVector:
    """Aircraft identification, TC 1-4."""

    msg_hex: str
    icao: str
    tc: int
    callsign: str


@dataclass(frozen=True)
class PositionVector:
    """Airborne position with barometric altitude, TC 9-18."""

    msg_hex: str
    icao: str
    tc: int
    cpr_format: int  # F bit: 0 even, 1 odd
    lat_cpr: int
    lon_cpr: int
    alt_baro_ft: int


@dataclass(frozen=True)
class CprFix:
    """An expected CPR-decoded position, to the 7 decimals published."""

    lat_deg: float
    lon_deg: float


@dataclass(frozen=True)
class GroundVelocityVector:
    """Airborne velocity, TC 19 subtypes 1-2 (ground speed)."""

    msg_hex: str
    icao: str
    subtype: int
    v_e_kt: int  # east positive
    v_n_kt: int  # north positive
    gs_kt: float
    track_deg: float
    vrate_fpm: int
    vrate_source: str  # "GNSS" or "BARO"


@dataclass(frozen=True)
class AirVelocityVector:
    """Airborne velocity, TC 19 subtypes 3-4 (airspeed and magnetic heading)."""

    msg_hex: str
    icao: str
    subtype: int
    heading_deg: float
    airspeed_kt: int
    airspeed_type: str  # "IAS" or "TAS"
    vrate_fpm: int
    vrate_source: str  # "GNSS" or "BARO"


IDENT_KLM1023 = IdentVector(
    msg_hex="8D4840D6202CC371C32CE0576098",
    icao="4840D6",
    tc=4,
    callsign="KLM1023",
)

POS_EVEN = PositionVector(
    msg_hex="8D40621D58C382D690C8AC2863A7",
    icao="40621D",
    tc=11,
    cpr_format=0,
    lat_cpr=93000,
    lon_cpr=51372,
    alt_baro_ft=38000,
)

POS_ODD = PositionVector(
    msg_hex="8D40621D58C386435CC412692AD6",
    icao="40621D",
    tc=11,
    cpr_format=1,
    lat_cpr=74158,
    lon_cpr=50194,
    alt_baro_ft=38000,
)

# Global decode of the POS_EVEN / POS_ODD pair, depending on which frame is newer.
FIX_EVEN_NEWER = CprFix(lat_deg=52.2572021, lon_deg=3.9193726)
FIX_ODD_NEWER = CprFix(lat_deg=52.2657802, lon_deg=3.9389125)

# Local decode of POS_EVEN alone against this reference position.
LOCAL_REF_DEG = (52.258, 3.918)
FIX_LOCAL_EVEN = CprFix(lat_deg=52.2572021, lon_deg=3.9193726)

VEL_GROUND = GroundVelocityVector(
    msg_hex="8D485020994409940838175B284F",
    icao="485020",
    subtype=1,
    v_e_kt=-8,
    v_n_kt=-159,
    gs_kt=159.20,
    track_deg=182.880,
    vrate_fpm=-832,
    vrate_source="GNSS",
)

VEL_AIR = AirVelocityVector(
    msg_hex="8DA05F219B06B6AF189400CBC33F",
    icao="A05F21",
    subtype=3,
    heading_deg=243.984,
    airspeed_kt=375,
    airspeed_type="TAS",
    vrate_fpm=-2304,
    vrate_source="BARO",
)

Vector = IdentVector | PositionVector | GroundVelocityVector | AirVelocityVector

# Every vector message. All are DF17 with CRC remainder 0.
ALL_VECTORS: tuple[Vector, ...] = (IDENT_KLM1023, POS_EVEN, POS_ODD, VEL_GROUND, VEL_AIR)
