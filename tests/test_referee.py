"""The referee (pyModeS 3) agrees with every expected value in tests/vectors.py.

This guards the ground truth itself. If a check here fails, do not edit the
vector to match; stop and work out which side is wrong (CLAUDE.md, rule 3).
"""

import pyModeS
import pytest
from pyModeS import util

from tests.vectors import (
    ALL_VECTORS,
    ANGLE_TOL_DEG,
    FIX_EVEN_NEWER,
    FIX_LOCAL_EVEN,
    FIX_ODD_NEWER,
    FRAMING_VECTORS,
    IDENT_KLM1023,
    LATLON_TOL_DEG,
    LOCAL_REF_DEG,
    POS_EVEN,
    POS_ODD,
    REFEREE_GS_TOL_KT,
    VEL_AIR,
    VEL_GROUND,
    CprFix,
    FramingVector,
    PositionVector,
    Vector,
)


def assert_fix(decoded: dict, expected: CprFix) -> None:
    assert decoded["latitude"] == pytest.approx(expected.lat_deg, abs=LATLON_TOL_DEG)
    assert decoded["longitude"] == pytest.approx(expected.lon_deg, abs=LATLON_TOL_DEG)


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_every_vector_is_crc_valid_df17(vec: Vector) -> None:
    d = pyModeS.decode(vec.msg_hex)
    assert d["crc_valid"] is True
    assert d["df"] == 17
    assert d["icao"] == vec.icao


def test_identification() -> None:
    d = pyModeS.decode(IDENT_KLM1023.msg_hex)
    assert d["typecode"] == IDENT_KLM1023.tc
    assert d["callsign"] == IDENT_KLM1023.callsign


@pytest.mark.parametrize("vec", [POS_EVEN, POS_ODD], ids=["even", "odd"])
def test_airborne_position_fields(vec: PositionVector) -> None:
    d = pyModeS.decode(vec.msg_hex)
    assert d["typecode"] == vec.tc
    assert d["cpr_format"] == vec.cpr_format
    assert d["cpr_lat"] == vec.lat_cpr
    assert d["cpr_lon"] == vec.lon_cpr
    assert d["altitude"] == vec.alt_baro_ft


@pytest.mark.parametrize(
    ("older", "newer", "expected"),
    [(POS_ODD, POS_EVEN, FIX_EVEN_NEWER), (POS_EVEN, POS_ODD, FIX_ODD_NEWER)],
    ids=["even-newer", "odd-newer"],
)
def test_global_cpr_pair(older: PositionVector, newer: PositionVector, expected: CprFix) -> None:
    decoded = pyModeS.decode([older.msg_hex, newer.msg_hex], timestamps=[0.0, 1.0])
    # pyModeS attaches the pair's position to both frames; the newest one is ours.
    assert_fix(decoded[-1], expected)


def test_local_cpr_decode() -> None:
    assert_fix(pyModeS.decode(POS_EVEN.msg_hex, reference=LOCAL_REF_DEG), FIX_LOCAL_EVEN)


def test_ground_velocity() -> None:
    d = pyModeS.decode(VEL_GROUND.msg_hex)
    assert d["typecode"] == 19
    assert d["subtype"] == VEL_GROUND.subtype
    assert d["groundspeed"] == pytest.approx(VEL_GROUND.gs_kt, abs=REFEREE_GS_TOL_KT)
    assert d["track"] == pytest.approx(VEL_GROUND.track_deg, abs=ANGLE_TOL_DEG)
    assert d["vertical_rate"] == VEL_GROUND.vrate_fpm
    assert d["vr_source"] == VEL_GROUND.vrate_source


def test_air_velocity() -> None:
    d = pyModeS.decode(VEL_AIR.msg_hex)
    assert d["typecode"] == 19
    assert d["subtype"] == VEL_AIR.subtype
    assert d["heading"] == pytest.approx(VEL_AIR.heading_deg, abs=ANGLE_TOL_DEG)
    assert d["airspeed"] == VEL_AIR.airspeed_kt
    assert d["airspeed_type"] == VEL_AIR.airspeed_type
    assert d["vertical_rate"] == VEL_AIR.vrate_fpm
    assert d["vr_source"] == VEL_AIR.vrate_source


@pytest.mark.parametrize("vec", FRAMING_VECTORS, ids=lambda v: v.msg_hex)
def test_framing_vector(vec: FramingVector) -> None:
    assert util.df(vec.msg_hex) == vec.df
    assert util.icao(vec.msg_hex) == vec.icao
    assert util.crc(vec.msg_hex) == vec.remainder
