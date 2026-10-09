"""Differential fuzzing: random ME fields through our decoders and pyModeS.

The encoder tests only exercise values our encoders produce. These feed every
supported type code arbitrary ME bits (reserved bits, unavailable fields and
invalid characters included) and compare every field both decoders report.
Known, deliberate differences are excluded by name, with the reason:

- Gillham altitude (Q = 0): stretch goal 1; a strict xfail in test_altitude.py.
- TC 20-22 height: the referees disagree on its units, so we don't decode it.
- Reserved velocity subtypes: we return None, like dump1090-fa.
"""

import pyModeS
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from adsb.bits import me_bits
from adsb.decode import decode_extended_squitter
from adsb.decode.altitude import Q_BIT
from adsb.decode.ident import Identification
from adsb.decode.position import AirbornePosition
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.encode import encode_extended_squitter
from adsb.message import check_message, to_hex
from tests.vectors import ANGLE_TOL_DEG, REFEREE_GS_TOL_KT

EXAMPLES = settings(max_examples=1000, deadline=None)
LOW_51_BITS = st.integers(0, (1 << 51) - 1)  # everything in the ME after the TC


def both_decode(tc: int, rest: int):
    """Return (our decoded payload, pyModeS's dict) for a DF17 with this ME."""
    msg = encode_extended_squitter(0xABCDEF, (tc << 51) | rest)
    message = check_message(msg, 112, frozenset())
    assert message is not None
    return decode_extended_squitter(message), pyModeS.decode(to_hex(msg, 112))


@EXAMPLES
@given(st.integers(1, 4), LOW_51_BITS)
def test_identification(tc: int, rest: int) -> None:
    ours, theirs = both_decode(tc, rest)
    assert isinstance(ours, Identification)
    assert (ours.tc, ours.category, ours.callsign) == (
        theirs["typecode"],
        theirs["category"],
        theirs["callsign"],
    )


@EXAMPLES
@given(st.integers(9, 18), LOW_51_BITS)
def test_barometric_position(tc: int, rest: int) -> None:
    ours, theirs = both_decode(tc, rest)
    assert isinstance(ours, AirbornePosition)
    altitude_field = me_bits(encode_extended_squitter(0, (tc << 51) | rest), 9, 20)
    assume(altitude_field == 0 or altitude_field & Q_BIT)  # Gillham: stretch goal 1
    assert ours.tc == theirs["typecode"]
    assert ours.alt_baro_ft == theirs["altitude"]
    assert (int(ours.cpr_odd), ours.lat_cpr, ours.lon_cpr) == (
        theirs["cpr_format"],
        theirs["cpr_lat"],
        theirs["cpr_lon"],
    )


@EXAMPLES
@given(st.integers(20, 22), LOW_51_BITS)
def test_gnss_position_cpr_fields(tc: int, rest: int) -> None:
    ours, theirs = both_decode(tc, rest)
    assert isinstance(ours, AirbornePosition)
    assert ours.alt_baro_ft is None  # GNSS height: referees disagree on units
    assert (ours.tc, int(ours.cpr_odd), ours.lat_cpr, ours.lon_cpr) == (
        theirs["typecode"],
        theirs["cpr_format"],
        theirs["cpr_lat"],
        theirs["cpr_lon"],
    )


def assert_same_vertical_rate(ours: GroundVelocity | AirVelocity, theirs: dict) -> None:
    assert (ours.vrate_fpm, ours.vrate_source) == (theirs["vertical_rate"], theirs["vr_source"])


@EXAMPLES
@given(st.sampled_from([1, 2]), st.integers(0, (1 << 48) - 1))
def test_ground_velocity(subtype: int, rest: int) -> None:
    ours, theirs = both_decode(19, (subtype << 48) | rest)
    assert isinstance(ours, GroundVelocity)
    assert theirs["subtype"] == subtype
    assert_same_vertical_rate(ours, theirs)
    if ours.gs_kt is None:
        assert theirs["groundspeed"] is None and theirs["track"] is None
    else:
        assert theirs["groundspeed"] == pytest.approx(ours.gs_kt, abs=REFEREE_GS_TOL_KT)
        assert theirs["track"] == pytest.approx(ours.track_deg, abs=ANGLE_TOL_DEG)


@EXAMPLES
@given(st.sampled_from([3, 4]), st.integers(0, (1 << 48) - 1))
def test_air_velocity(subtype: int, rest: int) -> None:
    ours, theirs = both_decode(19, (subtype << 48) | rest)
    assert isinstance(ours, AirVelocity)
    assert theirs["subtype"] == subtype
    assert_same_vertical_rate(ours, theirs)
    assert (ours.airspeed_kt, ours.airspeed_type) == (theirs["airspeed"], theirs["airspeed_type"])
    if ours.heading_deg is None:
        assert theirs["heading"] is None
    else:
        assert theirs["heading"] == pytest.approx(ours.heading_deg, abs=ANGLE_TOL_DEG)
