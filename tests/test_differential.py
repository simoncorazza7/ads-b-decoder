"""Differential fuzzing: random ME fields through our decoders and pyModeS.

The encoder tests only exercise values our encoders produce. These feed every
supported type code arbitrary ME bits (reserved bits, unavailable fields and
invalid characters included) and compare every field both decoders report.
Known, deliberate differences are excluded by name, with the reason:

- TC 20-22 height: the referees disagree on its units, so we don't decode it.
- Reserved velocity subtypes: we return None, like dump1090-fa.
- TC 29 subtype 0: DO-260A's layout (ADS-B version 1), which pyModeS reads with
  the DO-260B layout; we leave it undecoded (decided 2026-10-10).
- TC 28 subtype 2 (an ACAS resolution advisory) and reserved TC 28/29/31
  subtypes: undecoded, so None.
"""

import pyModeS
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adsb.decode import decode_extended_squitter
from adsb.decode.ident import Identification
from adsb.decode.position import AirbornePosition
from adsb.decode.status import AircraftStatus, OperationalStatus, TargetState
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
    assert ours.tc == theirs["typecode"]
    assert ours.alt_baro_ft == theirs["altitude"]
    assert ours.nic_b == theirs["nic_b"]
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
    assert ours.nic_b == theirs["nic_b"]
    assert (ours.tc, int(ours.cpr_odd), ours.lat_cpr, ours.lon_cpr) == (
        theirs["typecode"],
        theirs["cpr_format"],
        theirs["cpr_lat"],
        theirs["cpr_lon"],
    )


def assert_same_vertical_rate(ours: GroundVelocity | AirVelocity, theirs: dict) -> None:
    assert (ours.vrate_fpm, ours.vrate_source) == (theirs["vertical_rate"], theirs["vr_source"])
    assert ours.nac_v == theirs["nac_v"]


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


# --- Status messages (stretch goal 3) -----------------------------------------------


@EXAMPLES
@given(st.integers(0, (1 << 48) - 1))
def test_aircraft_status(rest: int) -> None:
    ours, theirs = both_decode(28, (1 << 48) | rest)  # subtype 1 in ME bits 6-8
    assert isinstance(ours, AircraftStatus)
    assert (ours.emergency_state, ours.squawk) == (theirs["emergency_state"], theirs["squawk"])


@EXAMPLES
@given(st.integers(0, (1 << 49) - 1))
def test_target_state(rest: int) -> None:
    ours, theirs = both_decode(29, (1 << 49) | rest)  # subtype 1 in ME bits 6-7
    assert isinstance(ours, TargetState)
    assert ours.selected_alt_ft == theirs["selected_altitude"]
    assert (ours.selected_alt_source or "N/A") == theirs["selected_altitude_source"]
    assert ours.qnh_hpa == theirs["baro_pressure_setting"]
    assert ours.selected_heading_deg == theirs["selected_heading"]
    assert (ours.nac_p, ours.nic_baro, ours.sil) == (
        theirs["nac_p"],
        theirs["nic_baro"],
        theirs["sil"],
    )
    assert (ours.autopilot, ours.vnav, ours.alt_hold, ours.approach, ours.lnav) == (
        theirs["autopilot"],
        theirs["vnav_mode"],
        theirs["altitude_hold_mode"],
        theirs["approach_mode"],
        theirs["lnav_mode"],
    )
    assert ours.tcas_operational == theirs["tcas_operational"]


@EXAMPLES
@given(st.integers(0, 1), st.integers(0, (1 << 48) - 1))
def test_operational_status(subtype: int, rest: int) -> None:
    ours, theirs = both_decode(31, (subtype << 48) | rest)
    assert isinstance(ours, OperationalStatus)
    assert (ours.subtype, ours.version, ours.nic_supplement_a, ours.nac_p, ours.sil, ours.hrd) == (
        theirs["subtype"],
        theirs["version"],
        theirs["nic_supplement_a"],
        theirs["nac_p"],
        theirs["sil"],
        theirs["hrd"],
    )
    assert (ours.capability_class, ours.operational_mode) == (
        theirs["capability_class"],
        theirs["operational_mode"],
    )
    assert ours.nic_baro == theirs.get("nic_baro")
    assert ours.sil_supplement == theirs.get("sil_supplement")
    # pyModeS gives the capability and operational-mode codes raw; the fields in
    # them are where readsb reads them, in version 2 only (ME 25-26 and 9-10 say
    # the codes' format, which must be 0).
    cc, om, v2 = theirs["capability_class"], theirs["operational_mode"], theirs["version"] == 2
    assert ours.sda == ((om >> 8) & 0b11 if v2 and om >> 14 == 0 else None)
    surface_v2 = v2 and subtype == 1 and cc >> 14 == 0
    assert ours.nac_v == ((cc >> 5) & 0b111 if surface_v2 else None)
    assert ours.nic_supplement_c == ((cc >> 4) & 1 if surface_v2 else None)


@EXAMPLES
@given(
    st.sampled_from(
        [(28, s, 48) for s in (0, 2, 3, 4, 5, 6, 7)]
        + [(29, s, 49) for s in (0, 2, 3)]
        + [(31, s, 48) for s in (2, 3, 4, 5, 6, 7)]
    ),
    LOW_51_BITS,
)
def test_undecoded_status_subtypes(case: tuple[int, int, int], rest: int) -> None:
    tc, subtype, shift = case
    ours, _ = both_decode(tc, (subtype << shift) | (rest & ((1 << shift) - 1)))
    assert ours is None
