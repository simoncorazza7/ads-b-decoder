"""Aircraft status (TC 28), target state and status (TC 29) and operational status
(TC 31): stretch goal 3. Random messages against pyModeS are in test_differential.py."""

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import put_me_bits
from adsb.decode import decode_extended_squitter
from adsb.decode.status import (
    EMERGENCY_NAMES,
    AircraftStatus,
    OperationalStatus,
    TargetState,
    decode_aircraft_status,
    decode_operational_status,
    decode_target_state,
)
from adsb.encode import encode_extended_squitter
from adsb.encode.status import aircraft_status_me, operational_status_me, target_state_me
from adsb.encode.surveillance import encode_id13
from adsb.message import check_message, to_hex

ICAO = 0x4840D6


def message(me: int) -> int:
    return encode_extended_squitter(ICAO, me)


def decoded(me: int):
    return decode_extended_squitter(check_message(message(me), 112, frozenset()))


def referee(me: int) -> dict:
    return pyModeS.decode(to_hex(message(me), 112))


# --- TC 28: aircraft status ---------------------------------------------------------


def test_a_general_emergency_squawking_7700() -> None:
    # TC 28, subtype 1, emergency state 1, identity code for 7700 in ME bits 12-24.
    me = (
        put_me_bits(28, 1, 5)
        | put_me_bits(1, 6, 8)
        | put_me_bits(1, 9, 11)
        | put_me_bits(encode_id13("7700"), 12, 24)
    )
    status = decoded(me)
    assert status == AircraftStatus(emergency_state=1, squawk="7700")
    assert EMERGENCY_NAMES[status.emergency_state] == "general"


def test_emergency_names_are_readsbs() -> None:
    assert EMERGENCY_NAMES == (
        "none",
        "general",
        "lifeguard",
        "minfuel",
        "nordo",
        "unlawful",
        "downed",
        "reserved",
    )


@pytest.mark.parametrize("subtype", [0, 2, 3, 7])
def test_only_aircraft_status_subtype_1_is_decoded(subtype: int) -> None:
    # 0: no information; 2: an ACAS resolution advisory (not decoded); 3-7 reserved.
    assert (
        decode_aircraft_status(message(put_me_bits(28, 1, 5) | put_me_bits(subtype, 6, 8))) is None
    )


@given(st.integers(0, 7), st.integers(0, 8**4 - 1))
def test_aircraft_status_round_trip(state: int, squawk_n: int) -> None:
    squawk = f"{squawk_n:04o}"
    me = aircraft_status_me(state, squawk)
    assert decoded(me) == AircraftStatus(state, squawk)
    theirs = referee(me)
    assert (theirs["emergency_state"], theirs["squawk"]) == (state, squawk)


# --- TC 29: target state and status ------------------------------------------------


def test_a_36000_ft_mcp_selection() -> None:
    me = (
        put_me_bits(29, 1, 5)
        | put_me_bits(1, 6, 7)  # subtype 1: DO-260B
        | put_me_bits(36_000 // 32 + 1, 10, 20)  # MCP/FCU (bit 9 = 0)
        | put_me_bits(267, 21, 29)  # QNH 800 + 266 x 0.8 = 1012.8 hPa
        | put_me_bits(1, 30, 30)
        | put_me_bits(128, 31, 39)  # heading 128 x 360/512 = 90 degrees
        | put_me_bits(0b11, 47, 48)  # bit 47: mode status valid; bit 48: autopilot engaged
        | put_me_bits(1, 53, 53)  # TCAS operational
    )
    state = decoded(me)
    assert isinstance(state, TargetState)
    assert (state.selected_alt_ft, state.selected_alt_source) == (36_000, "MCP/FCU")
    assert state.qnh_hpa == pytest.approx(1012.8)
    assert state.selected_heading_deg == 90.0
    assert (state.autopilot, state.vnav, state.alt_hold, state.approach, state.lnav) == (
        True,
        False,
        False,
        False,
        False,
    )
    assert state.tcas_operational


def test_mode_flags_need_the_mode_status_bit() -> None:
    me = put_me_bits(29, 1, 5) | put_me_bits(1, 6, 7) | put_me_bits(0b11111, 48, 52)
    state = decoded(me)
    assert (state.autopilot, state.vnav, state.alt_hold, state.approach, state.lnav) == (None,) * 5


@pytest.mark.parametrize("subtype", [0, 2, 3])
def test_only_the_do_260b_target_state_is_decoded(subtype: int) -> None:
    # Subtype 0 is DO-260A's different layout (ADS-B version 1); 2 and 3 are reserved.
    me = put_me_bits(29, 1, 5) | put_me_bits(subtype, 6, 7) | put_me_bits(100, 10, 20)
    assert decode_target_state(message(me)) is None


@st.composite
def target_states(draw: st.DrawFn) -> TargetState:
    """Any TargetState the message can carry, built from the fields' raw steps."""
    selected = draw(st.one_of(st.none(), st.integers(0, 2046)))  # (raw - 1) x 32 ft
    qnh = draw(st.one_of(st.none(), st.integers(0, 510)))  # 800 + (raw - 1) x 0.8 hPa
    heading = draw(st.one_of(st.none(), st.integers(0, 511)))  # raw x 360/512 degrees
    modes_valid = draw(st.booleans())  # the mode status bit: all five flags, or none

    def flag() -> bool | None:
        return draw(st.booleans()) if modes_valid else None

    return TargetState(
        selected_alt_ft=None if selected is None else 32 * selected,
        selected_alt_source=None if selected is None else draw(st.sampled_from(["MCP/FCU", "FMS"])),
        qnh_hpa=None if qnh is None else 800 + qnh * 0.8,
        selected_heading_deg=None if heading is None else heading * 360 / 512,
        nac_p=draw(st.integers(0, 15)),
        nic_baro=draw(st.integers(0, 1)),
        sil=draw(st.integers(0, 3)),
        autopilot=flag(),
        vnav=flag(),
        alt_hold=flag(),
        approach=flag(),
        lnav=flag(),
        tcas_operational=draw(st.booleans()),
    )


@given(target_states())
def test_target_state_round_trip(state: TargetState) -> None:
    me = target_state_me(state)
    assert decoded(me) == state
    theirs = referee(me)
    assert theirs["selected_altitude"] == state.selected_alt_ft
    assert theirs["baro_pressure_setting"] == state.qnh_hpa
    assert theirs["selected_heading"] == state.selected_heading_deg
    assert theirs["autopilot"] == state.autopilot
    assert theirs["tcas_operational"] == state.tcas_operational


# --- TC 31: operational status ------------------------------------------------------


def test_version_2_airborne_status() -> None:
    me = operational_status_me(
        OperationalStatus(
            subtype=0,
            version=2,
            nic_supplement_a=1,
            nac_p=9,
            sil=3,
            hrd=0,
            nic_baro=1,
            sil_supplement=0,
            capability_class=0x1234,
            operational_mode=0x0042,
        )
    )
    status = decoded(me)
    assert isinstance(status, OperationalStatus)
    assert (status.version, status.nac_p, status.sil, status.nic_baro) == (2, 9, 3, 1)
    assert (status.capability_class, status.operational_mode) == (0x1234, 0x0042)


def test_fields_only_some_versions_define() -> None:
    # NIC-baro: airborne (subtype 0) and version 1 or 2; SIL supplement: version 2.
    v0 = (
        put_me_bits(31, 1, 5)
        | put_me_bits(0, 41, 43)
        | put_me_bits(1, 53, 53)
        | put_me_bits(1, 55, 55)
    )
    status = decoded(v0)
    assert (status.version, status.nic_baro, status.sil_supplement) == (0, None, None)
    surface_v2 = (
        put_me_bits(31, 1, 5)
        | put_me_bits(1, 6, 8)
        | put_me_bits(2, 41, 43)
        | put_me_bits(1, 53, 53)
    )
    status = decoded(surface_v2)
    assert (status.subtype, status.nic_baro, status.sil_supplement) == (1, None, 0)


@pytest.mark.parametrize("subtype", [2, 3, 7])
def test_reserved_operational_status_subtypes_are_not_decoded(subtype: int) -> None:
    assert (
        decode_operational_status(message(put_me_bits(31, 1, 5) | put_me_bits(subtype, 6, 8)))
        is None
    )


@given(
    st.integers(0, 1),
    st.integers(0, 7),
    st.integers(0, 1),
    st.integers(0, 15),
    st.integers(0, 3),
    st.integers(0, 1),
    st.integers(0, 1),
    st.integers(0, 1),
    st.integers(0, 0xFFFF),
    st.integers(0, 0xFFFF),
    st.integers(0, 3),
)
def test_operational_status_round_trip(
    subtype, version, nic_a, nac_p, sil, hrd, nic_baro, sil_supplement, cc, om, gva
) -> None:
    status = OperationalStatus(
        subtype=subtype,
        version=version,
        nic_supplement_a=nic_a,
        nac_p=nac_p,
        sil=sil,
        hrd=hrd,
        nic_baro=nic_baro if subtype == 0 and version >= 1 else None,
        sil_supplement=sil_supplement if version == 2 else None,
        capability_class=cc,
        operational_mode=om,
        gva=gva if subtype == 0 and version == 2 else None,
    )
    me = operational_status_me(status)
    assert decoded(me) == status
    theirs = referee(me)
    assert (theirs["version"], theirs["nac_p"], theirs["sil"]) == (version, nac_p, sil)
    assert theirs.get("nic_baro") == status.nic_baro
