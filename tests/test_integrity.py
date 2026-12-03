"""Accuracy and integrity: NIC and Rc, NACp, NACv, SIL and its type, GVA and SDA.

Three layers, each against its referee:

- the bits each message carries: pyModeS where it decodes them (NACv, NIC-B),
  and its raw capability and operational-mode codes where it doesn't (SDA,
  NIC-C, a surface aircraft's NACv); GVA, which pyModeS doesn't expose, by the
  layout readsb and DO-260B give;
- NIC and Rc from a position's type code and supplements: readsb's
  compute_nic and compute_rc (track.c), case by case;
- what the tracker keeps and aircraft.json shows: readsb's rules (track.c,
  json_out.c), such as assuming version 0 until an operational status says
  otherwise.
"""

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import put_me_bits
from adsb.decode import decode_message
from adsb.decode.integrity import RC_UNKNOWN, V0_NAC_P, V0_SIL, nic_rc
from adsb.decode.position import AirbornePosition
from adsb.decode.status import OperationalStatus, TargetState
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.demod import Demodulated
from adsb.encode import encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.encode.status import operational_status_me, target_state_me
from adsb.encode.surface import surface_position_me
from adsb.encode.velocity import air_velocity_me, ground_velocity_me
from adsb.message import check_message, to_hex
from adsb.output import aircraft_json
from adsb.tracker import Tracker

ICAO = 0x4840D6
HOME = (52.0, 4.5)  # a public test location
NEAR = (52.30, 4.80)  # about 21 NM from HOME


def decoded(me: int):
    message = check_message(encode_extended_squitter(ICAO, me), 112, frozenset())
    assert message is not None
    return decode_message(message)


def referee(me: int) -> dict:
    return pyModeS.decode(to_hex(encode_extended_squitter(ICAO, me), 112))


def feed(tracker: Tracker, me: int, t_s: float) -> None:
    message = check_message(encode_extended_squitter(ICAO, me), 112, frozenset())
    assert message is not None
    d = Demodulated(round(t_s * 2e6), 0.0, t_s, message, -20.0, 10.0)
    tracker.update(d, decode_message(message))


def opstatus(
    *,
    version: int = 2,
    subtype: int = 0,
    nic_a: int = 0,
    nac_p: int = 10,
    sil: int = 3,
    sil_supplement: int = 0,
    gva: int = 2,
    capability_class: int = 0,
    operational_mode: int = 0,
) -> int:
    """A TC 31 ME with the fields its subtype and version define."""
    return operational_status_me(
        OperationalStatus(
            subtype=subtype,
            version=version,
            nic_supplement_a=nic_a,
            nac_p=nac_p,
            sil=sil,
            hrd=0,
            nic_baro=1 if subtype == 0 and version >= 1 else None,
            sil_supplement=sil_supplement if version == 2 else None,
            capability_class=capability_class,
            operational_mode=operational_mode,
            gva=gva if subtype == 0 and version == 2 else None,
        )
    )


# --- The bits each message carries -------------------------------------------------


@given(st.integers(0, 7), st.booleans())
def test_nac_v_from_airborne_velocity(nac_v: int, airspeed: bool) -> None:
    # ME bits 11-13 of every TC 19 subtype; NUCr in version 0, the same field.
    if airspeed:
        me = air_velocity_me(240.0, 300, airspeed_type="TAS", vrate_fpm=0, nac_v=nac_v)
    else:
        me = ground_velocity_me(100, -50, vrate_fpm=640, nac_v=nac_v)
    ours = decoded(me)
    assert isinstance(ours, AirVelocity if airspeed else GroundVelocity)
    assert ours.nac_v == nac_v == referee(me)["nac_v"]


@given(st.sampled_from([*range(9, 19), 20, 21, 22]), st.integers(0, 1))
def test_nic_b_from_airborne_position(tc: int, nic_b: int) -> None:
    # ME bit 8: NIC supplement B from version 2 (the single-antenna flag before).
    me = airborne_position_me(52.3, 4.8, 38000, odd=False, tc=tc, nic_b=nic_b)
    ours = decoded(me)
    assert isinstance(ours, AirbornePosition)
    assert ours.nic_b == nic_b == referee(me)["nic_b"]


def test_version_2_airborne_status_gives_gva_and_sda() -> None:
    # GVA in ME 49-50 (airborne, version 2); SDA in ME 31-32, part of the
    # operational mode codes (ME 25-40) when their format (ME 25-26) is 0.
    me = opstatus(gva=2, operational_mode=0b00_0000_11_0000_0000)
    status = decoded(me)
    assert (status.gva, status.sda) == (2, 3)
    assert (referee(me)["operational_mode"] >> 8) & 0b11 == 3  # pyModeS's raw codes agree


def test_sda_needs_operational_mode_format_0() -> None:
    status = decoded(opstatus(operational_mode=0b01_0000_11_0000_0000))
    assert status.sda is None


def test_version_2_surface_status_gives_nic_c_and_nac_v() -> None:
    # Surface capability codes (ME 9-24) when ME 9-10 are 0: NACv in ME 17-19 and
    # NIC supplement C in ME 20. GVA is airborne only.
    cc = 0b00_000000_101_1_0000  # ME 9-10, 11-16, 17-19 (NACv 5), 20 (NIC-C 1), 21-24
    me = opstatus(subtype=1, capability_class=cc)
    status = decoded(me)
    assert (status.nac_v, status.nic_supplement_c, status.gva) == (5, 1, None)
    theirs = referee(me)["capability_class"]
    assert ((theirs >> 5) & 0b111, (theirs >> 4) & 1) == (5, 1)
    assert decoded(opstatus(subtype=1, capability_class=cc | 1 << 14)).nac_v is None


@pytest.mark.parametrize("version", [0, 1])
def test_gva_sda_nic_c_and_nac_v_are_version_2_only(version: int) -> None:
    airborne = decoded(opstatus(version=version))
    surface = decoded(opstatus(version=version, subtype=1, capability_class=0b1111_0000))
    assert (airborne.gva, airborne.sda) == (None, None)
    assert (surface.sda, surface.nic_supplement_c, surface.nac_v) == (None, None, None)


# --- NIC and Rc: readsb's compute_nic and compute_rc --------------------------------

# (type code, version, NIC-A, NIC-B, NIC-C, NIC, Rc in metres), case by case from
# readsb's track.c; Rc is rounded up to whole metres there, and 0 means unknown.
READSB_NIC_RC = [
    # 7.5 m and 25 m: the type code alone, surface, barometric or GNSS.
    (5, 2, 0, 0, 0, 11, 8),
    (9, 0, 0, 0, 0, 11, 8),
    (20, 1, 0, 0, 0, 11, 8),
    (6, 2, 0, 0, 0, 10, 25),
    (10, 0, 0, 0, 0, 10, 25),
    (21, 2, 1, 1, 1, 10, 25),
    # Surface TC 7: NIC 9 (75 m) needs NIC-A, and in version 2 no NIC-C.
    (7, 2, 1, 0, 0, 9, 75),
    (7, 2, 1, 0, 1, 8, 186),
    (7, 2, 0, 0, 0, 8, 186),
    (7, 1, 1, 0, 0, 9, 75),
    (7, 1, 0, 0, 0, 8, 186),
    (7, 0, 1, 0, 0, 8, 186),
    # Surface TC 8: only version 2 says anything, through NIC-A and NIC-C.
    (8, 2, 1, 0, 1, 7, 371),
    (8, 2, 1, 0, 0, 6, 556),
    (8, 2, 0, 0, 1, 6, 926),
    (8, 2, 0, 0, 0, 0, RC_UNKNOWN),
    (8, 1, 1, 0, 1, 0, RC_UNKNOWN),
    # Airborne TC 11: NIC 9 (75 m) needs NIC-A, and in version 2 NIC-B too.
    (11, 2, 1, 1, 0, 9, 75),
    (11, 2, 1, 0, 0, 8, 186),
    (11, 2, 0, 1, 0, 8, 186),
    (11, 1, 1, 0, 0, 9, 75),
    (11, 1, 0, 1, 0, 8, 186),
    (11, 0, 1, 1, 0, 8, 186),
    (12, 2, 0, 0, 0, 7, 371),
    # TC 13 is always NIC 6; its Rc depends on the supplements.
    (13, 2, 0, 1, 0, 6, 556),
    (13, 2, 0, 0, 0, 6, 926),
    (13, 2, 1, 1, 0, 6, 1112),
    (13, 2, 1, 0, 0, 6, RC_UNKNOWN),  # a combination DO-260B doesn't define
    (13, 1, 1, 0, 0, 6, 1112),
    (13, 1, 0, 0, 0, 6, 926),
    (13, 0, 1, 1, 0, 6, 926),
    (14, 2, 0, 0, 0, 5, 1852),
    (15, 1, 0, 0, 0, 4, 3704),
    # TC 16: readsb's NIC needs NIC-A and NIC-B in every version, while its Rc
    # follows the version (NIC-A alone in version 1, neither in version 0).
    (16, 2, 1, 1, 0, 3, 7408),
    (16, 2, 1, 0, 0, 2, 14816),
    (16, 1, 1, 0, 0, 2, 7408),
    (16, 1, 1, 1, 0, 3, 7408),
    (16, 1, 0, 0, 0, 2, 14816),
    (16, 0, 0, 0, 0, 2, 18520),
    (16, 0, 1, 1, 0, 3, 18520),
    (17, 2, 1, 1, 1, 1, 37040),
    # No integrity at all.
    (18, 2, 1, 1, 1, 0, RC_UNKNOWN),
    (22, 2, 1, 1, 1, 0, RC_UNKNOWN),
    (0, 2, 0, 0, 0, 0, RC_UNKNOWN),
]


@pytest.mark.parametrize(("tc", "version", "a", "b", "c", "nic", "rc"), READSB_NIC_RC)
def test_nic_and_rc_as_readsb_computes_them(tc, version, a, b, c, nic, rc) -> None:
    assert nic_rc(tc, version, a, b, c) == (nic, rc)


def test_reserved_versions_read_as_version_0() -> None:
    # readsb keeps versions 3-7 as announced; its tables fall to version 0's case.
    assert nic_rc(11, 3, 1, 1, 0) == nic_rc(11, 0, 1, 1, 0) == (8, 186)


def test_version_0_nac_p_and_sil_tables() -> None:
    # ED-102A Tables N-7 and N-8, as readsb's compute_v0_nacp and compute_v0_sil.
    assert V0_NAC_P == {
        0: 0, 5: 11, 6: 10, 7: 8, 8: 0, 9: 11, 10: 10, 11: 8, 12: 7, 13: 6,
        14: 5, 15: 4, 16: 1, 17: 1, 18: 0, 20: 11, 21: 10, 22: 0,
    }  # fmt: skip
    assert V0_SIL == {tc: 0 if tc in (0, 18, 22) else 2 for tc in V0_NAC_P}


# --- What the tracker keeps ----------------------------------------------------------


def test_an_adsb_aircraft_is_version_0_until_its_operational_status_says_otherwise() -> None:
    tracker = Tracker()
    feed(tracker, identification_me("KLM1023", tc=4, category=3), 1.0)
    (a,) = tracker.aircraft.values()
    assert a.version == 0
    feed(tracker, opstatus(version=2), 2.0)
    assert a.version == 2


def test_version_0_nac_p_and_sil_come_from_the_position_type_code() -> None:
    tracker = Tracker()
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=11), 1.0)
    (a,) = tracker.aircraft.values()
    assert (a.nac_p, a.sil, a.sil_type) == (8, 2, "unknown")
    # Version 2 brings its own, and a SIL supplement saying how SIL is counted.
    feed(tracker, opstatus(version=2, nac_p=10, sil=3, sil_supplement=1), 2.0)
    assert (a.nac_p, a.sil, a.sil_type) == (10, 3, "persample")
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=True, tc=12), 3.0)
    assert (a.nac_p, a.sil, a.sil_type) == (10, 3, "persample")  # no longer version 0


def test_version_0_operational_status_carries_no_integrity() -> None:
    # Its bits 44-52 aren't defined in version 0, so readsb reads none of them.
    tracker = Tracker()
    feed(tracker, opstatus(version=0, nic_a=1, nac_p=9, sil=3), 1.0)
    (a,) = tracker.aircraft.values()
    assert (a.version, a.nac_p, a.sil, a.sil_type, a.nic_a) == (0, None, None, None, 0)


def test_version_1_sil_is_of_unknown_type() -> None:
    tracker = Tracker()
    feed(tracker, opstatus(version=1, nic_a=1, nac_p=9, sil=2), 1.0)
    (a,) = tracker.aircraft.values()
    assert (a.version, a.nac_p, a.sil, a.sil_type, a.nic_a) == (1, 9, 2, "unknown", 1)


def target_state(sil: int) -> int:
    return target_state_me(
        TargetState(
            selected_alt_ft=None,
            selected_alt_source=None,
            qnh_hpa=None,
            selected_heading_deg=None,
            nac_p=9,
            nic_baro=1,
            sil=sil,
            autopilot=None,
            vnav=None,
            alt_hold=None,
            approach=None,
            lnav=None,
            tcas_operational=True,
        )
    )


def test_target_state_sil_is_of_unknown_type_but_keeps_a_known_one() -> None:
    # readsb ignores TC 29's SIL supplement bit, and keeps a type it already knows.
    tracker = Tracker()
    feed(tracker, target_state(sil=2), 1.0)
    (a,) = tracker.aircraft.values()
    assert (a.sil, a.sil_type) == (2, "unknown")
    feed(tracker, opstatus(version=2, sil=3, sil_supplement=0), 2.0)
    feed(tracker, target_state(sil=1), 3.0)
    assert (a.sil, a.sil_type) == (1, "perhour")


def test_velocity_and_surface_status_give_nac_v_and_status_gives_gva_and_sda() -> None:
    tracker = Tracker()
    feed(tracker, ground_velocity_me(100, -50, vrate_fpm=0, nac_v=2), 1.0)
    (a,) = tracker.aircraft.values()
    assert a.nac_v == 2
    feed(tracker, opstatus(gva=1, operational_mode=0b00_0000_10_0000_0000), 2.0)
    assert (a.gva, a.sda) == (1, 2)
    feed(tracker, opstatus(subtype=1, capability_class=0b00_000000_011_0_0000), 3.0)
    assert a.nac_v == 3


def test_a_global_fix_takes_the_worse_frames_nic_and_rc() -> None:
    tracker = Tracker()
    feed(tracker, opstatus(version=2, nic_a=1), 0.5)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=11, nic_b=1), 1.0)  # 9, 75 m
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=True, tc=11, nic_b=0), 1.5)  # 8, 186 m
    (a,) = tracker.aircraft.values()
    assert a.position is not None
    assert (a.pos_nic, a.pos_rc) == (8, 186)


def test_a_fix_decoded_against_the_last_one_keeps_the_better_of_each() -> None:
    # readsb's doLocalCPR: the smaller of the frame's and the last fix's NIC, and
    # likewise the smaller Rc (which is the better one).
    tracker = Tracker()
    feed(tracker, opstatus(version=2, nic_a=1), 0.5)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=11, nic_b=1), 1.0)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=True, tc=11, nic_b=1), 1.5)
    (a,) = tracker.aircraft.values()
    assert (a.pos_nic, a.pos_rc) == (9, 75)
    # 11 s on, the odd frame is too old to pair: a local decode against the fix.
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=12), 12.0)  # 7, 371 m
    assert a.position is not None and a.position.t_s == 12.0
    assert (a.pos_nic, a.pos_rc) == (7, 75)


def test_a_fix_decoded_against_the_receiver_takes_the_frames_own() -> None:
    tracker = Tracker(receiver=HOME)
    feed(tracker, opstatus(version=2, nic_a=1), 0.5)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=11, nic_b=1), 1.0)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=True, tc=11, nic_b=1), 1.5)
    # 40 s on, the last fix is too old to decode against; the receiver serves.
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=12), 41.5)
    (a,) = tracker.aircraft.values()
    assert a.position is not None and a.position.t_s == 41.5
    assert (a.pos_nic, a.pos_rc) == (7, 371)


def test_surface_positions_use_nic_supplement_c() -> None:
    tracker = Tracker(receiver=HOME)
    surface_cc = 0b00_000000_000_1_0000  # NIC-C 1
    feed(tracker, opstatus(version=2, subtype=1, nic_a=1, capability_class=surface_cc), 0.5)
    feed(tracker, surface_position_me(*NEAR, odd=False, tc=8), 1.0)
    feed(tracker, surface_position_me(*NEAR, odd=True, tc=8), 1.5)
    (a,) = tracker.aircraft.values()
    assert a.position is not None
    assert (a.pos_nic, a.pos_rc) == (7, 371)


# --- aircraft.json --------------------------------------------------------------------


def test_aircraft_json_gives_integrity_in_readsbs_order() -> None:
    tracker = Tracker()
    feed(tracker, opstatus(version=2, nic_a=1, nac_p=10, sil=3, sil_supplement=0, gva=2), 0.5)
    feed(tracker, ground_velocity_me(100, -50, vrate_fpm=0, nac_v=2), 0.8)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=False, tc=11, nic_b=1), 1.0)
    feed(tracker, airborne_position_me(*NEAR, 38000, odd=True, tc=11, nic_b=1), 1.5)
    (entry,) = aircraft_json(tracker, 2.0)["aircraft"]
    keys = list(entry)
    start = keys.index("lat")
    assert keys[start : keys.index("messages")] == [
        "lat",
        "lon",
        "nic",
        "rc",
        "seen_pos",
        "version",
        "nic_baro",
        "nac_p",
        "nac_v",
        "sil",
        "sil_type",
        "gva",
        "sda",
    ]
    assert (entry["nic"], entry["rc"], entry["version"]) == (9, 75, 2)
    assert (entry["nac_p"], entry["nac_v"], entry["sil"], entry["sil_type"]) == (
        10,
        2,
        3,
        "perhour",
    )
    assert (entry["gva"], entry["sda"]) == (2, 0)


def test_message_me_fields_stay_where_the_encoders_put_them() -> None:
    # The new encoder arguments touch only their own bits.
    assert ground_velocity_me(0, 0, vrate_fpm=0, nac_v=7) ^ ground_velocity_me(
        0, 0, vrate_fpm=0
    ) == put_me_bits(7, 11, 13)
    assert airborne_position_me(*NEAR, 0, odd=False, nic_b=1) ^ airborne_position_me(
        *NEAR, 0, odd=False
    ) == put_me_bits(1, 8, 8)
