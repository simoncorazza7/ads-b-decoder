"""Airborne velocity (TC 19), subtypes 1-4: decoder and encoders."""

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.bits import me_bits, put_me_bits
from adsb.decode.velocity import AirVelocity, GroundVelocity, decode_velocity
from adsb.encode import encode_extended_squitter
from adsb.encode.velocity import air_velocity_me, ground_velocity_me
from adsb.message import to_hex
from tests.vectors import (
    ANGLE_TOL_DEG,
    GS_TOL_KT,
    REFEREE_GS_TOL_KT,
    VEL_AIR,
    VEL_GROUND,
)

ICAO = 0x485020
HEADING_STEP_DEG = 360 / 1024

# ME bits our encoders leave at 0 because nothing decodes them yet: intent
# change, IFR capability and NACv (9-13), and reserved bits plus the
# GNSS-minus-baro difference (47-56).
UNENCODED_ME = put_me_bits(0b11111, 9, 13) | put_me_bits((1 << 10) - 1, 47, 56)

speeds = st.integers(-1022, 1022) | st.none()
supersonic_speeds = st.integers(-1022, 1022).map(lambda v: 4 * v) | st.none()
vrates = st.integers(-510, 510).map(lambda v: 64 * v) | st.none()
sources = st.sampled_from(["GNSS", "BARO"])
headings = st.integers(0, 1023).map(lambda f: f * HEADING_STEP_DEG) | st.none()


def me_of(msg_hex: str) -> int:
    msg = int(msg_hex, 16)
    return me_bits(msg, 1, 56)


def velocity_msg(me: int) -> int:
    return encode_extended_squitter(ICAO, me)


def raw_velocity(subtype: int, **fields: int) -> int:
    """A TC 19 message from raw field values keyed by ME bit range, e.g. f15_24=9."""
    me = put_me_bits(19, 1, 5) | put_me_bits(subtype, 6, 8)
    for name, value in fields.items():
        start, end = (int(x) for x in name[1:].split("_"))
        me |= put_me_bits(value, start, end)
    return velocity_msg(me)


# --- Criterion 1: published vectors ---------------------------------------


def test_decodes_published_ground_velocity() -> None:
    v = decode_velocity(int(VEL_GROUND.msg_hex, 16))
    assert isinstance(v, GroundVelocity)
    assert (v.subtype, v.v_e_kt, v.v_n_kt) == (1, VEL_GROUND.v_e_kt, VEL_GROUND.v_n_kt)
    assert v.gs_kt == pytest.approx(VEL_GROUND.gs_kt, abs=GS_TOL_KT)
    assert v.track_deg == pytest.approx(VEL_GROUND.track_deg, abs=ANGLE_TOL_DEG)
    assert (v.vrate_fpm, v.vrate_source) == (VEL_GROUND.vrate_fpm, VEL_GROUND.vrate_source)


def test_decodes_published_air_velocity() -> None:
    v = decode_velocity(int(VEL_AIR.msg_hex, 16))
    assert isinstance(v, AirVelocity)
    assert v.subtype == VEL_AIR.subtype
    assert v.heading_deg == pytest.approx(VEL_AIR.heading_deg, abs=ANGLE_TOL_DEG)
    assert (v.airspeed_kt, v.airspeed_type) == (VEL_AIR.airspeed_kt, VEL_AIR.airspeed_type)
    assert (v.vrate_fpm, v.vrate_source) == (VEL_AIR.vrate_fpm, VEL_AIR.vrate_source)


def test_ground_encoder_matches_published_message_except_unencoded_bits() -> None:
    ours = ground_velocity_me(
        VEL_GROUND.v_e_kt, VEL_GROUND.v_n_kt, vrate_fpm=VEL_GROUND.vrate_fpm, vrate_source="GNSS"
    )
    assert (ours ^ me_of(VEL_GROUND.msg_hex)) & ~UNENCODED_ME == 0


def test_air_encoder_matches_published_message_except_unencoded_bits() -> None:
    heading_field = me_bits(int(VEL_AIR.msg_hex, 16), 15, 24)
    ours = air_velocity_me(
        heading_field * HEADING_STEP_DEG,
        VEL_AIR.airspeed_kt,
        airspeed_type="TAS",
        vrate_fpm=VEL_AIR.vrate_fpm,
        vrate_source="BARO",
    )
    assert (ours ^ me_of(VEL_AIR.msg_hex)) & ~UNENCODED_ME == 0


# --- Field details --------------------------------------------------------


def test_unavailable_ground_component_blanks_speed_and_track() -> None:
    v = decode_velocity(raw_velocity(1, f15_24=0, f26_35=160, f38_46=1))
    assert isinstance(v, GroundVelocity)
    assert (v.v_e_kt, v.v_n_kt, v.gs_kt, v.track_deg) == (None, 159, None, None)
    assert v.vrate_fpm == 0


def test_unavailable_vertical_rate() -> None:
    v = decode_velocity(raw_velocity(1, f15_24=9, f26_35=160, f38_46=0))
    assert v is not None and v.vrate_fpm is None


def test_unavailable_heading_and_airspeed() -> None:
    v = decode_velocity(raw_velocity(3, f14_14=0, f15_24=512, f25_25=1, f26_35=0))
    assert isinstance(v, AirVelocity)
    assert (v.heading_deg, v.airspeed_kt, v.airspeed_type) == (None, None, "TAS")


def test_supersonic_subtypes_multiply_by_4() -> None:
    g = decode_velocity(raw_velocity(2, f15_24=101, f26_35=201))
    assert isinstance(g, GroundVelocity) and (g.v_e_kt, g.v_n_kt) == (400, 800)
    a = decode_velocity(raw_velocity(4, f14_14=1, f15_24=256, f26_35=301))
    assert isinstance(a, AirVelocity) and (a.heading_deg, a.airspeed_kt) == (90.0, 1200)


def test_signs_west_south_and_descending() -> None:
    v = decode_velocity(
        raw_velocity(1, f14_14=1, f15_24=11, f25_25=1, f26_35=21, f37_37=1, f38_46=3)
    )
    assert isinstance(v, GroundVelocity)
    assert (v.v_e_kt, v.v_n_kt, v.vrate_fpm) == (-10, -20, -128)


@pytest.mark.parametrize("subtype", [0, 5, 6, 7])
def test_reserved_subtypes_are_ignored_unlike_pymodes(subtype: int) -> None:
    # Deliberate difference (decided 2026-10-09): dump1090-fa ignores reserved
    # subtypes; pyModeS still reports a vertical rate from them.
    msg = raw_velocity(subtype, f15_24=1, f26_35=1, f38_46=5)
    assert decode_velocity(msg) is None
    assert pyModeS.decode(to_hex(msg, 112))["vertical_rate"] is not None


@pytest.mark.parametrize("tc", [0, 11, 20])
def test_decoder_rejects_other_type_codes(tc: int) -> None:
    with pytest.raises(ValueError):
        decode_velocity(velocity_msg(put_me_bits(tc, 1, 5) | put_me_bits(1, 6, 8)))


# --- Criterion 2: round trips ----------------------------------------------


@given(speeds, speeds, vrates, sources)
def test_ground_round_trip(v_e: int | None, v_n: int | None, vr: int | None, src: str) -> None:
    v = decode_velocity(velocity_msg(ground_velocity_me(v_e, v_n, vrate_fpm=vr, vrate_source=src)))
    assert isinstance(v, GroundVelocity)
    assert (v.subtype, v.v_e_kt, v.v_n_kt, v.vrate_fpm, v.vrate_source) == (1, v_e, v_n, vr, src)


@given(supersonic_speeds, supersonic_speeds, vrates)
def test_supersonic_ground_round_trip(v_e: int | None, v_n: int | None, vr: int | None) -> None:
    me = ground_velocity_me(v_e, v_n, vrate_fpm=vr, supersonic=True)
    v = decode_velocity(velocity_msg(me))
    assert isinstance(v, GroundVelocity)
    assert (v.subtype, v.v_e_kt, v.v_n_kt, v.vrate_fpm) == (2, v_e, v_n, vr)


@given(headings, st.integers(0, 1022) | st.none(), st.sampled_from(["IAS", "TAS"]), vrates, sources)
def test_air_round_trip(
    heading: float | None, airspeed: int | None, as_type: str, vr: int | None, src: str
) -> None:
    me = air_velocity_me(heading, airspeed, airspeed_type=as_type, vrate_fpm=vr, vrate_source=src)
    v = decode_velocity(velocity_msg(me))
    assert v == AirVelocity(3, heading, airspeed, as_type, vr, src)


@given(st.integers(0, 1022).map(lambda a: 4 * a) | st.none())
def test_supersonic_air_round_trip(airspeed: int | None) -> None:
    me = air_velocity_me(90.0, airspeed, airspeed_type="IAS", vrate_fpm=None, supersonic=True)
    v = decode_velocity(velocity_msg(me))
    assert isinstance(v, AirVelocity)
    assert (v.subtype, v.airspeed_kt) == (4, airspeed)


@given(st.floats(-1022, 1022), st.floats(-1022, 1022), st.floats(-32640, 32640))
def test_off_grid_values_round_within_half_a_step(v_e: float, v_n: float, vr: float) -> None:
    v = decode_velocity(velocity_msg(ground_velocity_me(v_e, v_n, vrate_fpm=vr)))
    assert isinstance(v, GroundVelocity)
    assert v.v_e_kt is not None and abs(v.v_e_kt - v_e) <= 0.5
    assert v.v_n_kt is not None and abs(v.v_n_kt - v_n) <= 0.5
    assert v.vrate_fpm is not None and abs(v.vrate_fpm - vr) <= 32


@given(st.floats(0, 360, exclude_max=True))
def test_off_grid_heading_rounds_within_half_a_step(heading: float) -> None:
    v = decode_velocity(
        velocity_msg(air_velocity_me(heading, 300, airspeed_type="IAS", vrate_fpm=0))
    )
    assert isinstance(v, AirVelocity) and v.heading_deg is not None
    error = (v.heading_deg - heading + 180) % 360 - 180
    assert abs(error) <= HEADING_STEP_DEG / 2 + 1e-9


# --- Criterion 4: pyModeS decodes our encoding -----------------------------


@given(speeds, speeds, vrates, sources, st.booleans())
def test_pymodes_reads_our_ground_velocity(
    v_e: int | None, v_n: int | None, vr: int | None, src: str, supersonic: bool
) -> None:
    if supersonic:
        v_e, v_n = (None if x is None else 4 * x for x in (v_e, v_n))
    msg = velocity_msg(
        ground_velocity_me(v_e, v_n, vrate_fpm=vr, vrate_source=src, supersonic=supersonic)
    )
    ours = decode_velocity(msg)
    assert isinstance(ours, GroundVelocity)
    d = pyModeS.decode(to_hex(msg, 112))
    assert (d["typecode"], d["subtype"]) == (19, 2 if supersonic else 1)
    assert (d["vertical_rate"], d["vr_source"]) == (vr, src)
    if ours.gs_kt is None:
        assert d["groundspeed"] is None and d["track"] is None
    else:
        assert d["groundspeed"] == pytest.approx(ours.gs_kt, abs=REFEREE_GS_TOL_KT)
        assert d["track"] == pytest.approx(ours.track_deg, abs=ANGLE_TOL_DEG)


@given(headings, st.integers(0, 1022) | st.none(), st.sampled_from(["IAS", "TAS"]), vrates, sources)
def test_pymodes_reads_our_air_velocity(
    heading: float | None, airspeed: int | None, as_type: str, vr: int | None, src: str
) -> None:
    me = air_velocity_me(heading, airspeed, airspeed_type=as_type, vrate_fpm=vr, vrate_source=src)
    d = pyModeS.decode(to_hex(velocity_msg(me), 112))
    assert (d["typecode"], d["subtype"]) == (19, 3)
    assert (d["airspeed"], d["airspeed_type"]) == (airspeed, as_type)
    assert (d["vertical_rate"], d["vr_source"]) == (vr, src)
    if heading is None:
        assert d["heading"] is None
    else:
        assert d["heading"] == pytest.approx(heading, abs=ANGLE_TOL_DEG)


# --- Encoder input checks -------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"v_e_kt": 1023, "v_n_kt": 0},
        {"v_e_kt": 0, "v_n_kt": -1023},
        {"v_e_kt": 4092, "v_n_kt": 0, "supersonic": True},
        {"v_e_kt": 0, "v_n_kt": 0, "vrate_fpm": 32704},
        {"v_e_kt": 0, "v_n_kt": 0, "vrate_source": "RADAR"},
        {"v_e_kt": float("nan"), "v_n_kt": 0},
    ],
)
def test_ground_encoder_rejects_unrepresentable_values(kwargs: dict) -> None:
    kwargs.setdefault("vrate_fpm", 0)
    with pytest.raises(ValueError):
        ground_velocity_me(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"airspeed_kt": -1},
        {"airspeed_kt": 1023},
        {"airspeed_kt": 4092, "supersonic": True},
        {"airspeed_kt": 300, "airspeed_type": "CAS"},
        {"airspeed_kt": 300, "heading_deg": float("inf")},
    ],
)
def test_air_encoder_rejects_unrepresentable_values(kwargs: dict) -> None:
    kwargs.setdefault("heading_deg", 90.0)
    kwargs.setdefault("airspeed_type", "IAS")
    with pytest.raises(ValueError):
        air_velocity_me(vrate_fpm=0, **kwargs)


@pytest.mark.parametrize(
    ("v_e", "v_n", "track"), [(0, 0, 0.0), (0, 5, 0.0), (-3, 0, 270.0), (0, -7, 180.0)]
)
def test_stationary_and_axis_aligned_tracks_match_pymodes(v_e: int, v_n: int, track: float) -> None:
    msg = velocity_msg(ground_velocity_me(v_e, v_n, vrate_fpm=0))
    ours = decode_velocity(msg)
    assert isinstance(ours, GroundVelocity) and ours.track_deg == track
    assert pyModeS.decode(to_hex(msg, 112))["track"] == track


# --- GNSS minus barometric altitude (ME bits 49-56) ------------------------------------


@pytest.mark.parametrize("sign", [0, 1])
@pytest.mark.parametrize("field", range(128))
@pytest.mark.parametrize("ground", [True, False], ids=["ground-velocity", "airspeed"])
def test_gnss_minus_baro_decodes_as_pymodes_does(ground: bool, field: int, sign: int) -> None:
    me = (
        ground_velocity_me(-8, -159, vrate_fpm=-832)
        if ground
        else air_velocity_me(244.0, 375, airspeed_type="TAS", vrate_fpm=-2304)
    )
    msg = encode_extended_squitter(
        ICAO, me | put_me_bits(sign, 49, 49) | put_me_bits(field, 50, 56)
    )
    theirs = pyModeS.decode(to_hex(msg, 112))["geo_minus_baro"]
    assert decode_velocity(msg).gnss_minus_baro_ft == theirs


@given(st.integers(-3125, 3125))
def test_gnss_minus_baro_round_trips_to_25_ft(diff_ft: int) -> None:
    me = ground_velocity_me(-8, -159, vrate_fpm=-832, gnss_minus_baro_ft=diff_ft)
    back = decode_velocity(encode_extended_squitter(ICAO, me)).gnss_minus_baro_ft
    assert back is not None and abs(back - diff_ft) <= 12.5


def test_no_gnss_minus_baro_is_none() -> None:
    me = air_velocity_me(244.0, 375, airspeed_type="TAS", vrate_fpm=0, gnss_minus_baro_ft=None)
    assert decode_velocity(encode_extended_squitter(ICAO, me)).gnss_minus_baro_ft is None


def test_gnss_minus_baro_beyond_the_field_is_refused() -> None:
    with pytest.raises(ValueError):
        ground_velocity_me(1, 1, vrate_fpm=0, gnss_minus_baro_ft=3150)
