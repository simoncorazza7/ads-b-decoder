"""Surface position (TC 5-8): movement, ground track, surface CPR, and the encoders.

The referee is pyModeS: its public decode for the fields and for one frame
against a reference, and its surface_position_pair for a pair.
"""

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pyModeS.decoder.bds.bds06 import _decode_movement
from pyModeS.position import surface_position_pair

from adsb.bits import put_me_bits
from adsb.decode import decode_extended_squitter
from adsb.decode.position import cpr_local
from adsb.decode.surface import (
    SurfacePosition,
    cpr_surface_global,
    decode_movement,
    decode_surface_position,
)
from adsb.encode import encode_extended_squitter
from adsb.encode.position import cpr_encode
from adsb.encode.surface import encode_movement, surface_position_me
from adsb.message import check_message, from_hex, to_hex
from tests.geo import distance_m, offset
from tests.test_position import assert_same_position, lats, lons

ICAO = 0x484175
REF = (51.990, 4.375)  # pyModeS's own example reference for these frames
# Two real frames from the same aircraft on the ground; values from pyModeS 3.6.
SURF_ODD = "8C4841753A9A153237AEF0F275BE"
SURF_EVEN = "8C4841753AAB238733C8CD4020B1"
MAX_ERROR_M = 3.0  # surface CPR steps are 90/60/2**17 degrees: about 1.3 m of latitude
near_nm = st.floats(-30, 30)  # a reference within ~42 NM: surface local decoding needs < 45


def surface_msg(lat: float, lon: float, *, odd: bool, gs_kt=None, track_deg=None) -> int:
    me = surface_position_me(lat, lon, odd=odd, gs_kt=gs_kt, track_deg=track_deg)
    return encode_extended_squitter(ICAO, me, ca=4)


# --- The published frames ------------------------------------------------------------


@pytest.mark.parametrize(
    ("msg_hex", "expected", "fix"),
    [
        (
            SURF_ODD,
            SurfacePosition(7, 17.0, 92.8125, True, 39195, 110320),
            (52.32056051997815, 4.735735212053572),
        ),
        (
            SURF_EVEN,
            SurfacePosition(7, 18.0, 140.625, False, 115609, 116941),
            (52.32304000854492, 4.730472564697266),
        ),
    ],
    ids=["odd", "even"],
)
def test_decodes_the_published_frames(msg_hex: str, expected: SurfacePosition, fix) -> None:
    msg = int(msg_hex, 16)
    pos = decode_surface_position(msg)
    assert pos == expected
    assert decode_extended_squitter(check_message(*from_hex(msg_hex), frozenset())) == expected
    ours = cpr_local(pos.lat_cpr, pos.lon_cpr, odd=pos.cpr_odd, ref_lat=REF[0], ref_lon=REF[1],
                     surface=True)  # fmt: skip
    assert_same_position(ours, fix)


@pytest.mark.parametrize("odd_newer", [False, True])
def test_the_published_pair_decodes_as_pymodes_does(odd_newer: bool) -> None:
    odd, even = (
        decode_surface_position(int(SURF_ODD, 16)),
        decode_surface_position(int(SURF_EVEN, 16)),
    )
    ours = cpr_surface_global(
        even.cpr, odd.cpr, odd_newer=odd_newer, ref_lat=REF[0], ref_lon=REF[1]
    )
    theirs = surface_position_pair(*even.cpr, *odd.cpr, lat_ref=REF[0], lon_ref=REF[1],
                                   even_is_newer=not odd_newer)  # fmt: skip
    assert ours is not None and theirs is not None
    assert_same_position(ours, theirs)


# --- Movement and ground track -----------------------------------------------------


@pytest.mark.parametrize("mov", range(128))
def test_movement_decodes_as_pymodes_does(mov: int) -> None:
    assert decode_movement(mov) == _decode_movement(mov)


@pytest.mark.parametrize("code", range(128))
def test_ground_track_decodes_as_pymodes_does(code: int) -> None:
    me = put_me_bits(6, 1, 5) | put_me_bits(1, 13, 13) | put_me_bits(code, 14, 20)
    msg = encode_extended_squitter(ICAO, me, ca=4)
    assert decode_surface_position(msg).track_deg == pyModeS.decode(to_hex(msg, 112))["track"]


def test_an_invalid_track_is_none() -> None:
    me = put_me_bits(6, 1, 5) | put_me_bits(0, 13, 13) | put_me_bits(64, 14, 20)
    assert decode_surface_position(encode_extended_squitter(ICAO, me, ca=4)).track_deg is None


@given(st.floats(0, 200))
def test_movement_round_trips_within_half_a_step(gs_kt: float) -> None:
    back = decode_movement(encode_movement(gs_kt))
    assert back is not None
    if gs_kt >= 175:
        assert back == 175.0  # the top code means "175 kt or more"
    elif gs_kt < 0.125:
        assert back == 0.0  # "stopped"
    else:
        step = 5 if gs_kt >= 100 else 2 if gs_kt >= 70 else 1 if gs_kt >= 15 else 0.5
        step = 0.25 if gs_kt < 2 else step
        step = 0.125 if gs_kt < 1 else step
        assert abs(back - gs_kt) <= step / 2 + 1e-9


def test_no_speed_is_movement_zero() -> None:
    assert encode_movement(None) == 0 and decode_movement(0) is None


@given(st.floats(0, 360, exclude_max=True))
def test_track_round_trips_within_half_a_step(track: float) -> None:
    pos = decode_surface_position(surface_msg(52.0, 4.0, odd=False, track_deg=track))
    error = (pos.track_deg - track + 180) % 360 - 180
    assert abs(error) <= 360 / 128 / 2 + 1e-9


# --- Surface CPR against pyModeS ------------------------------------------------------


@given(lats, lons, st.booleans(), near_nm, near_nm)
def test_local_decode_agrees_with_pymodes_and_the_truth(
    lat: float, lon: float, odd: bool, north_nm: float, east_nm: float
) -> None:
    ref = offset(lat, lon, north_nm, east_nm)
    msg = surface_msg(lat, lon, odd=odd)
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd, surface=True)
    ours = cpr_local(lat_cpr, lon_cpr, odd=odd, ref_lat=ref[0], ref_lon=ref[1], surface=True)
    theirs = pyModeS.decode(to_hex(msg, 112), surface_ref=ref)
    assert_same_position(ours, (theirs["latitude"], theirs["longitude"]))
    assert distance_m(lat, lon, *ours) <= MAX_ERROR_M
    assert -180 <= ours[1] < 180


@given(lats, lons, st.booleans(), st.floats(-300, 300), st.floats(-300, 300))
def test_pair_decode_agrees_with_pymodes_and_the_truth(
    lat: float, lon: float, odd_newer: bool, north_nm: float, east_nm: float
) -> None:
    # A pair needs a reference only to choose among answers 90 degrees apart, so a
    # receiver hundreds of NM away still does.
    ref = offset(lat, lon, north_nm, east_nm)
    even = cpr_encode(lat, lon, odd=False, surface=True)
    odd = cpr_encode(lat, lon, odd=True, surface=True)
    ours = cpr_surface_global(even, odd, odd_newer=odd_newer, ref_lat=ref[0], ref_lon=ref[1])
    theirs = surface_position_pair(*even, *odd, lat_ref=ref[0], lon_ref=ref[1],
                                   even_is_newer=not odd_newer)  # fmt: skip
    if ours is None:
        assert theirs is None  # the frames straddle an NL boundary
    else:
        assert theirs is not None
        assert_same_position(ours, theirs)
        assert distance_m(lat, lon, *ours) <= MAX_ERROR_M
        assert -180 <= ours[1] < 180


def test_pair_decode_rarely_rejects() -> None:
    import random

    rng = random.Random(2026)
    decoded = 0
    for _ in range(5_000):
        lat, lon = rng.uniform(-80, 80), rng.uniform(-180, 180)
        even = cpr_encode(lat, lon, odd=False, surface=True)
        odd = cpr_encode(lat, lon, odd=True, surface=True)
        fix = cpr_surface_global(even, odd, odd_newer=False, ref_lat=lat, ref_lon=lon)
        decoded += fix is not None and distance_m(lat, lon, *fix) <= MAX_ERROR_M
    assert decoded >= 0.995 * 5_000


# --- The encoder ---------------------------------------------------------------------


@given(lats, lons, st.booleans(), st.sampled_from([None, 0.0, 17.0, 63.5]))
def test_pymodes_reads_our_surface_messages(lat, lon, odd, gs_kt) -> None:
    msg = surface_msg(lat, lon, odd=odd, gs_kt=gs_kt, track_deg=92.8125)
    d = pyModeS.decode(to_hex(msg, 112))
    assert d["crc_valid"] is True and d["typecode"] in range(5, 9)
    assert (d["cpr_format"], d["track"]) == (int(odd), 92.8125)
    assert (d["cpr_lat"], d["cpr_lon"]) == cpr_encode(lat, lon, odd=odd, surface=True)
    expected = _decode_movement(encode_movement(gs_kt))
    assert d["groundspeed"] == (None if expected is None else round(expected))


@pytest.mark.parametrize("tc", [4, 9])
def test_the_encoder_rejects_other_type_codes(tc: int) -> None:
    with pytest.raises(ValueError):
        surface_position_me(52.0, 4.0, odd=False, tc=tc)


@pytest.mark.parametrize("tc", [0, 4, 9, 19])
def test_the_decoder_rejects_other_type_codes(tc: int) -> None:
    with pytest.raises(ValueError):
        decode_surface_position(encode_extended_squitter(ICAO, put_me_bits(tc, 1, 5)))
