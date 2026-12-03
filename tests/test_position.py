"""Airborne position fields, CPR (NL, global, local) and the position encoders."""

import math
import random

import pyModeS
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pyModeS import util

from adsb.bits import put_me_bits
from adsb.decode.position import (
    CPR_SCALE,
    DLAT_EVEN,
    DLAT_ODD,
    NL,
    AirbornePosition,
    cpr_global,
    cpr_local,
    decode_airborne_position,
)
from adsb.encode import encode_extended_squitter
from adsb.encode.altitude import encode_ac12
from adsb.encode.position import airborne_position_me, cpr_encode
from adsb.message import to_hex
from tests.geo import distance_m, lon_diff_deg, offset
from tests.vectors import (
    FIX_EVEN_NEWER,
    FIX_LOCAL_EVEN,
    FIX_ODD_NEWER,
    LATLON_TOL_DEG,
    LOCAL_REF_DEG,
    POS_EVEN,
    POS_ODD,
    PositionVector,
)

MAX_ERROR_M = 10.0  # M2 criterion 3
ICAO = 0x40621D

lats = st.floats(-80, 80, exclude_min=True, exclude_max=True)  # criterion 3: |lat| < 80
lons = st.floats(-180, 180, exclude_max=True)
nearby_nm = st.floats(-70, 70)  # a reference offset of at most ~99 NM
grid_alts = st.integers(0, 2047).map(lambda n: 25 * n - 1000)


def cpr_of(vec: PositionVector) -> tuple[int, int]:
    return vec.lat_cpr, vec.lon_cpr


def encode_pair(lat: float, lon: float) -> tuple[tuple[int, int], tuple[int, int]]:
    return cpr_encode(lat, lon, odd=False), cpr_encode(lat, lon, odd=True)


def position_msg(lat: float, lon: float, *, odd: bool, alt_ft: int = 38000, tc: int = 11) -> int:
    return encode_extended_squitter(ICAO, airborne_position_me(lat, lon, alt_ft, odd=odd, tc=tc))


def nl_boundaries() -> list[float]:
    """The latitudes where NL steps from k to k - 1, from the inverse of the NL formula."""
    a = 1 - math.cos(math.pi / (2 * 15))
    return [
        math.degrees(math.acos(math.sqrt(a / (1 - math.cos(2 * math.pi / k)))))
        for k in range(59, 1, -1)
    ]


def assert_same_position(ours: tuple[float, float], theirs: tuple[float, float]) -> None:
    assert ours[0] == pytest.approx(theirs[0], abs=LATLON_TOL_DEG)
    assert abs(lon_diff_deg(ours[1], theirs[1])) <= LATLON_TOL_DEG


# --- Position fields ------------------------------------------------------


@pytest.mark.parametrize("vec", [POS_EVEN, POS_ODD], ids=["even", "odd"])
def test_decodes_published_position_fields(vec: PositionVector) -> None:
    assert decode_airborne_position(int(vec.msg_hex, 16)) == AirbornePosition(
        tc=vec.tc,
        alt_baro_ft=vec.alt_baro_ft,
        cpr_odd=bool(vec.cpr_format),
        lat_cpr=vec.lat_cpr,
        lon_cpr=vec.lon_cpr,
    )


@pytest.mark.parametrize("tc", [20, 21, 22])
def test_gnss_height_is_read_with_the_altitude_code(tc: int) -> None:
    # A documented exception to pyModeS (CLAUDE.md, decided 2026-12-03): dump1090-fa
    # and readsb read TC 20-22's altitude field with the barometric altitude code
    # (decodeAC12Field); pyModeS and the Riddle read the 12 bits as whole metres,
    # which can't exceed 4,095 m (13,435 ft), below an airliner's cruising height.
    field = encode_ac12(38000)
    me = (
        put_me_bits(tc, 1, 5)
        | put_me_bits(field, 9, 20)
        | put_me_bits(1, 22, 22)
        | put_me_bits(74158, 23, 39)
        | put_me_bits(50194, 40, 56)
    )
    msg = encode_extended_squitter(ICAO, me)
    pos = decode_airborne_position(msg)
    assert pos == AirbornePosition(tc, None, True, 74158, 50194, alt_geom_ft=38000)
    d = pyModeS.decode(to_hex(msg, 112))
    assert (d["typecode"], d["cpr_format"], d["cpr_lat"], d["cpr_lon"]) == (tc, 1, 74158, 50194)
    assert d["altitude"] == int(field * 3.28084) == 10_262  # pyModeS: the field as metres


def test_gnss_height_in_gillham_code_is_read_as_dump1090_fa_reads_it() -> None:
    # decodeAC12Field takes Q = 0 as Gillham code (100 ft steps) here too.
    field = encode_ac12(12_300, gillham=True)
    me = put_me_bits(21, 1, 5) | put_me_bits(field, 9, 20)
    assert decode_airborne_position(encode_extended_squitter(ICAO, me)).alt_geom_ft == 12_300


@pytest.mark.parametrize("tc", [0, 4, 8, 19, 23])
def test_decoder_rejects_other_type_codes(tc: int) -> None:
    with pytest.raises(ValueError):
        decode_airborne_position(encode_extended_squitter(ICAO, put_me_bits(tc, 1, 5)))


# --- NL -------------------------------------------------------------------


def test_nl_special_cases() -> None:
    assert NL(0) == 59
    assert NL(87) == NL(-87) == 2
    assert NL(87.000001) == NL(-87.000001) == 1
    assert NL(90) == NL(-90) == 1


@given(st.floats(-90, 90))
def test_nl_matches_referee(lat: float) -> None:
    assert NL(lat) == util.cprNL(lat)


def cpr_latitudes_near(boundary: float, steps: int = 3) -> set[float]:
    """Every latitude CPR can compute within `steps` grid steps of `boundary`.

    cpr_global, cpr_local and cpr_encode only ever evaluate NL at
    dlat * (j + yz / 2**17), folded into [-90, 90], for whole j and yz.
    """
    found = set()
    for dlat in (360 / 60, 360 / 59):
        for j in range(-16, 61):  # local decodes reach j < 0; global uses j mod 60
            centre = round((boundary / dlat - j) * CPR_SCALE)
            for yz in range(max(centre - steps, 0), min(centre + steps + 1, CPR_SCALE)):
                lat = dlat * (j + yz / CPR_SCALE)
                if lat >= 270:
                    lat -= 360
                if abs(lat) <= 90:
                    found.add(lat)
    return found


def test_nl_matches_referee_at_every_cpr_latitude_near_a_boundary() -> None:
    # pyModeS's NL is a table of boundaries; computed from the formula on this
    # machine, 4 of them land 1-3 ulps away (see NL's docstring). Arbitrary floats
    # in those slivers can disagree, but no CPR latitude falls there.
    boundaries = nl_boundaries()
    assert len(boundaries) == 58
    for b in boundaries:
        for signed_b in (b, -b):
            lats = cpr_latitudes_near(signed_b)
            assert any(x < signed_b for x in lats) and any(x > signed_b for x in lats)
            for lat in lats:
                assert NL(lat) == util.cprNL(lat), lat


# --- Criterion 1: the published CPR results ------------------------------


@pytest.mark.parametrize(
    ("odd_newer", "expected"),
    [(False, FIX_EVEN_NEWER), (True, FIX_ODD_NEWER)],
    ids=["even-newer", "odd-newer"],
)
def test_global_decode_of_published_pair(odd_newer: bool, expected) -> None:
    fix = cpr_global(cpr_of(POS_EVEN), cpr_of(POS_ODD), odd_newer=odd_newer)
    assert fix is not None
    assert_same_position(fix, (expected.lat_deg, expected.lon_deg))


def test_local_decode_of_published_even_frame() -> None:
    ref_lat, ref_lon = LOCAL_REF_DEG
    fix = cpr_local(POS_EVEN.lat_cpr, POS_EVEN.lon_cpr, odd=False, ref_lat=ref_lat, ref_lon=ref_lon)
    assert_same_position(fix, (FIX_LOCAL_EVEN.lat_deg, FIX_LOCAL_EVEN.lon_deg))


def test_impossible_latitude_pair_is_rejected() -> None:
    # j = 30 puts the even latitude at 183 degrees, which no real aircraft has.
    assert cpr_global((1 << 16, 0), (0, 0), odd_newer=False) is None
    assert cpr_global((1 << 16, 0), (0, 0), odd_newer=True) is None


# --- Encoders reproduce the published messages ----------------------------


@pytest.mark.parametrize(
    ("vec", "fix"), [(POS_EVEN, FIX_EVEN_NEWER), (POS_ODD, FIX_ODD_NEWER)], ids=["even", "odd"]
)
def test_encoders_reproduce_published_messages(vec: PositionVector, fix) -> None:
    odd = bool(vec.cpr_format)
    assert cpr_encode(fix.lat_deg, fix.lon_deg, odd=odd) == cpr_of(vec)
    msg = position_msg(fix.lat_deg, fix.lon_deg, odd=odd, alt_ft=vec.alt_baro_ft, tc=vec.tc)
    assert msg == int(vec.msg_hex, 16)


@given(lats, lons, grid_alts, st.booleans(), st.integers(9, 18))
def test_position_fields_round_trip(lat: float, lon: float, alt: int, odd: bool, tc: int) -> None:
    pos = decode_airborne_position(position_msg(lat, lon, odd=odd, alt_ft=alt, tc=tc))
    assert pos == AirbornePosition(tc, alt, odd, *cpr_encode(lat, lon, odd=odd))


# --- Criterion 3: CPR round trips within 10 m ----------------------------


@given(lats, lons, st.booleans())
def test_global_round_trip_within_10_m_or_rejected(lat: float, lon: float, odd_newer: bool) -> None:
    even, odd = encode_pair(lat, lon)
    fix = cpr_global(even, odd, odd_newer=odd_newer)
    if fix is not None:
        assert distance_m(lat, lon, *fix) <= MAX_ERROR_M
        assert -180 <= fix[1] < 180


@given(lats, lons, st.booleans(), nearby_nm, nearby_nm)
def test_local_round_trip_within_10_m(
    lat: float, lon: float, odd: bool, north_nm: float, east_nm: float
) -> None:
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd)
    ref_lat, ref_lon = offset(lat, lon, north_nm, east_nm)
    fix = cpr_local(lat_cpr, lon_cpr, odd=odd, ref_lat=ref_lat, ref_lon=ref_lon)
    assert distance_m(lat, lon, *fix) <= MAX_ERROR_M
    assert -180 <= fix[1] < 180


def test_global_decode_rarely_rejects() -> None:
    # Guards against passing criterion 3 by rejecting everything.
    rng = random.Random(2026)
    decoded = 0
    for _ in range(10_000):
        lat, lon = rng.uniform(-80, 80), rng.uniform(-180, 180)
        even, odd = encode_pair(lat, lon)
        for odd_newer in (False, True):
            fix = cpr_global(even, odd, odd_newer=odd_newer)
            if fix is not None:
                assert distance_m(lat, lon, *fix) <= MAX_ERROR_M
                decoded += 1
    assert decoded >= 0.999 * 20_000


# --- Criterion 4: pyModeS decodes our encoding ----------------------------


@given(lats, lons, grid_alts, st.booleans(), st.integers(9, 18))
def test_pymodes_reads_our_position_fields(
    lat: float, lon: float, alt: int, odd: bool, tc: int
) -> None:
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd)
    d = pyModeS.decode(to_hex(position_msg(lat, lon, odd=odd, alt_ft=alt, tc=tc), 112))
    assert d["crc_valid"] is True
    assert (d["typecode"], d["altitude"], d["cpr_format"]) == (tc, alt, int(odd))
    assert (d["cpr_lat"], d["cpr_lon"]) == (lat_cpr, lon_cpr)


@given(lats, lons, st.booleans())
def test_pymodes_pairs_our_frames_the_same_way(lat: float, lon: float, odd_newer: bool) -> None:
    even_hex = to_hex(position_msg(lat, lon, odd=False), 112)
    odd_hex = to_hex(position_msg(lat, lon, odd=True), 112)
    older, newer = (even_hex, odd_hex) if odd_newer else (odd_hex, even_hex)
    theirs = pyModeS.decode([older, newer], timestamps=[0.0, 1.0])[-1]
    ours = cpr_global(*encode_pair(lat, lon), odd_newer=odd_newer)
    if ours is None:
        assert theirs.get("latitude") is None
    else:
        assert_same_position(ours, (theirs["latitude"], theirs["longitude"]))


@given(lats, lons, st.booleans(), nearby_nm, nearby_nm)
def test_pymodes_local_decode_agrees(
    lat: float, lon: float, odd: bool, north_nm: float, east_nm: float
) -> None:
    ref_lat, ref_lon = offset(lat, lon, north_nm, east_nm)
    theirs = pyModeS.decode(
        to_hex(position_msg(lat, lon, odd=odd), 112), reference=(ref_lat, ref_lon)
    )
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd)
    ours = cpr_local(lat_cpr, lon_cpr, odd=odd, ref_lat=ref_lat, ref_lon=ref_lon)
    assert_same_position(ours, (theirs["latitude"], theirs["longitude"]))


# --- Encoder input checks -------------------------------------------------


@pytest.mark.parametrize("tc", [8, 19, 23])
def test_position_encoder_rejects_other_type_codes(tc: int) -> None:
    with pytest.raises(ValueError):
        airborne_position_me(52.0, 4.0, 38000, odd=False, tc=tc)


@pytest.mark.parametrize(
    ("lat", "lon"), [(90.5, 0.0), (-91.0, 0.0), (math.nan, 0.0), (0.0, math.inf)]
)
def test_cpr_encoder_rejects_impossible_positions(lat: float, lon: float) -> None:
    with pytest.raises(ValueError):
        cpr_encode(lat, lon, odd=False)


# --- Zone edges (regression: floor(x / d) and x mod d taken separately) ----


def zone_edge_values(step: float, lo: int, hi: int) -> list[float]:
    """Each multiple of `step` from lo to hi-1, plus the floats either side of it."""
    values = []
    for k in range(lo, hi):
        edge = k * step
        values += [math.nextafter(edge, -math.inf), edge, math.nextafter(edge, math.inf)]
    return values


@pytest.mark.parametrize(
    ("lat", "lon", "odd", "ref_lon"),
    [
        # Found by Hypothesis: the reference had wrapped to -180, the same meridian.
        (0.0, 179.99999999999997, True, -180.0),
        (-78.00000000000001, -5e-324, False, -5e-324),  # ref / dlon underflows to -0.0
        (-54.0, -180.0, True, -180.0),
    ],
)
def test_local_decode_at_zone_edges(lat: float, lon: float, odd: bool, ref_lon: float) -> None:
    lat_cpr, lon_cpr = cpr_encode(lat, lon, odd=odd)
    fix = cpr_local(lat_cpr, lon_cpr, odd=odd, ref_lat=lat, ref_lon=ref_lon)
    assert distance_m(lat, lon, *fix) <= MAX_ERROR_M


def test_round_trips_at_every_zone_edge() -> None:
    # Latitude edges of both zone sizes, against longitudes on the edges of every
    # longitude-zone width from 360/59 to 360/30, and both decoders. Before the
    # fix, 9,771 global and 17,814 local decodes here landed a zone or more away.
    lat_edges = [x for d in (DLAT_EVEN, DLAT_ODD) for x in zone_edge_values(d, -14, 15)]
    lon_edges = [0.0, 3.3, -120.7, 179.99999999999997, -180.0] + [
        x for n in range(30, 60) for x in zone_edge_values(360 / n, -3, 4) if -180 <= x < 180
    ]
    wrong = []
    for lat in (x for x in lat_edges if abs(x) < 80):
        for lon in lon_edges:
            even, odd = encode_pair(lat, lon)
            for odd_newer in (False, True):
                fix = cpr_global(even, odd, odd_newer=odd_newer)
                if fix is not None and distance_m(lat, lon, *fix) > MAX_ERROR_M:
                    wrong.append(("global", lat, lon, odd_newer))
            for is_odd, (lat_cpr, lon_cpr) in ((False, even), (True, odd)):
                fix = cpr_local(lat_cpr, lon_cpr, odd=is_odd, ref_lat=lat, ref_lon=lon)
                if distance_m(lat, lon, *fix) > MAX_ERROR_M:
                    wrong.append(("local", lat, lon, is_odd))
    assert wrong == []


@given(lats, lons, grid_alts, st.booleans(), st.integers(20, 22))
def test_gnss_height_positions_round_trip(lat: float, lon: float, alt: int, odd: bool, tc: int):
    pos = decode_airborne_position(position_msg(lat, lon, odd=odd, alt_ft=alt, tc=tc))
    assert pos == AirbornePosition(tc, None, odd, *cpr_encode(lat, lon, odd=odd), alt_geom_ft=alt)
