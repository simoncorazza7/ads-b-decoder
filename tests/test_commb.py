"""Comm-B (DF20/21): which register a reply carries, and BDS 2,0, 4,0, 5,0 and 6,0
(stretch goal 4), against pyModeS's inference and decoders."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pyModeS.decoder.bds._infer import infer as referee_infer
from pyModeS.decoder.bds.bds20 import decode_bds20
from pyModeS.decoder.bds.bds40 import decode_bds40
from pyModeS.decoder.bds.bds50 import decode_bds50
from pyModeS.decoder.bds.bds60 import decode_bds60

from adsb.bits import bits
from adsb.decode import decode_message
from adsb.decode.commb import (
    CommB,
    CommBIdentification,
    HeadingAndSpeed,
    Known,
    TrackAndTurn,
    VerticalIntention,
    candidates,
    decode_heading_and_speed,
    decode_identification,
    decode_track_and_turn,
    decode_vertical_intention,
    resolve,
)
from adsb.decode.surveillance import Identity, ReplyAltitude
from adsb.demod import demodulate_chunks
from adsb.encode.commb import (
    heading_and_speed_mb,
    identification_mb,
    track_and_turn_mb,
    vertical_intention_mb,
)
from adsb.encode.surveillance import encode_ac13, encode_id13, encode_reply
from adsb.io import read_chunks
from adsb.message import KnownAddresses, check_message

ROOT = Path(__file__).resolve().parents[1]
ICAO = 0x4840D6
MANY = settings(max_examples=2000, deadline=None)
MB_56 = st.integers(0, (1 << 56) - 1)


def maybe(strategy: st.SearchStrategy) -> st.SearchStrategy:
    return st.one_of(st.none(), strategy)


# Each register's fields on the message's own steps (see decode/commb.py).
track_and_turn = st.builds(
    TrackAndTurn,
    roll_deg=maybe(st.integers(-511, 511).map(lambda r: r * 45.0 / 256.0)),
    true_track_deg=maybe(st.integers(-1024, 1023).map(lambda r: (r * 90.0 / 512.0) % 360.0)),
    gs_kt=maybe(st.integers(0, 1023).map(lambda r: r * 2)),
    track_rate_deg_s=maybe(st.integers(-511, 511).map(lambda r: r * 8.0 / 256.0)),
    tas_kt=maybe(st.integers(0, 1023).map(lambda r: r * 2)),
)
heading_and_speed = st.builds(
    HeadingAndSpeed,
    mag_heading_deg=maybe(st.integers(-1024, 1023).map(lambda r: (r * 90.0 / 512.0) % 360.0)),
    ias_kt=maybe(st.integers(0, 1023)),
    mach=maybe(st.integers(0, 1023).map(lambda r: r * 2.048 / 512.0)),
    baro_rate_fpm=maybe(st.integers(-511, 511).map(lambda r: r * 32)),
    inertial_rate_fpm=maybe(st.integers(-511, 511).map(lambda r: r * 32)),
)


@st.composite
def vertical_intentions(draw: st.DrawFn) -> VerticalIntention:
    modes_valid = draw(st.booleans())  # one status bit covers all three modes

    def mode() -> bool | None:
        return draw(st.booleans()) if modes_valid else None

    return VerticalIntention(
        selected_alt_mcp_ft=draw(maybe(st.integers(0, 4095).map(lambda r: r * 16))),
        selected_alt_fms_ft=draw(maybe(st.integers(0, 4095).map(lambda r: r * 16))),
        qnh_hpa=draw(maybe(st.integers(0, 4095).map(lambda r: r * 0.1 + 800.0))),
        vnav=mode(),
        alt_hold=mode(),
        approach=mode(),
        target_alt_source=draw(
            maybe(st.sampled_from(["unknown", "aircraft_altitude", "mcp_fcu", "fms"]))
        ),
    )


vertical_intention = vertical_intentions()
callsigns = st.text("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=1, max_size=8)

# Real-looking MBs of every kind, sometimes with a few bits flipped.
any_mb = st.one_of(
    MB_56,
    track_and_turn.map(track_and_turn_mb),
    heading_and_speed.map(heading_and_speed_mb),
    vertical_intention.map(vertical_intention_mb),
    callsigns.map(identification_mb),
)
flipped_mb = st.tuples(any_mb, st.lists(st.integers(0, 55), max_size=3)).map(
    lambda t: t[0] ^ sum(1 << b for b in set(t[1]))
)


# --- Which register? -------------------------------------------------------------------


@MANY
@given(flipped_mb)
def test_candidates_are_pymodes(mb: int) -> None:
    assert candidates(mb) == referee_infer(mb, 20)


known_states = st.builds(
    Known,
    gs_kt=maybe(st.floats(0, 600)),
    track_deg=maybe(st.floats(0, 360, exclude_max=True)),
    tas_kt=maybe(st.floats(0, 600)),
    mag_heading_deg=maybe(st.floats(0, 360, exclude_max=True)),
    ias_kt=maybe(st.floats(0, 500)),
    mach=maybe(st.floats(0, 1)),
)


@MANY
@given(flipped_mb, known_states)
def test_candidates_ranked_with_known_state_are_pymodes(mb: int, known: Known) -> None:
    assert candidates(mb, known) == referee_infer(mb, 20, known=known.as_pymodes())


def test_an_explicit_register_wins() -> None:
    assert resolve(identification_mb("KLM1023"), None) == CommBIdentification("KLM1023")


# Ground speed 300 kt and TAS 320 kt, nothing else: 6,0 reads the same bits as Mach
# 0.6 and an inertial vertical rate of 5,120 ft/min, both plausible too.
AMBIGUOUS = track_and_turn_mb(TrackAndTurn(None, None, 300, None, 320))


def test_track_or_heading_is_settled_by_what_is_known() -> None:
    assert candidates(AMBIGUOUS) == ["5,0", "6,0"]
    assert resolve(AMBIGUOUS, None) is None  # nothing known: dropped
    assert isinstance(resolve(AMBIGUOUS, Known(gs_kt=300.0, tas_kt=320.0)), TrackAndTurn)
    assert isinstance(resolve(AMBIGUOUS, Known(mach=0.6)), HeadingAndSpeed)
    # Equally good matches settle nothing (the Mach exactly as the bits decode).
    assert resolve(AMBIGUOUS, Known(gs_kt=300.0, mach=150 * 2.048 / 512.0)) is None


def test_nothing_plausible_is_dropped() -> None:
    assert resolve(0, None) is None


# --- The registers' fields -------------------------------------------------------------


@MANY
@given(track_and_turn)
def test_track_and_turn_round_trips_and_matches_pymodes(report: TrackAndTurn) -> None:
    mb = track_and_turn_mb(report)
    assert decode_track_and_turn(mb) == report
    theirs = decode_bds50(mb)
    assert theirs.get("roll") == report.roll_deg
    assert theirs.get("true_track") == report.true_track_deg
    assert theirs.get("groundspeed") == report.gs_kt
    assert theirs.get("track_rate") == report.track_rate_deg_s
    assert theirs.get("true_airspeed") == report.tas_kt


@MANY
@given(heading_and_speed)
def test_heading_and_speed_round_trips_and_matches_pymodes(report: HeadingAndSpeed) -> None:
    mb = heading_and_speed_mb(report)
    assert decode_heading_and_speed(mb) == report
    theirs = decode_bds60(mb)
    assert theirs.get("magnetic_heading") == report.mag_heading_deg
    assert theirs.get("indicated_airspeed") == report.ias_kt
    assert theirs.get("mach") == report.mach
    assert theirs.get("baro_vertical_rate") == report.baro_rate_fpm
    assert theirs.get("inertial_vertical_rate") == report.inertial_rate_fpm


@MANY
@given(vertical_intention)
def test_vertical_intention_round_trips_and_matches_pymodes(report: VerticalIntention) -> None:
    mb = vertical_intention_mb(report)
    assert decode_vertical_intention(mb) == report
    theirs = decode_bds40(mb)
    assert theirs.get("selected_altitude_mcp") == report.selected_alt_mcp_ft
    assert theirs.get("selected_altitude_fms") == report.selected_alt_fms_ft
    assert theirs.get("baro_pressure_setting") == report.qnh_hpa
    assert theirs.get("vnav_mode") == report.vnav
    assert theirs.get("altitude_hold_mode") == report.alt_hold
    assert theirs.get("approach_mode") == report.approach
    assert theirs.get("target_altitude_source") == report.target_alt_source


@given(callsigns)
def test_identification_round_trips_and_matches_pymodes(callsign: str) -> None:
    mb = identification_mb(callsign)
    assert decode_identification(mb) == callsign
    assert decode_bds20(mb)["callsign"] == callsign


# --- Messages --------------------------------------------------------------------------


def test_comm_b_replies_keep_their_altitude_or_identity() -> None:
    mb = identification_mb("KLM1023")
    df20 = check_message(encode_reply(20, ICAO, encode_ac13(38_000), mb=mb), 112, {ICAO})
    df21 = check_message(encode_reply(21, ICAO, encode_id13("7000"), mb=mb), 112, {ICAO})
    assert decode_message(df20) == CommB(ReplyAltitude(38_000), mb)
    assert decode_message(df21) == CommB(Identity("7000"), mb)
    assert bits(df20.raw, 112, 33, 88) == mb


def test_candidates_for_modes1_bin_are_pymodes() -> None:
    path = ROOT / "data" / "modes1.bin"
    if not path.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it as data/README.md describes")
    seen = 0
    for d in demodulate_chunks(read_chunks(path), KnownAddresses()):
        if d.message.df in (20, 21):
            mb = bits(d.message.raw, 112, 33, 88)
            assert candidates(mb) == referee_infer(mb, 20)
            seen += 1
    assert seen >= 20
