"""The aircraft table: fields, counters, the position policy, receiver checks and expiry."""

import math

import pytest

from adsb.decode import decode_message
from adsb.decode.commb import HeadingAndSpeed, TrackAndTurn, VerticalIntention
from adsb.decode.position import AirbornePosition, cpr_global, cpr_local
from adsb.decode.status import OperationalStatus, TargetState
from adsb.demod import Demodulated, Progress
from adsb.encode import encode_all_call, encode_extended_squitter
from adsb.encode.commb import (
    heading_and_speed_mb,
    identification_mb,
    track_and_turn_mb,
    vertical_intention_mb,
)
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me, cpr_encode
from adsb.encode.status import aircraft_status_me, operational_status_me, target_state_me
from adsb.encode.surface import surface_position_me
from adsb.encode.surveillance import encode_ac13, encode_id13, encode_reply
from adsb.encode.velocity import air_velocity_me, ground_velocity_me
from adsb.message import check_message
from adsb.tracker import (
    LOCAL_REF_MAX_AGE_S,
    MAX_REJECTIONS,
    NON_ICAO,
    PAIR_WINDOW_S,
    RECEIVER_REF_MAX_NM,
    Fix,
    Tracker,
    replay,
)
from tests.geo import distance_m

ICAO = 0x4840D6
HOME = (52.0, 4.5)  # a public test location
NEAR = (52.30, 4.80)  # about 21 NM from HOME


def received(msg: int, t_s: float, nbits: int = 112, rssi: float = -20.0) -> Demodulated:
    message = check_message(msg, nbits, frozenset({ICAO}))
    assert message is not None
    return Demodulated(
        sample=round(t_s * 2e6),
        phase=0.0,
        t_s=t_s,
        message=message,
        rssi_dbfs=rssi,
        confidence=10.0,
    )


def feed(
    tracker: Tracker, msg: int, t_s: float, nbits: int = 112, rssi: float = -20.0
) -> Fix | None:
    d = received(msg, t_s, nbits, rssi)
    return tracker.update(d, decode_message(d.message))


def position(lat: float, lon: float, *, odd: bool, alt_ft: float = 38000, icao: int = ICAO) -> int:
    return encode_extended_squitter(icao, airborne_position_me(lat, lon, alt_ft, odd=odd))


def fix_pair(tracker: Tracker, lat: float, lon: float, t_s: float) -> Fix | None:
    """An even frame at t_s and an odd one 0.5 s later, both at (lat, lon)."""
    feed(tracker, position(lat, lon, odd=False), t_s)
    return feed(tracker, position(lat, lon, odd=True), t_s + 0.5)


# --- Fields and counters ----------------------------------------------------


def test_identification_sets_flight_and_category() -> None:
    tracker = Tracker()
    feed(
        tracker, encode_extended_squitter(ICAO, identification_me("KLM1023", tc=4, category=3)), 1.0
    )
    a = tracker.aircraft[ICAO]
    assert (a.callsign, a.category) == ("KLM1023", "A3")


def test_damaged_callsign_is_ignored() -> None:
    tracker = Tracker()
    feed(tracker, encode_extended_squitter(ICAO, identification_me("KLM1023")), 1.0)
    me = identification_me("KLM1023") & ~(0b111111 << 30) | (27 << 30)  # an invalid code
    feed(tracker, encode_extended_squitter(ICAO, me), 2.0)
    assert tracker.aircraft[ICAO].callsign == "KLM1023"


def test_velocity_and_altitude() -> None:
    tracker = Tracker()
    feed(
        tracker,
        encode_extended_squitter(
            ICAO, ground_velocity_me(-8, -159, vrate_fpm=-832, vrate_source="BARO")
        ),
        1.0,
    )
    feed(tracker, position(*NEAR, odd=False, alt_ft=24275), 1.5)
    a = tracker.aircraft[ICAO]
    assert a.gs_kt == pytest.approx(math.hypot(8, 159))
    assert a.track_deg == pytest.approx(182.880, abs=1e-3)
    assert (a.baro_rate_fpm, a.alt_baro_ft) == (-832, 24275)


def test_gnss_vertical_rate_is_not_a_baro_rate() -> None:
    tracker = Tracker()
    feed(
        tracker,
        encode_extended_squitter(
            ICAO, ground_velocity_me(10, 10, vrate_fpm=640, vrate_source="GNSS")
        ),
        1.0,
    )
    assert tracker.aircraft[ICAO].baro_rate_fpm is None


def test_air_velocity_can_carry_a_baro_rate() -> None:
    tracker = Tracker()
    me = air_velocity_me(90.0, 300, airspeed_type="TAS", vrate_fpm=-1024, vrate_source="BARO")
    feed(tracker, encode_extended_squitter(ICAO, me), 1.0)
    assert tracker.aircraft[ICAO].baro_rate_fpm == -1024


def test_messages_and_rssi_as_a_power_average_of_the_last_eight() -> None:
    tracker = Tracker()
    feed(tracker, encode_all_call(ICAO), 1.0, nbits=56, rssi=-10.0)
    feed(tracker, encode_all_call(ICAO), 2.0, nbits=56, rssi=-20.0)
    a = tracker.aircraft[ICAO]
    assert a.messages == 2 and tracker.messages == 2
    assert a.rssi_dbfs == pytest.approx(10 * math.log10((0.1 + 0.01) / 2))
    for k in range(10):
        feed(tracker, encode_all_call(ICAO), 3.0 + k, nbits=56, rssi=-30.0)
    assert a.rssi_dbfs == pytest.approx(-30.0)  # only the last 8 count


def test_df18_with_a_non_icao_address_is_kept_apart() -> None:
    tracker = Tracker()
    me = identification_me("TISB1")
    feed(tracker, encode_extended_squitter(ICAO, me, df=18, ca=1), 1.0)
    assert NON_ICAO | ICAO in tracker.aircraft and ICAO not in tracker.aircraft


# --- Positions ----------------------------------------------------------------


def test_one_frame_gives_no_position() -> None:
    tracker = Tracker()
    assert feed(tracker, position(*NEAR, odd=False), 1.0) is None
    assert tracker.aircraft[ICAO].position is None


def test_a_pair_gives_the_first_fix_from_the_newer_frame() -> None:
    tracker = Tracker()
    fix = fix_pair(tracker, *NEAR, 1.0)
    expected = cpr_global(cpr_encode(*NEAR, odd=False), cpr_encode(*NEAR, odd=True), odd_newer=True)
    assert fix == Fix(*expected, 1.5)
    assert tracker.aircraft[ICAO].position == fix


def test_frames_further_apart_than_the_pair_window_give_nothing() -> None:
    tracker = Tracker()
    feed(tracker, position(*NEAR, odd=False), 1.0)
    assert feed(tracker, position(*NEAR, odd=True), 1.0 + PAIR_WINDOW_S + 0.1) is None


def test_after_the_first_fix_one_frame_is_enough() -> None:
    tracker = Tracker()
    fix_pair(tracker, *NEAR, 1.0)
    later = (NEAR[0] + 0.02, NEAR[1] + 0.03)
    t = 1.5 + PAIR_WINDOW_S + 1  # the odd frame is too old to pair with, so this is local
    fix = feed(tracker, position(*later, odd=False), t)
    assert fix is not None and distance_m(*later, fix.lat_deg, fix.lon_deg) <= 10


def test_local_decoding_needs_a_recent_fix() -> None:
    tracker = Tracker()
    fix_pair(tracker, *NEAR, 1.0)
    assert feed(tracker, position(*NEAR, odd=False), 1.5 + LOCAL_REF_MAX_AGE_S + 1) is None


def test_an_impossible_jump_is_rejected_and_three_reset_the_track() -> None:
    tracker = Tracker()
    first = fix_pair(tracker, *NEAR, 1.0)  # fixed at t = 1.5
    far = (NEAR[0] + 2.0, NEAR[1])  # 120 NM away
    t = 1.5 + PAIR_WINDOW_S + 1  # the old frames can no longer pair
    # One frame at a time: the first decodes locally, the rest pair with each
    # other; each is 120 NM from the fix within seconds, one rejection apiece.
    for k in range(MAX_REJECTIONS - 1):
        assert feed(tracker, position(*far, odd=bool(k % 2)), t + 0.5 * k) is None
        assert tracker.aircraft[ICAO].position == first
    last = MAX_REJECTIONS - 1
    assert feed(tracker, position(*far, odd=bool(last % 2)), t + 0.5 * last) is None
    assert tracker.aircraft[ICAO].position is None  # reset: the next pair starts afresh
    fix = fix_pair(tracker, *far, t + 5)
    assert fix is not None and distance_m(*far, fix.lat_deg, fix.lon_deg) <= 10


def test_positions_beyond_max_range_are_refused() -> None:
    tracker = Tracker(receiver=HOME, max_range_nm=300)
    far = (HOME[0] + 5.5, HOME[1])  # 330 NM north
    assert fix_pair(tracker, *far, 1.0) is None
    assert fix_pair(tracker, *NEAR, 1.0 + PAIR_WINDOW_S + 1) is not None  # no mixed pair


def wrong_global_pair() -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Two frames, from positions about a zone apart near HOME, whose global decode
    is a valid but wrong position. Returns (even position, odd position, decoded)."""
    for k in range(400):
        even_pos = (52.3 + 0.01 * k, 4.8)
        odd_pos = (even_pos[0] - 360 / 59 + 0.003 * k, 4.8)  # one odd zone south
        fix = cpr_global(
            cpr_encode(*even_pos, odd=False), cpr_encode(*odd_pos, odd=True), odd_newer=True
        )
        if fix is not None and distance_m(*odd_pos, *fix) > 1000:
            return even_pos, odd_pos, fix
    raise AssertionError("no wrong pair found")


def test_range_check_refuses_a_wrong_global_first_fix() -> None:
    even_pos, odd_pos, wrong = wrong_global_pair()
    # Without a receiver, the wrong global decode is taken as the first fix ...
    blind = Tracker()
    feed(blind, position(*even_pos, odd=False), 1.0)
    assert feed(blind, position(*odd_pos, odd=True), 1.5) == Fix(*wrong, 1.5)
    # ... but it lies whole zones away, out of range of a receiver near the aircraft.
    checked = Tracker(receiver=odd_pos, max_range_nm=300)
    feed(checked, position(*even_pos, odd=False), 1.0)
    assert feed(checked, position(*odd_pos, odd=True), 1.5) is None


def test_receiver_local_decode_always_agrees_with_a_nearby_global_fix() -> None:
    # Why the planned receiver cross-check was dropped: global and local decodes
    # of a frame share its CPR fractions and pick zones, and a local decode picks
    # the zone nearest its reference. So a global fix within half a zone (180 NM)
    # of the receiver, right or wrong, always matches the receiver-local decode.
    even_pos, odd_pos, wrong = wrong_global_pair()
    receivers = [(wrong[0] + dlat, wrong[1] + dlon) for dlat in (-2, 0, 2) for dlon in (-2, 0, 2)]
    lat_cpr, lon_cpr = cpr_encode(*odd_pos, odd=True)
    for ref in receivers:
        assert distance_m(*ref, *wrong) < 180 * 1852
        local = cpr_local(lat_cpr, lon_cpr, odd=True, ref_lat=ref[0], ref_lon=ref[1])
        assert distance_m(*local, *wrong) < 1.0


# --- Expiry -----------------------------------------------------------------------


def test_aircraft_expire_after_60_s_of_silence() -> None:
    tracker = Tracker(expiry_s=60.0)
    feed(tracker, encode_all_call(ICAO), 1.0, nbits=56)
    tracker.expire(61.0)
    assert ICAO in tracker.aircraft
    tracker.expire(61.001)
    assert ICAO not in tracker.aircraft


# --- Replay: snapshots on message time -------------------------------------------


def test_replay_snapshots_each_interval_of_message_time_and_at_the_end() -> None:
    tracker = Tracker(expiry_s=60.0)
    times = [0.2, 0.9, 1.1, 3.5, 3.6]
    messages = [received(encode_all_call(ICAO), t, nbits=56) for t in times]
    seen: list[tuple[float, int]] = []
    replay(
        messages,
        tracker,
        interval_s=1.0,
        end_s=4.2,
        on_snapshot=lambda now: seen.append((now, tracker.messages)),
    )
    # A snapshot at each whole second passed (holding only earlier messages), then at the end.
    assert seen == [(1.0, 2), (2.0, 3), (3.0, 3), (4.0, 5), (4.2, 5)]


def test_replay_expires_silent_aircraft_before_each_snapshot() -> None:
    tracker = Tracker(expiry_s=1.5)
    messages = [received(encode_all_call(ICAO), 0.1, nbits=56)]
    counts: list[int] = []
    replay(
        messages,
        tracker,
        interval_s=1.0,
        end_s=3.0,
        on_snapshot=lambda now: counts.append(len(tracker.aircraft)),
    )
    assert counts == [1, 0, 0]  # at 1.0 s heard 0.9 s ago; gone by 2.0 s


def test_progress_marks_keep_snapshots_coming_in_a_quiet_spell() -> None:
    # Live, nothing may be heard for seconds; the demodulator's marks still move time on.
    tracker = Tracker(expiry_s=1.5)
    events = [
        received(encode_all_call(ICAO), 0.2, nbits=56),
        received(encode_all_call(ICAO), 0.9, nbits=56),
        Progress(1.05),
        Progress(2.1),
        Progress(3.15),
    ]
    seen: list[tuple[float, int, int]] = []
    replay(
        events,
        tracker,
        interval_s=1.0,
        on_snapshot=lambda now: seen.append((now, tracker.messages, len(tracker.aircraft))),
    )
    # Without an end_s it ends at the last mark; the aircraft expires on time.
    assert seen == [(1.0, 2, 1), (2.0, 2, 1), (3.0, 2, 0), (3.15, 2, 0)]


def test_progress_marks_change_no_snapshot() -> None:
    times = [0.2, 0.9, 1.1, 1.15, 3.5, 3.6, 6.4]
    marks = [0.5, 1.12, 1.2, 2.5, 5.0, 6.4, 7.3]  # each between the messages around it
    messages = [received(encode_all_call(ICAO), t, nbits=56) for t in times]
    events = sorted(
        [*messages, *(Progress(t) for t in marks)],
        key=lambda e: (e.t_s, isinstance(e, Demodulated)),  # a mark at t comes before t
    )

    def snapshots(items: list) -> list[tuple[float, int, int]]:
        tracker = Tracker(expiry_s=2.0)
        seen: list[tuple[float, int, int]] = []
        replay(
            items,
            tracker,
            interval_s=1.0,
            end_s=7.3,
            on_snapshot=lambda now: seen.append((now, tracker.messages, len(tracker.aircraft))),
        )
        return seen

    assert snapshots(events) == snapshots(messages)


def test_replay_hands_on_each_message_with_its_payload_and_fix() -> None:
    # What SBS output needs: every message once, in order, decoded, with the fix it made.
    tracker = Tracker(expiry_s=60.0)
    events = [
        received(encode_all_call(ICAO), 0.2, nbits=56),
        Progress(0.25),
        received(position(*NEAR, odd=False), 0.3),
        received(position(*NEAR, odd=True), 0.8),
    ]
    seen: list[tuple[float, type, Fix | None]] = []
    replay(
        events,
        tracker,
        interval_s=1.0,
        on_snapshot=lambda now: None,
        on_message=lambda d, payload, fix: seen.append((d.t_s, type(payload), fix)),
    )
    assert [(t, kind, fix is None) for t, kind, fix in seen] == [
        (0.2, type(None), True),  # an all-call has no payload
        (0.3, AirbornePosition, True),  # half a pair
        (0.8, AirbornePosition, False),  # the pair is complete
    ]
    assert seen[2][2] == tracker.aircraft[ICAO].position


# --- The receiver as a fallback reference ------------------------------------------


def test_a_stale_track_resumes_from_one_frame_against_the_receiver() -> None:
    tracker = Tracker(receiver=HOME)
    first = fix_pair(tracker, *NEAR, 1.0)
    moved = (NEAR[0] + 0.05, NEAR[1] + 0.05)
    t = first.t_s + LOCAL_REF_MAX_AGE_S + 5  # the last fix is too old to decode against
    fix = feed(tracker, position(*moved, odd=False), t)
    assert fix is not None and distance_m(*moved, fix.lat_deg, fix.lon_deg) <= 10


def test_without_a_receiver_a_stale_track_waits_for_a_pair() -> None:
    tracker = Tracker()
    first = fix_pair(tracker, *NEAR, 1.0)
    assert feed(tracker, position(*NEAR, odd=False), first.t_s + LOCAL_REF_MAX_AGE_S + 5) is None


def test_the_receiver_never_gives_a_first_fix() -> None:
    tracker = Tracker(receiver=HOME)
    assert feed(tracker, position(*NEAR, odd=False), 1.0) is None


def test_the_receiver_is_not_used_for_a_track_far_from_it() -> None:
    # Local decoding is only valid within half a zone (180 NM) of the reference.
    tracker = Tracker(receiver=HOME, max_range_nm=300)
    far = (HOME[0] + RECEIVER_REF_MAX_NM / 60 + 0.2, HOME[1])
    first = fix_pair(tracker, *far, 1.0)
    assert first is not None
    assert feed(tracker, position(*far, odd=False), first.t_s + LOCAL_REF_MAX_AGE_S + 5) is None


# --- Replies with address/parity (stretch goal 2) ------------------------------------


def test_replies_give_altitude_and_squawk_without_ads_b() -> None:
    # An aircraft with no ADS-B: its address confirmed by DF11 squitters, then
    # interrogated for altitude (DF4) and identity (DF5).
    tracker = Tracker()
    feed(tracker, encode_all_call(ICAO), 0.1, nbits=56)
    feed(tracker, encode_reply(4, ICAO, encode_ac13(23_400)), 0.2, nbits=56)
    feed(tracker, encode_reply(5, ICAO, encode_id13("7000")), 0.3, nbits=56)
    a = tracker.aircraft[ICAO]
    assert (a.alt_baro_ft, a.squawk, a.position, a.messages) == (23_400, "7000", None, 3)


def test_the_latest_altitude_wins() -> None:
    # ADS-B and the altitude replies read the same barometric encoder.
    tracker = Tracker()
    feed(tracker, position(*NEAR, odd=False, alt_ft=38_000), 1.0)
    assert tracker.aircraft[ICAO].alt_baro_ft == 38_000
    feed(tracker, encode_reply(20, ICAO, encode_ac13(37_975)), 2.0)
    assert tracker.aircraft[ICAO].alt_baro_ft == 37_975
    feed(tracker, position(*NEAR, odd=True, alt_ft=38_000), 3.0)
    assert tracker.aircraft[ICAO].alt_baro_ft == 38_000


def test_an_unreadable_reply_altitude_changes_nothing() -> None:
    tracker = Tracker()
    feed(tracker, encode_reply(4, ICAO, encode_ac13(23_400)), 0.2, nbits=56)
    feed(tracker, encode_reply(4, ICAO, 1 << (13 - 7)), 0.3, nbits=56)  # M = 1: metres
    assert tracker.aircraft[ICAO].alt_baro_ft == 23_400


def status_messages() -> list[int]:
    """One aircraft's status messages: a 7700 general emergency, the autopilot set
    to 36,000 ft and 90 degrees with QNH 1013.6 hPa, and version 2 integrity."""
    target = TargetState(
        selected_alt_ft=36_000,
        selected_alt_source="MCP/FCU",
        qnh_hpa=800 + 267 * 0.8,
        selected_heading_deg=90.0,
        nac_p=9,
        nic_baro=1,
        sil=3,
        autopilot=True,
        vnav=False,
        alt_hold=True,
        approach=False,
        lnav=True,
        tcas_operational=True,
    )
    operational = OperationalStatus(
        subtype=0,
        version=2,
        nic_supplement_a=0,
        nac_p=10,
        sil=3,
        hrd=0,
        nic_baro=1,
        sil_supplement=0,
        capability_class=0,
        operational_mode=0,
    )
    return [
        encode_extended_squitter(ICAO, me)
        for me in (
            aircraft_status_me(1, "7700"),
            target_state_me(target),
            operational_status_me(operational),
        )
    ]


def test_status_messages_fill_in_emergency_autopilot_and_integrity() -> None:
    tracker = Tracker()
    for t, msg in enumerate(status_messages(), 1):
        feed(tracker, msg, float(t))
    a = tracker.aircraft[ICAO]
    assert (a.emergency, a.squawk) == ("general", "7700")
    assert (a.nav_altitude_mcp_ft, a.nav_altitude_fms_ft) == (36_000, None)
    assert a.nav_qnh_hpa == pytest.approx(1013.6)
    assert a.nav_heading_deg == 90.0
    assert a.nav_modes == ("autopilot", "althold", "lnav", "tcas")
    # Integrity from the last of TC 29 and TC 31: here TC 31's NACp 10.
    assert (a.version, a.nac_p, a.sil, a.nic_baro) == (2, 10, 3, 1)


# --- Comm-B: speeds, heading, wind and temperature (stretch goal 4) -----------------

DECLINATION_DEG = 3.0  # a stand-in for the magnetic model: 3 degrees east everywhere
# Heading 085 true at 460 kt TAS, with 50 kt of wind from 270 (blowing towards 090),
# in air at -50 C: what BDS 5,0 and 6,0 would report.
TRUE_HEADING, TAS, WIND_FROM, WIND_KT, OAT_C = 85.0, 460.0, 270.0, 50.0, -50.0
EAST = TAS * math.sin(math.radians(TRUE_HEADING)) + WIND_KT
NORTH = TAS * math.cos(math.radians(TRUE_HEADING))
GS, TRACK = math.hypot(EAST, NORTH), math.degrees(math.atan2(EAST, NORTH))
MACH = TAS * 1852 / 3600 / math.sqrt(1.4 * 287.05287 * (OAT_C + 273.15))


def comm_b(df: int, mb: int) -> int:
    code = encode_ac13(35_000) if df == 20 else encode_id13("1000")
    return encode_reply(df, ICAO, code, mb=mb)


def track_report(roll_deg: float = 0.5) -> int:
    return comm_b(20, track_and_turn_mb(TrackAndTurn(roll_deg, TRACK, round(GS), 0.0, TAS)))


def heading_report() -> int:
    report = HeadingAndSpeed(TRUE_HEADING - DECLINATION_DEG, 280, MACH, 0, 0)
    return comm_b(21, heading_and_speed_mb(report))


def tracked_with_comm_b(gap_s: float = 0.5, roll_deg: float = 0.5) -> Tracker:
    tracker = Tracker(declination=lambda lat, lon: DECLINATION_DEG)
    fix_pair(tracker, *NEAR, 1.0)  # a position, which the declination needs
    feed(tracker, track_report(roll_deg), 2.0)
    feed(tracker, heading_report(), 2.0 + gap_s)
    return tracker


def test_comm_b_gives_temperature_and_wind() -> None:
    a = tracked_with_comm_b().aircraft[ICAO]
    assert (a.tas_kt, a.ias_kt, a.roll_deg) == (460, 280, pytest.approx(0.5, abs=0.2))
    assert a.mach == pytest.approx(MACH, abs=0.002)
    assert a.mag_heading_deg == pytest.approx(TRUE_HEADING - DECLINATION_DEG, abs=0.1)
    assert a.true_heading_deg == pytest.approx(TRUE_HEADING, abs=0.1)
    # Within what the messages' steps allow: Mach in 0.004s, speeds in 2 kt.
    assert a.oat_c == pytest.approx(OAT_C, abs=3)
    assert a.tat_c == pytest.approx((OAT_C + 273.15) * (1 + 0.2 * MACH**2) - 273.15, abs=3)
    assert a.wind is not None
    assert a.wind.speed_kt == pytest.approx(WIND_KT, abs=4)
    assert a.wind.direction_deg == pytest.approx(WIND_FROM, abs=5)


def test_no_wind_while_turning() -> None:
    a = tracked_with_comm_b(roll_deg=10.0).aircraft[ICAO]
    assert a.wind is None
    assert a.oat_c is not None  # temperature doesn't need a steady heading


def test_reports_too_far_apart_are_not_combined() -> None:
    a = tracked_with_comm_b(gap_s=3.0).aircraft[ICAO]
    assert (a.wind, a.oat_c) == (None, None)


def test_no_wind_without_a_declination() -> None:
    tracker = Tracker()  # no magnetic model: magnetic heading can't be made true
    fix_pair(tracker, *NEAR, 1.0)
    feed(tracker, track_report(), 2.0)
    feed(tracker, heading_report(), 2.5)
    a = tracker.aircraft[ICAO]
    assert (a.wind, a.true_heading_deg) == (None, None)
    assert a.oat_c is not None


def test_comm_b_callsign_and_selected_altitude() -> None:
    tracker = Tracker()
    feed(tracker, comm_b(20, identification_mb("KLM1023")), 1.0)
    intention = VerticalIntention(36_000, None, 1013.2, True, False, False, "mcp_fcu")
    feed(tracker, comm_b(20, vertical_intention_mb(intention)), 2.0)
    a = tracker.aircraft[ICAO]
    assert (a.callsign, a.alt_baro_ft, a.nav_altitude_mcp_ft) == ("KLM1023", 35_000, 36_000)
    assert a.nav_qnh_hpa == pytest.approx(1013.2)
    assert a.nav_modes == ("vnav",)


def test_an_ambiguous_report_is_dropped_without_state() -> None:
    # 300 kt ground speed and 320 kt TAS read as 6,0 too (see test_commb.py).
    tracker = Tracker()
    feed(tracker, comm_b(20, track_and_turn_mb(TrackAndTurn(None, None, 300, None, 320))), 1.0)
    a = tracker.aircraft[ICAO]
    assert (a.tas_kt, a.mach, a.alt_baro_ft) == (None, None, 35_000)


# --- Surface positions (TC 5-8) -------------------------------------------------------

AIRPORT = (52.3105, 4.7683)  # a public test location on the ground


def surface(lat: float, lon: float, *, odd: bool, gs_kt=None, track_deg=None) -> int:
    me = surface_position_me(lat, lon, odd=odd, gs_kt=gs_kt, track_deg=track_deg)
    return encode_extended_squitter(ICAO, me, ca=4)


def surface_pair(tracker: Tracker, lat: float, lon: float, t_s: float) -> Fix | None:
    feed(tracker, surface(lat, lon, odd=False, gs_kt=12.0, track_deg=90.0), t_s)
    return feed(tracker, surface(lat, lon, odd=True, gs_kt=12.0, track_deg=90.0), t_s + 1.0)


def test_a_surface_pair_resolved_by_the_receiver_gives_a_fix() -> None:
    tracker = Tracker(receiver=HOME)
    fix = surface_pair(tracker, *AIRPORT, 1.0)
    assert fix is not None and distance_m(*AIRPORT, fix.lat_deg, fix.lon_deg) < 3
    a = tracker.aircraft[ICAO]
    assert (a.on_ground, a.gs_kt, a.track_deg) == (True, 12.0, 90.0)


def test_without_a_reference_a_surface_pair_gives_no_fix() -> None:
    # A surface pair is ambiguous by multiples of 90 degrees; pyModeS also gives none.
    tracker = Tracker()
    assert surface_pair(tracker, *AIRPORT, 1.0) is None
    assert tracker.aircraft[ICAO].on_ground is True


def test_a_landing_aircraft_s_own_last_fix_resolves_its_surface_pair() -> None:
    tracker = Tracker()  # no receiver: the last airborne fix is the reference
    short_final = (AIRPORT[0] + 0.03, AIRPORT[1])  # 1.8 NM short of the airport
    assert fix_pair(tracker, *short_final, 1.0) is not None
    fix = surface_pair(tracker, *AIRPORT, 60.0)
    assert fix is not None and distance_m(*AIRPORT, fix.lat_deg, fix.lon_deg) < 3


def test_after_a_surface_fix_one_frame_is_enough() -> None:
    tracker = Tracker(receiver=HOME)
    assert surface_pair(tracker, *AIRPORT, 1.0) is not None
    moved = (AIRPORT[0], AIRPORT[1] + 0.001)  # 68 m east, 5 s on
    fix = feed(tracker, surface(*moved, odd=False), 7.0)
    assert fix is not None and distance_m(*moved, fix.lat_deg, fix.lon_deg) < 3


def test_surface_and_airborne_frames_never_pair() -> None:
    tracker = Tracker(receiver=HOME)
    feed(tracker, position(*AIRPORT, odd=False), 1.0)
    assert feed(tracker, surface(*AIRPORT, odd=True), 2.0) is None
    assert feed(tracker, position(*AIRPORT, odd=True), 3.0) is not None  # its own pair


def test_airborne_messages_say_the_aircraft_is_off_the_ground() -> None:
    tracker = Tracker(receiver=HOME)
    surface_pair(tracker, *AIRPORT, 1.0)
    feed(tracker, encode_extended_squitter(ICAO, ground_velocity_me(100, 50, vrate_fpm=1500)), 5.0)
    assert tracker.aircraft[ICAO].on_ground is False


# --- GNSS altitude and vertical rate (readsb's alt_geom, geom_rate) ---------------------


def velocity(diff_ft=None, *, vrate_fpm=-832, source="GNSS") -> int:
    me = ground_velocity_me(
        -8, -159, vrate_fpm=vrate_fpm, vrate_source=source, gnss_minus_baro_ft=diff_ft
    )
    return encode_extended_squitter(ICAO, me)


def test_a_gnss_vertical_rate_is_the_geometric_rate() -> None:
    tracker = Tracker()
    feed(tracker, velocity(vrate_fpm=-832, source="GNSS"), 1.0)
    a = tracker.aircraft[ICAO]
    assert (a.geom_rate_fpm, a.baro_rate_fpm) == (-832, None)
    feed(tracker, velocity(vrate_fpm=640, source="BARO"), 2.0)
    assert (a.geom_rate_fpm, a.baro_rate_fpm) == (-832, 640)


def test_gnss_altitude_is_baro_altitude_plus_the_difference() -> None:
    # As readsb derives it, from a difference at most 30 s old.
    tracker = Tracker()
    fix_pair(tracker, *NEAR, 1.0)  # 38,000 ft
    feed(tracker, velocity(250), 2.0)
    a = tracker.aircraft[ICAO]
    assert a.alt_geom_ft(2.0) == 38_250
    assert a.alt_geom_ft(32.0) == 38_250
    assert a.alt_geom_ft(32.1) is None  # the difference has gone stale


def test_no_gnss_altitude_without_both_parts_or_on_the_ground() -> None:
    tracker = Tracker(receiver=HOME)
    feed(tracker, velocity(250), 1.0)
    assert tracker.aircraft[ICAO].alt_geom_ft(1.0) is None  # no barometric altitude yet
    surface_pair(tracker, *AIRPORT, 2.0)
    assert tracker.aircraft[ICAO].alt_geom_ft(3.0) is None


def gnss_position(lat: float, lon: float, *, odd: bool, height_ft: int) -> int:
    """An airborne position with GNSS height (TC 20) in place of barometric altitude."""
    return encode_extended_squitter(ICAO, airborne_position_me(lat, lon, height_ft, odd=odd, tc=20))


def test_a_gnss_height_position_gives_a_fix_and_the_geometric_altitude() -> None:
    tracker = Tracker()
    feed(tracker, gnss_position(*NEAR, odd=False, height_ft=38_500), 1.0)
    fix = feed(tracker, gnss_position(*NEAR, odd=True, height_ft=38_500), 1.5)
    a = tracker.aircraft[ICAO]
    assert fix is not None and a.alt_baro_ft is None
    assert a.alt_geom_ft(2.0) == 38_500
    assert a.alt_geom_ft(31.6) is None  # stale after 30 s, as readsb's


def test_the_newer_of_gnss_height_and_baro_plus_difference_wins() -> None:
    tracker = Tracker()
    fix_pair(tracker, *NEAR, 1.0)  # baro 38,000 ft at 1.0 and 1.5 s
    feed(tracker, velocity(250), 2.0)  # GNSS 250 ft above baro
    a = tracker.aircraft[ICAO]
    assert a.alt_geom_ft(2.0) == 38_250  # derived
    feed(tracker, gnss_position(*NEAR, odd=False, height_ft=38_300), 3.0)
    assert a.alt_geom_ft(3.0) == 38_300  # the GNSS height is newer than the baro altitude
    fix_pair(tracker, *NEAR, 4.0)  # a newer baro altitude
    assert a.alt_geom_ft(5.0) == 38_250
    assert a.fresh_gnss_minus_baro(5.0) == 250 and a.fresh_gnss_minus_baro(32.1) is None
