"""AVR lines, decoded summaries, aircraft.json and the terminal table."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import adsb
from adsb.decode import decode_extended_squitter, decode_message
from adsb.decode.status import OperationalStatus, TargetState
from adsb.demod import Demodulated
from adsb.encode import encode_extended_squitter
from adsb.encode.commb import identification_mb
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.encode.status import aircraft_status_me, operational_status_me, target_state_me
from adsb.encode.surveillance import encode_ac13, encode_id13, encode_reply
from adsb.encode.velocity import ground_velocity_me
from adsb.message import check_message, from_hex
from adsb.output import (
    HISTORY_SIZE,
    History,
    LiveMonitor,
    Pacer,
    aircraft_json,
    avr_line,
    describe,
    process_memory_mb,
    receiver_json,
    render_table,
    write_json_atomic,
)
from adsb.tracker import Aircraft, Fix, Tracker
from tests.vectors import DF11_ACQ, IDENT_KLM1023, POS_EVEN, VEL_AIR, VEL_GROUND


def demodulated(msg_hex: str, *, corrected_bit: int | None = None) -> Demodulated:
    message = check_message(*from_hex(msg_hex), frozenset())
    assert message is not None
    if corrected_bit is not None:
        message = message.__class__(**{**message.__dict__, "corrected_bit": corrected_bit})
    return Demodulated(
        sample=24_690, phase=0.25, t_s=0.012345, message=message, rssi_dbfs=-12.34, confidence=20.0
    )


@pytest.mark.parametrize("msg_hex", [IDENT_KLM1023.msg_hex, DF11_ACQ.msg_hex])
def test_avr_line_is_star_hex_semicolon(msg_hex: str) -> None:
    assert avr_line(demodulated(msg_hex).message) == f"*{msg_hex};"


@pytest.mark.parametrize(
    ("msg_hex", "expected"),
    [
        (IDENT_KLM1023.msg_hex, "DF17 4840D6 ident KLM1023 A0"),
        (POS_EVEN.msg_hex, "DF17 40621D position even 38000 ft cpr 93000,51372"),
        (VEL_GROUND.msg_hex, "DF17 485020 velocity gs 159.2 kt track 182.9 vrate -832 ft/min GNSS"),
        (VEL_AIR.msg_hex, "DF17 A05F21 velocity heading 244.0 TAS 375 kt vrate -2304 ft/min BARO"),
        (DF11_ACQ.msg_hex, "DF11 484FDE all-call"),
    ],
)
def test_describe(msg_hex: str, expected: str) -> None:
    d = demodulated(msg_hex)
    line = describe(d, decode_extended_squitter(d.message))
    assert line == f"t=0.012345 s  rssi -12.3 dBFS  {expected}"


def test_describe_flags_a_corrected_bit() -> None:
    d = demodulated(IDENT_KLM1023.msg_hex, corrected_bit=70)
    assert describe(d, decode_extended_squitter(d.message)).endswith("(fixed bit 70)")


# --- aircraft.json and the terminal table ------------------------------------


def tracked() -> tuple[Tracker, int]:
    """One aircraft heard by identification, velocity and a position pair."""
    icao = 0x4840D6
    tracker = Tracker()
    messages = [
        (
            encode_extended_squitter(icao, identification_me("KLM1023", tc=4, category=3)),
            1.0,
            -10.0,
        ),
        (
            encode_extended_squitter(
                icao, ground_velocity_me(-8, -159, vrate_fpm=-832, vrate_source="BARO")
            ),
            1.2,
            -10.0,
        ),
        (
            encode_extended_squitter(icao, airborne_position_me(52.3, 4.8, 38000, odd=False)),
            1.4,
            -10.0,
        ),
        (
            encode_extended_squitter(icao, airborne_position_me(52.3, 4.8, 38000, odd=True)),
            1.9,
            -10.0,
        ),
    ]
    for msg, t, rssi in messages:
        message = check_message(msg, 112, frozenset())
        d = Demodulated(
            sample=round(t * 2e6), phase=0.0, t_s=t, message=message, rssi_dbfs=rssi, confidence=1.0
        )
        tracker.update(d, decode_extended_squitter(message))
    return tracker, icao


def test_aircraft_json_uses_readsb_fields_and_formats() -> None:
    tracker, _ = tracked()
    data = aircraft_json(tracker, now_s=3.25)
    assert data["now"] == 3.25 and data["messages"] == 4
    (a,) = data["aircraft"]
    assert list(a) == [
        "hex",
        "flight",
        "alt_baro",
        "gs",
        "track",
        "baro_rate",
        "category",
        "lat",
        "lon",
        "nic",
        "rc",
        "seen_pos",
        "version",
        "nac_p",
        "nac_v",
        "sil",
        "sil_type",
        "messages",
        "seen",
        "rssi",
    ]
    assert a["hex"] == "4840d6"
    assert a["flight"] == "KLM1023 "  # padded to 8, as readsb does
    assert (a["alt_baro"], a["baro_rate"], a["category"]) == (38000, -832, "A3")
    assert a["gs"] == 159.2 and a["track"] == 182.88  # 1 and 2 decimals
    assert a["lat"] == round(a["lat"], 6) and abs(a["lat"] - 52.3) < 1e-4
    assert (a["seen_pos"], a["seen"], a["messages"], a["rssi"]) == (1.35, 1.4, 4, -10.0)
    # With no operational status, readsb takes an ADS-B aircraft to be version 0
    # and reads NACp and SIL from its position's type code (TC 11: NIC 8, 0.1 NM).
    assert (a["nic"], a["rc"], a["version"], a["nac_p"], a["nac_v"]) == (8, 186, 0, 8, 0)
    assert (a["sil"], a["sil_type"]) == (2, "unknown")


def test_aircraft_json_leaves_out_what_is_unknown() -> None:
    tracker = Tracker()
    message = check_message(int(DF11_ACQ.msg_hex, 16), 56, frozenset())
    tracker.update(Demodulated(2_000_000, 0.0, 1.0, message, -15.0, 1.0), None)
    (a,) = aircraft_json(tracker, now_s=2.0)["aircraft"]
    assert a == {"hex": "484fde", "messages": 1, "seen": 1.0, "rssi": -15.0}


def test_non_icao_addresses_get_a_tilde() -> None:
    from adsb.tracker import NON_ICAO, Aircraft

    tracker = Tracker()
    tracker.aircraft[NON_ICAO | 0xABCDEF] = Aircraft(
        key=NON_ICAO | 0xABCDEF, last_seen_s=1.0, messages=1
    )
    (a,) = aircraft_json(tracker, now_s=1.0)["aircraft"]
    assert a["hex"] == "~abcdef"


def test_json_text_has_one_aircraft_per_line(tmp_path) -> None:
    tracker, _ = tracked()
    path = tmp_path / "aircraft.json"
    write_json_atomic(path, aircraft_json(tracker, now_s=3.0))
    text = path.read_text(encoding="utf-8")
    assert json.loads(text) == aircraft_json(tracker, now_s=3.0)
    assert text.splitlines()[1].startswith('{"hex":"4840d6"')
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left behind


def test_atomic_write_retries_while_a_reader_holds_the_file(tmp_path, monkeypatch) -> None:
    # On Windows, os.replace fails if another process has the target open.
    import os

    calls = []
    real_replace = os.replace

    def flaky_replace(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError("in use")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    path = tmp_path / "aircraft.json"
    write_json_atomic(path, {"now": 1.0, "messages": 0, "aircraft": []})
    assert len(calls) == 3 and json.loads(path.read_text(encoding="utf-8"))["now"] == 1.0


def test_table_lists_each_aircraft() -> None:
    tracker, _ = tracked()
    lines = render_table(tracker, now_s=3.0).splitlines()
    assert lines[0].split()[:4] == ["HEX", "FLIGHT", "ALT", "GS"]
    assert lines[2].split()[:4] == ["4840D6", "KLM1023", "38000", "159"]


# --- receiver.json and real-time pacing (M7) ------------------------------------------


def test_receiver_json_gives_the_refresh_interval_and_location() -> None:
    data = receiver_json((52.0, 4.5), 1.0)
    # dump1090-fa's keys, in its order; history: how many history_N.json files there are.
    assert list(data) == ["version", "refresh", "history", "lat", "lon"]
    assert data["version"] == f"adsb {adsb.__version__}"
    assert (data["refresh"], data["history"], data["lat"], data["lon"]) == (1000, 0, 52.0, 4.5)
    assert receiver_json(None, 1.0, history=7)["history"] == 7


def test_history_is_kept_every_30_s_in_a_ring_of_120() -> None:
    # dump1090-fa (dump1090.c backgroundTasks): one at the first update, then one 30 s
    # after the last, in history_0.json to history_119.json, round and round.
    history = History()
    kept = []
    for second in range(1, 3700):
        index = history.snapshot(float(second))
        if index is not None:
            kept.append((second, index, history.count))
    assert kept[:3] == [(1, 0, 1), (31, 1, 2), (61, 2, 3)]
    assert kept[HISTORY_SIZE - 1] == (3571, 119, 120)
    assert kept[HISTORY_SIZE] == (3601, 0, 120)  # an hour on, the oldest is replaced


def test_receiver_json_without_a_location_has_none() -> None:
    data = receiver_json(None, 0.5)
    assert list(data) == ["version", "refresh", "history"] and data["refresh"] == 500


class FakeClock:
    def __init__(self, start: float) -> None:
        self.t = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def test_pacer_holds_file_time_to_the_wall_clock() -> None:
    clock = FakeClock(100.0)
    pacer = Pacer(clock=clock.now, sleep=clock.sleep)  # file time 0 is wall time 100
    clock.t += 0.3  # a second of file takes 0.3 s to decode
    pacer.wait_until(1.0)
    assert clock.sleeps == [pytest.approx(0.7)]
    assert clock.t == pytest.approx(101.0)


def test_pacer_never_sleeps_when_running_behind() -> None:
    clock = FakeClock(0.0)
    pacer = Pacer(clock=clock.now, sleep=clock.sleep)
    clock.t += 2.5
    pacer.wait_until(2.0)
    assert clock.sleeps == []


def test_pacer_can_start_part_way_into_a_file() -> None:
    clock = FakeClock(10.0)
    pacer = Pacer(start_file_s=30.0, clock=clock.now, sleep=clock.sleep)
    pacer.wait_until(31.0)
    assert clock.sleeps == [pytest.approx(1.0)]


# --- Live input (M8) ------------------------------------------------------------------


def heard_tracker(times: list[float]) -> Tracker:
    tracker = Tracker()
    for t in times:
        d = demodulated(IDENT_KLM1023.msg_hex)
        d = d.__class__(**{**d.__dict__, "t_s": t})
        tracker.update(d, decode_extended_squitter(d.message))
    return tracker


def test_live_aircraft_json_gives_now_as_wall_clock_time() -> None:
    tracker = heard_tracker([1.0, 2.0])
    file_time = aircraft_json(tracker, 3.0)
    live = aircraft_json(tracker, 3.0, epoch_s=1_790_000_000.0)
    assert live["now"] == 1_790_000_003.0
    assert live["aircraft"] == file_time["aircraft"]  # seen, seen_pos: still relative


def test_live_monitor_reports_each_minute_of_signal() -> None:
    clock = FakeClock(1000.0)
    monitor = LiveMonitor(epoch_s=1000.0, clock=clock.now, memory_mb=lambda: None)
    tracker = heard_tracker([5.0, 6.0, 7.0])
    clock.t = 1030.5
    assert monitor.lines(tracker, 30.0) == []
    clock.t = 1060.5
    (line,) = monitor.lines(tracker, 60.0)
    assert "3 messages in the last 60 s" in line and "1 aircraft" in line
    assert "0.5 s behind" in line
    tracker = heard_tracker([5.0, 6.0, 7.0, 70.0])  # one more message by 120 s
    clock.t = 1120.5
    (line,) = monitor.lines(tracker, 120.0)
    assert "1 messages in the last 60 s" in line


def test_live_monitor_warns_when_falling_behind_at_most_once_a_minute() -> None:
    clock = FakeClock(1000.0)
    monitor = LiveMonitor(epoch_s=1000.0, clock=clock.now, memory_mb=lambda: None)
    tracker = Tracker()
    clock.t = 1008.0  # sample time 1 s was received 7 s ago
    (warning,) = monitor.lines(tracker, 1.0)
    assert "7.0 s behind" in warning and "dropped" in warning
    clock.t = 1030.0
    assert monitor.lines(tracker, 2.0) == []  # still behind, but warned 22 s ago
    clock.t = 1070.0
    assert any("behind" in line for line in monitor.lines(tracker, 3.0))


def test_live_monitor_reports_memory_in_use() -> None:
    clock = FakeClock(1060.0)
    monitor = LiveMonitor(epoch_s=1000.0, clock=clock.now, memory_mb=lambda: 123.4)
    (line,) = monitor.lines(Tracker(), 60.0)
    assert line.endswith(", 123 MB in use")


def test_live_monitor_reports_blocks_the_dongle_dropped() -> None:
    # Reading the RTL-SDR directly (adsb/rtlsdr.py), blocks are dropped if decoding lags.
    clock = FakeClock(1060.0)
    dropped = iter([3, 3])
    monitor = LiveMonitor(
        epoch_s=1000.0,
        clock=clock.now,
        memory_mb=lambda: 123.4,
        dropped_blocks=lambda: next(dropped),
    )
    (line,) = monitor.lines(Tracker(), 60.0)
    assert line.endswith(", 123 MB in use, 3 blocks dropped")
    clock.t = 1120.0
    (line,) = monitor.lines(Tracker(), 120.0)
    assert line.endswith(", 0 blocks dropped")  # in the last minute, like the messages


def test_process_memory_is_measured_where_it_can_be() -> None:
    memory = process_memory_mb()
    if sys.platform == "win32" or Path("/proc/self/status").is_file():
        assert memory is not None and 10 < memory < 100_000


# --- Replies with address/parity (stretch goal 2) ------------------------------------


def replied_tracker() -> Tracker:
    tracker = Tracker()
    for df, code in ((4, encode_ac13(23_400)), (5, encode_id13("7000"))):
        message = check_message(encode_reply(df, 0x4840D6, code), 56, frozenset({0x4840D6}))
        d = Demodulated(1000, 0.0, 1.0, message, -20.0, 10.0)
        tracker.update(d, decode_message(message))
    return tracker


def test_aircraft_json_gives_the_squawk_as_readsb_does() -> None:
    (entry,) = aircraft_json(replied_tracker(), 2.0)["aircraft"]
    assert entry["squawk"] == "7000" and entry["alt_baro"] == 23_400
    assert list(entry)[:3] == ["hex", "alt_baro", "squawk"]


def test_table_shows_the_squawk() -> None:
    lines = render_table(replied_tracker(), 2.0).splitlines()
    assert "SQWK" in lines[0] and "7000" in lines[2]


@pytest.mark.parametrize(
    ("df", "code", "expected"),
    [(4, encode_ac13(23_400), "altitude 23400 ft"), (5, encode_id13("7000"), "squawk 7000")],
)
def test_reply_summaries(df: int, code: int, expected: str) -> None:
    message = check_message(encode_reply(df, 0x4840D6, code), 56, frozenset({0x4840D6}))
    d = Demodulated(1000, 0.0, 1.0, message, -20.0, 10.0)
    assert describe(d, decode_message(message)).endswith(f"DF{df} 4840D6 {expected}")


ICAO = 0x4840D6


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


def status_tracker() -> Tracker:
    tracker = Tracker()
    for t, msg in enumerate(status_messages(), 1):
        message = check_message(msg, 112, frozenset())
        d = Demodulated(1000 * t, 0.0, float(t), message, -20.0, 10.0)
        tracker.update(d, decode_message(message))
    return tracker


def test_aircraft_json_gives_status_fields_in_readsbs_order() -> None:
    (entry,) = aircraft_json(status_tracker(), 4.0)["aircraft"]
    assert list(entry) == [
        "hex",
        "squawk",
        "emergency",
        "nav_qnh",
        "nav_altitude_mcp",
        "nav_heading",
        "nav_modes",
        "version",
        "nic_baro",
        "nac_p",
        "sil",
        "sil_type",
        "gva",
        "sda",
        "messages",
        "seen",
        "rssi",
    ]
    assert (entry["squawk"], entry["emergency"]) == ("7700", "general")
    assert (entry["nav_qnh"], entry["nav_altitude_mcp"], entry["nav_heading"]) == (
        1013.6,
        36_000,
        90.0,
    )
    assert entry["nav_modes"] == ["autopilot", "althold", "lnav", "tcas"]
    assert (entry["version"], entry["nic_baro"], entry["nac_p"], entry["sil"]) == (2, 1, 10, 3)
    assert (entry["sil_type"], entry["gva"], entry["sda"]) == ("perhour", 0, 0)


def test_status_summaries() -> None:
    lines = []
    for t, msg in enumerate(status_messages(), 1):
        message = check_message(msg, 112, frozenset())
        d = Demodulated(1000 * t, 0.0, float(t), message, -20.0, 10.0)
        lines.append(describe(d, decode_message(message)))
    assert lines[0].endswith("status: emergency general, squawk 7700")
    assert lines[1].endswith("target state: 36000 ft (MCP/FCU), heading 90.0, QNH 1013.6 hPa")
    assert lines[2].endswith("operational status: version 2, NACp 10, SIL 3")


# --- Comm-B (stretch goal 4) --------------------------------------------------------


def test_aircraft_json_gives_comm_b_fields_in_readsbs_order() -> None:
    from tests.test_tracker import tracked_with_comm_b

    (entry,) = aircraft_json(tracked_with_comm_b(), 3.0)["aircraft"]
    keys = list(entry)
    comm_b = ["ias", "tas", "mach", "wd", "ws", "oat", "tat"]
    comm_b += ["track_rate", "roll", "mag_heading", "true_heading"]
    assert keys[: 2 + len(comm_b)] == ["hex", "alt_baro", *comm_b]
    assert (entry["ias"], entry["tas"]) == (280, 460)
    assert isinstance(entry["wd"], int) and isinstance(entry["oat"], int)
    assert abs(entry["ws"] - 50) <= 4 and abs(entry["wd"] - 270) <= 5
    assert abs(entry["oat"] - -50) <= 3
    assert entry["mach"] == round(entry["mach"], 3)


@pytest.mark.parametrize(
    ("df", "mb", "expected"),
    [
        (20, identification_mb("KLM1023"), "altitude 35000 ft; Comm-B 2,0"),
        (21, 0, "squawk 1000; Comm-B unknown"),
    ],
)
def test_comm_b_summaries(df: int, mb: int, expected: str) -> None:
    code = encode_ac13(35_000) if df == 20 else encode_id13("1000")
    message = check_message(encode_reply(df, ICAO, code, mb=mb), 112, frozenset({ICAO}))
    d = Demodulated(1000, 0.0, 1.0, message, -20.0, 10.0)
    assert describe(d, decode_message(message)).endswith(f"DF{df} 4840D6 {expected}")


# --- Surface positions (TC 5-8) -------------------------------------------------------


def on_the_ground() -> Tracker:
    """4840D6 taxiing at 12 kt, track 90, with a surface fix (receiver at HOME)."""
    from adsb.encode.surface import surface_position_me

    tracker = Tracker(receiver=(52.0, 4.5))
    for i, odd in enumerate((False, True)):
        me = surface_position_me(52.3105, 4.7683, odd=odd, gs_kt=12.0, track_deg=90.0)
        message = check_message(encode_extended_squitter(0x4840D6, me, ca=4), 112, frozenset())
        d = Demodulated(round(2e6 * (1 + i)), 0.0, 1.0 + i, message, -20.0, 10.0)
        tracker.update(d, decode_extended_squitter(message))
    return tracker


def test_aircraft_json_says_ground_as_readsb_does() -> None:
    (a,) = aircraft_json(on_the_ground(), 3.0)["aircraft"]
    assert (a["alt_baro"], a["gs"], a["track"]) == ("ground", 12.0, 90.0)
    assert abs(a["lat"] - 52.3105) < 1e-4 and abs(a["lon"] - 4.7683) < 1e-4


def test_the_table_says_ground() -> None:
    row = render_table(on_the_ground(), 3.0).splitlines()[-1]
    assert "4840D6" in row and "ground" in row


def test_describe_a_surface_position() -> None:
    d = demodulated("8C4841753A9A153237AEF0F275BE")
    line = describe(d, decode_extended_squitter(d.message))
    assert line.endswith("DF17 484175 surface position odd gs 17.0 kt track 92.8 cpr 39195,110320")


def test_aircraft_json_gives_gnss_altitude_and_rate_in_readsbs_order() -> None:
    from adsb.encode.velocity import ground_velocity_me as gv

    tracker, icao = tracked()  # 38,000 ft, a BARO vertical rate of -832 ft/min at 1.2 s
    me = gv(-8, -159, vrate_fpm=-640, vrate_source="GNSS", gnss_minus_baro_ft=-300)
    message = check_message(encode_extended_squitter(icao, me), 112, frozenset())
    tracker.update(Demodulated(4_000_000, 0.0, 2.0, message, -10.0, 1.0),
                   decode_extended_squitter(message))  # fmt: skip
    (a,) = aircraft_json(tracker, 2.5)["aircraft"]
    assert (a["alt_baro"], a["alt_geom"], a["baro_rate"], a["geom_rate"]) == (
        38_000,
        37_700,
        -832,
        -640,
    )
    keys = list(a)
    assert keys.index("alt_baro") + 1 == keys.index("alt_geom")
    assert keys.index("baro_rate") + 1 == keys.index("geom_rate")


def test_describe_a_gnss_height_position() -> None:
    from adsb.encode.position import airborne_position_me

    msg = encode_extended_squitter(
        0x40621D, airborne_position_me(52.3, 4.8, 38_300, odd=False, tc=20)
    )
    d = demodulated(f"{msg:028X}")
    line = describe(d, decode_extended_squitter(d.message))
    assert " DF17 40621D position even GNSS 38300 ft cpr " in line


def test_the_table_gives_the_country_of_registration() -> None:
    from adsb.countries import AddressBlocks

    tracker, _ = tracked()  # 4840D6: the Netherlands' block
    lines = render_table(tracker, 3.0, AddressBlocks.load()).splitlines()
    assert lines[0].split()[-1] == "CTRY" and lines[2].split()[-1] == "NL"


# --- Distance and bearing from the receiver (readsb's r_dst and r_dir) ----------------

F = np.float32


def readsb_greatcircle_m(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    """readsb's greatcircle (util.c), in its single-precision branches: a flat-earth
    approximation within 3 degrees, else the spherical law of cosines."""
    lat0, lon0, lat1, lon1 = map(math.radians, (lat0, lon0, lat1, lon1))
    dlat, dlon = abs(lat1 - lat0), abs(lon1 - lon0)
    if dlat < math.radians(3) and dlon < math.radians(3) and abs(lat1) < math.radians(80):
        avglat = F(lat0) + (F(lat1) - F(lat0)) * F(0.5)
        dmer = F(dlat) * F(6378.1370e3)
        dequ = F(dlon) * F(6356.7523e3) * np.cos(avglat)
        return float(np.sqrt(dmer * dmer + dequ * dequ))
    c = np.sin(F(lat0)) * np.sin(F(lat1)) + np.cos(F(lat0)) * np.cos(F(lat1)) * np.cos(F(dlon))
    return float(F(6371e3) * np.arccos(c))


def readsb_bearing_deg(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    """readsb's bearing (util.c), in single precision."""
    lat0, lon0, lat1, lon1 = (F(math.radians(v)) for v in (lat0, lon0, lat1, lon1))
    y = np.sin(lon1 - lon0) * np.cos(lat1)
    x = np.cos(lat0) * np.sin(lat1) - np.sin(lat0) * np.cos(lat1) * np.cos(lon1 - lon0)
    return float((np.degrees(np.arctan2(y, x)) + F(360)) % F(360))


@pytest.mark.parametrize(
    "lat, lon",
    [(52.9, 5.6), (51.2, 3.1), (52.0, 4.6), (53.5, 4.5), (49.0, 0.5), (55.5, 9.0)],
)
def test_aircraft_json_gives_distance_and_bearing_from_the_receiver(lat: float, lon: float) -> None:
    # readsb (json_out.c): r_dst in NM (3 decimals) and r_dir in degrees (1), after
    # seen_pos, for an aircraft with a position when the receiver's location is known.
    # readsb approximates both in single precision, within 0.25% by its own checks
    # (util.c); ours are exact, so they agree that closely.
    receiver = (52.0, 4.5)
    tracker = Tracker(receiver=receiver)
    tracker.aircraft[1] = Aircraft(key=1, last_seen_s=1.0, position=Fix(lat, lon, 1.0))
    (entry,) = aircraft_json(tracker, now_s=2.0)["aircraft"]
    keys = list(entry)
    assert keys[keys.index("seen_pos") + 1 : keys.index("seen_pos") + 3] == ["r_dst", "r_dir"]
    expected_nm = readsb_greatcircle_m(*receiver, lat, lon) / 1852
    assert entry["r_dst"] == pytest.approx(expected_nm, rel=0.0025)
    assert entry["r_dst"] == round(entry["r_dst"], 3)
    direction = readsb_bearing_deg(*receiver, lat, lon)
    assert abs((entry["r_dir"] - direction + 180) % 360 - 180) < 0.3
    assert entry["r_dir"] == round(entry["r_dir"], 1) and 0 <= entry["r_dir"] < 360


def test_no_distance_without_a_receiver_or_a_position() -> None:
    tracker = Tracker()
    tracker.aircraft[1] = Aircraft(key=1, last_seen_s=1.0, position=Fix(52.9, 5.6, 1.0))
    assert "r_dst" not in aircraft_json(tracker, now_s=2.0)["aircraft"][0]
    tracker = Tracker(receiver=(52.0, 4.5))
    tracker.aircraft[1] = Aircraft(key=1, last_seen_s=1.0)
    assert "r_dir" not in aircraft_json(tracker, now_s=2.0)["aircraft"][0]


def test_the_table_gives_each_aircrafts_distance_from_the_receiver() -> None:
    tracker = Tracker(receiver=(52.0, 4.5))
    tracker.aircraft[1] = Aircraft(key=1, last_seen_s=1.0, position=Fix(53.0, 4.5, 1.0))
    tracker.aircraft[2] = Aircraft(key=2, last_seen_s=1.0)  # no position yet
    header, _, placed, unplaced = render_table(tracker, 2.0).splitlines()
    end = header.index("DIST") + len("DIST")  # the column is right-aligned under its name
    assert placed[:end].endswith(" 60.0")  # 1 degree of latitude, in NM
    assert unplaced[:end].endswith("    ")
