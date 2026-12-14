"""Output formats: AVR lines, decoded summaries, aircraft.json and the terminal table.

AVR is the plain "*<hex>;" line dump1090 prints with --raw, one message per line,
in uppercase hex here (dump1090 prints lowercase).

aircraft.json follows readsb (json_out.c): {"now", "messages", "aircraft": [...]},
each aircraft with, in readsb's order:

- hex (lowercase, "~" for non-ICAO addresses), flight (padded to 8), alt_baro,
  gs (1 decimal);
- from Comm-B (BDS 5,0 and 6,0): ias, tas, mach (3), and what they give
  together: wd and ws (the wind, from), oat and tat (in whole degrees C);
- track (2), then from Comm-B track_rate, roll, mag_heading, true_heading (2);
- baro_rate;
- squawk (four octal digits, from DF5/21 replies or TC 28), emergency, category;
- the autopilot's settings from TC 29: nav_qnh (1), nav_altitude_mcp or
  nav_altitude_fms, nav_heading (1), nav_modes;
- lat and lon (6), the position's nic and rc (metres), seen_pos (3), and when the
  receiver's location is known, r_dst and r_dir: the distance (NM, 3) and bearing
  (degrees, 1) from it. readsb approximates them in single precision, within
  0.25%; these are exact (haversine and the initial great-circle bearing);
- version, nic_baro, nac_p, nac_v, sil, sil_type, gva and sda (TC 19, 29 and 31,
  and for version 0 the position type code: decode/integrity.py, tracker.py);
- messages, seen (1) and rssi (1).

Unknown fields are left out. For file input "now" is file time, so replays are
deterministic. Files are written atomically: a temporary file in the same
directory, then os.replace.

receiver.json follows readsb too: "refresh" (how often aircraft.json is rewritten,
in ms) and, when the receiver's location is known, "lat" and "lon". The web map
reads it to centre itself and draw range rings. It is written beside
aircraft.json (public/data, which git ignores), so the location stays out of git.
Its "history" counts the history files so far.

History files follow dump1090-fa (dump1090.c backgroundTasks): a copy of
aircraft.json in history_0.json at the first snapshot and then every
HISTORY_INTERVAL_S (30 s), in HISTORY_SIZE (120) files used round and round, so
the last hour is kept. Until all of them are written, receiver.json is rewritten
with each one, so readers (SkyAware, tar1090) know how many to fetch.
"""

import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adsb import __version__
from adsb.bits import me_bits
from adsb.countries import AddressBlocks
from adsb.coverage import bearing_deg
from adsb.decode import Payload
from adsb.decode.commb import CommB, candidates
from adsb.decode.ident import Identification
from adsb.decode.position import GNSS_TCS, AirbornePosition
from adsb.decode.status import EMERGENCY_NAMES, AircraftStatus, OperationalStatus, TargetState
from adsb.decode.surface import SurfacePosition
from adsb.decode.surveillance import Identity, ReplyAltitude
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.demod import Demodulated
from adsb.message import Message, to_hex
from adsb.tracker import METERS_PER_NM, NON_ICAO, Aircraft, Tracker, great_circle_m

# With TC 1-4, the emitter category set is D, C, B or A (readsb's "A3" etc.).
CATEGORY_SET = {1: "D", 2: "C", 3: "B", 4: "A"}


def avr_line(message: Message) -> str:
    """The message as an AVR line: *HEX;"""
    return f"*{to_hex(message.raw, message.nbits)};"


def _value(value: float | None, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def _payload(message: Message, payload: Payload | None) -> str:
    if isinstance(payload, Identification):
        return f"ident {payload.callsign} {CATEGORY_SET[payload.tc]}{payload.category}"
    if isinstance(payload, AirbornePosition):
        frame = "odd" if payload.cpr_odd else "even"
        altitude = (
            f"GNSS {_value(payload.alt_geom_ft, 'd')}"
            if payload.tc in GNSS_TCS
            else _value(payload.alt_baro_ft, "d")
        )
        return f"position {frame} {altitude} ft cpr {payload.lat_cpr},{payload.lon_cpr}"
    if isinstance(payload, SurfacePosition):
        frame = "odd" if payload.cpr_odd else "even"
        gs, track = _value(payload.gs_kt, ".1f"), _value(payload.track_deg, ".1f")
        return (
            f"surface position {frame} gs {gs} kt track {track}"
            f" cpr {payload.lat_cpr},{payload.lon_cpr}"
        )
    if isinstance(payload, GroundVelocity):
        gs, track = _value(payload.gs_kt, ".1f"), _value(payload.track_deg, ".1f")
        return (
            f"velocity gs {gs} kt track {track}"
            f" vrate {_value(payload.vrate_fpm, 'd')} ft/min {payload.vrate_source}"
        )
    if isinstance(payload, AirVelocity):
        return (
            f"velocity heading {_value(payload.heading_deg, '.1f')} {payload.airspeed_type}"
            f" {_value(payload.airspeed_kt, 'd')} kt vrate {_value(payload.vrate_fpm, 'd')}"
            f" ft/min {payload.vrate_source}"
        )
    if isinstance(payload, ReplyAltitude):
        return f"altitude {_value(payload.alt_baro_ft, 'd')} ft"
    if isinstance(payload, Identity):
        return f"squawk {payload.squawk}"
    if isinstance(payload, CommB):
        # Which register it is may depend on the aircraft's state, which the
        # tracker knows; here, just the registers it could be.
        registers = " or ".join(candidates(payload.mb)) or "unknown"
        return f"{_payload(message, payload.reply)}; Comm-B {registers}"
    if isinstance(payload, AircraftStatus):
        emergency = EMERGENCY_NAMES[payload.emergency_state]
        return f"status: emergency {emergency}, squawk {payload.squawk}"
    if isinstance(payload, TargetState):
        source = f" ({payload.selected_alt_source})" if payload.selected_alt_source else ""
        return (
            f"target state: {_value(payload.selected_alt_ft, 'd')} ft{source},"
            f" heading {_value(payload.selected_heading_deg, '.1f')},"
            f" QNH {_value(payload.qnh_hpa, '.1f')} hPa"
        )
    if isinstance(payload, OperationalStatus):
        return (
            f"operational status: version {payload.version},"
            f" NACp {payload.nac_p}, SIL {payload.sil}"
        )
    if message.df == 11:
        return "all-call"
    if message.df in (17, 18):
        return f"TC {me_bits(message.raw, 1, 5)} (not decoded)"
    return "address/parity reply"


def describe(d: Demodulated, payload: Payload | None) -> str:
    """One line: time, signal level, DF, address and decoded fields."""
    m = d.message
    line = f"t={d.t_s:.6f} s  rssi {d.rssi_dbfs:.1f} dBFS  DF{m.df} {m.icao:06X}"
    line += f" {_payload(m, payload)}"
    if m.corrected_bit is not None:
        line += f" (fixed bit {m.corrected_bit})"
    return line


def _aircraft_entry(
    a: Aircraft, now_s: float, receiver: tuple[float, float] | None = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {"hex": ("~" if a.key & NON_ICAO else "") + f"{a.key & 0xFFFFFF:06x}"}
    if a.callsign is not None:
        entry["flight"] = a.callsign.ljust(8)
    entry.update(_database_keys(a, readsb_order=True))
    if a.on_ground:
        entry["alt_baro"] = "ground"  # readsb's word for an aircraft on the ground
    elif a.alt_baro_ft is not None:
        entry["alt_baro"] = a.alt_baro_ft
    if (alt_geom := a.alt_geom_ft(now_s)) is not None:
        entry["alt_geom"] = alt_geom
    if a.gs_kt is not None:
        entry["gs"] = round(a.gs_kt, 1)
    if a.ias_kt is not None:
        entry["ias"] = a.ias_kt
    if a.tas_kt is not None:
        entry["tas"] = a.tas_kt
    if a.mach is not None:
        entry["mach"] = round(a.mach, 3)
    if a.wind is not None:
        entry["wd"] = round(a.wind.direction_deg) % 360
        entry["ws"] = round(a.wind.speed_kt)
    if a.oat_c is not None and a.tat_c is not None:
        entry["oat"] = round(a.oat_c)
        entry["tat"] = round(a.tat_c)
    if a.track_deg is not None:
        entry["track"] = round(a.track_deg, 2)
    for name, value in (
        ("track_rate", a.track_rate_deg_s),
        ("roll", a.roll_deg),
        ("mag_heading", a.mag_heading_deg),
        ("true_heading", a.true_heading_deg),
    ):
        if value is not None:
            entry[name] = round(value, 2)
    if a.baro_rate_fpm is not None:
        entry["baro_rate"] = a.baro_rate_fpm
    if a.geom_rate_fpm is not None:
        entry["geom_rate"] = a.geom_rate_fpm
    if a.squawk is not None:
        entry["squawk"] = a.squawk
    if a.emergency is not None:
        entry["emergency"] = a.emergency
    if a.category is not None:
        entry["category"] = a.category
    if a.nav_qnh_hpa is not None:
        entry["nav_qnh"] = round(a.nav_qnh_hpa, 1)
    if a.nav_altitude_mcp_ft is not None:
        entry["nav_altitude_mcp"] = a.nav_altitude_mcp_ft
    if a.nav_altitude_fms_ft is not None:
        entry["nav_altitude_fms"] = a.nav_altitude_fms_ft
    if a.nav_heading_deg is not None:
        entry["nav_heading"] = round(a.nav_heading_deg, 1)
    if a.nav_modes is not None:
        entry["nav_modes"] = list(a.nav_modes)
    if a.position is not None:
        entry["lat"] = round(a.position.lat_deg, 6)
        entry["lon"] = round(a.position.lon_deg, 6)
        if a.pos_nic is not None and a.pos_rc is not None:
            entry["nic"], entry["rc"] = a.pos_nic, a.pos_rc
        entry["seen_pos"] = round(now_s - a.position.t_s, 3)
        if receiver is not None:
            here = (a.position.lat_deg, a.position.lon_deg)
            entry["r_dst"] = round(great_circle_m(*receiver, *here) / METERS_PER_NM, 3)
            entry["r_dir"] = round(bearing_deg(*receiver, *here), 1) % 360  # 359.96 is 0.0
    for name in ("version", "nic_baro", "nac_p", "nac_v", "sil", "sil_type", "gva", "sda"):
        if (value := getattr(a, name)) is not None:
            entry[name] = value
    entry["messages"] = a.messages
    entry["seen"] = round(now_s - a.last_seen_s, 1)
    if a.rssi_dbfs is not None:
        entry["rssi"] = round(a.rssi_dbfs, 1)
    return entry


def aircraft_json(tracker: Tracker, now_s: float, epoch_s: float = 0.0) -> dict[str, Any]:
    """The tracker's state as readsb's aircraft.json, aircraft in address order.

    now_s is stream time (sample index / 2 MS/s). For live input epoch_s is the
    wall-clock time of sample 0, which makes "now" Unix time, as readsb's is;
    "seen" and "seen_pos" are differences, so they don't change.
    """
    return {
        "now": round(epoch_s + now_s, 3),
        "messages": tracker.messages,
        "aircraft": [
            _aircraft_entry(tracker.aircraft[k], now_s, tracker.receiver)
            for k in sorted(tracker.aircraft)
        ],
    }


def legacy_data_json(tracker: Tracker) -> str:
    """antirez's dump1090's /data.json, for programs written for the original
    dump1090: a list of the aircraft with a position, newest first, each with
    hex, flight, lat, lon, altitude (ft), track (degrees) and speed (kt), laid
    out exactly as its aircraftsToJson writes them.

    The values are ours, in its form: whole numbers cut toward zero as C's int
    conversion cuts them, and 0 (or an empty flight) for anything unknown. Two of
    antirez's own values come out differently (tests/test_legacy_json.py traces
    both): its speed omits the "- 1 kt" of each velocity field, and when both CPR
    frames arrive in the same millisecond it reports the odd frame's position
    even if the even one is newer. Aircraft without an ICAO address (TIS-B and
    the like) are left out, since its six hex digits can't say so.
    """
    entries = []
    for key in reversed(tracker.aircraft):  # antirez adds each new aircraft at the head
        a = tracker.aircraft[key]
        if a.position is None or key & NON_ICAO:
            continue
        flight = a.callsign.ljust(8) if a.callsign is not None else ""
        speed = math.trunc(a.gs_kt) if a.gs_kt is not None else 0
        entries.append(
            f'{{"hex":"{key:06x}", "flight":{json.dumps(flight)}, '
            f'"lat":{a.position.lat_deg:f}, "lon":{a.position.lon_deg:f}, '
            f'"altitude":{0 if a.on_ground else a.alt_baro_ft or 0},'
            f' "track":{_antirez_degrees(a.track_deg)}, '
            f'"speed":{speed}}}'
        )
    body = ",\n".join(entries) + "\n" if entries else ""
    return "[\n" + body + "]\n"


def _antirez_degrees(track_deg: float | None) -> int:
    """A track as antirez gives it: atan2's angle in (-180, 180] cut toward zero
    to an int, then 360 added if negative. So 182.88 (-177.12) gives 183, and
    359.9 (-0.1) gives 0, where rounding would give 360."""
    if track_deg is None:
        return 0
    whole = math.trunc(track_deg - 360 if track_deg > 180 else track_deg)
    return whole + 360 if whole < 0 else whole


def _database_keys(a: Aircraft, *, readsb_order: bool = False) -> dict[str, Any]:
    """What the aircraft database says, under readsb's names, the known ones only:
    r, t, dbFlags (if not 0), desc, ownOp and year (aircraft.json has readsb's
    order, with its long-type option); the sightings log leaves out the flags."""
    info = a.info
    if info is None:
        return {}
    keys: dict[str, Any] = {}
    for name, value in (("r", info.registration), ("t", info.type_code)):
        if value:
            keys[name] = value
    if readsb_order and info.flags:
        keys["dbFlags"] = info.flags
    for name, value in (("desc", info.description), ("ownOp", info.owner), ("year", info.year)):
        if value:
            keys[name] = value
    return keys


def sighting_json(
    a: Aircraft, epoch_s: float, countries: AddressBlocks | None = None
) -> dict[str, Any]:
    """One line of the sightings log (`run --log`): an aircraft's whole visit, written
    when it is forgotten. hex, flight (stripped), category and squawk as in
    aircraft.json; the country it is registered in; first_seen and last_seen (Unix
    time live, file time otherwise, as "now"); messages; alt_min and alt_max (ft,
    barometric); r_min and r_max (NM from the receiver, 1 decimal). What was never
    heard is left out."""
    data: dict[str, Any] = {"hex": ("~" if a.key & NON_ICAO else "") + f"{a.key & 0xFFFFFF:06x}"}
    if a.callsign:
        data["flight"] = a.callsign
    data.update(_database_keys(a))
    if a.category is not None:
        data["category"] = a.category
    if a.squawk is not None:
        data["squawk"] = a.squawk
    block = countries.country(a.key) if countries and not a.key & NON_ICAO else None
    if block is not None:
        data["country"] = block.country
    first_s = a.first_seen_s if a.first_seen_s is not None else a.last_seen_s
    data["first_seen"] = round(epoch_s + first_s, 1)
    data["last_seen"] = round(epoch_s + a.last_seen_s, 1)
    data["messages"] = a.messages
    if a.alt_min_ft is not None and a.alt_max_ft is not None:
        data["alt_min"], data["alt_max"] = a.alt_min_ft, a.alt_max_ft
    if a.range_min_nm is not None and a.range_max_nm is not None:
        data["r_min"], data["r_max"] = round(a.range_min_nm, 1), round(a.range_max_nm, 1)
    return data


def receiver_json(
    receiver: tuple[float, float] | None, refresh_s: float, history: int = 0
) -> dict[str, Any]:
    """dump1090-fa's and readsb's receiver.json: the version, the refresh interval
    in ms, the number of history files written so far, and the location if
    known. Programs written for dump1090 may expect every key but the location."""
    data: dict[str, Any] = {
        "version": f"adsb {__version__}",
        "refresh": round(refresh_s * 1000),
        "history": history,
    }
    if receiver is not None:
        data["lat"], data["lon"] = receiver
    return data


HISTORY_SIZE = 120  # dump1090-fa's: history_0.json to history_119.json
HISTORY_INTERVAL_S = 30.0  # an hour of history in all


class History:
    """When to write a history file and which one (see the module docstring)."""

    def __init__(self) -> None:
        self.count = 0  # files written so far, at most HISTORY_SIZE
        self._next_index = 0
        self._next_s: float | None = None  # due at the first snapshot

    def snapshot(self, now_s: float) -> int | None:
        """At a snapshot: the index of the history file to write now, or None."""
        if self._next_s is not None and now_s < self._next_s:
            return None
        index = self._next_index
        self._next_index = (index + 1) % HISTORY_SIZE
        self.count = min(self.count + 1, HISTORY_SIZE)
        self._next_s = now_s + HISTORY_INTERVAL_S
        return index


def _json_text(data: dict[str, Any]) -> str:
    """Compact JSON; for aircraft.json, one aircraft per line, so diffs of
    snapshots stay readable."""
    if "aircraft" not in data:
        return json.dumps(data, separators=(",", ":")) + "\n"
    head = {k: v for k, v in data.items() if k != "aircraft"}
    lines = [json.dumps(a, separators=(",", ":")) for a in data["aircraft"]]
    opening = json.dumps(head, separators=(",", ":"))[:-1] + ',"aircraft":['
    body = ",\n".join(lines) + "\n" if lines else ""
    return opening + "\n" + body + "]}\n"


def write_json_atomic(path: Path | str, data: dict[str, Any], attempts: int = 20) -> None:
    """Write `data` so readers never see a half-written file (write_text_atomic)."""
    write_text_atomic(path, _json_text(data), attempts)


def write_text_atomic(path: Path | str, text: str, attempts: int = 20) -> None:
    """Write `text` so readers never see a half-written file.

    The text goes to a temporary file beside `path`, which os.replace then swaps
    in. On Windows os.replace fails while a reader (say, the web server) has the
    file open, so it is retried for up to about a second.
    """
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    for attempt in range(attempts):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


@dataclass
class Pacer:
    """Holds a file replay to the wall clock, for `run --realtime`.

    Decoding a file runs several times faster than real time, so without pacing a
    five-minute replay would flash past the web map in under a minute. File time
    start_file_s is pinned to the wall clock when the pacer is made; wait_until
    then sleeps until the wall clock reaches a later file time. A replay that has
    fallen behind is never made to wait.
    """

    start_file_s: float = 0.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _start_wall_s: float = field(init=False)

    def __post_init__(self) -> None:
        self._start_wall_s = self.clock()

    def wait_until(self, file_s: float) -> None:
        delay = self._start_wall_s + (file_s - self.start_file_s) - self.clock()
        if delay > 0:
            self.sleep(delay)


def process_memory_mb() -> float | None:
    """This process's private memory in MB, or None where it can't be read.

    On Windows, the committed private bytes (what a leak would grow); on Linux,
    the resident set from /proc. For watching a long live run.
    """
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
            _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak_working_set",
                    "working_set",
                    "quota_peak_paged_pool",
                    "quota_paged_pool",
                    "quota_peak_non_paged_pool",
                    "quota_non_paged_pool",
                    "private",
                    "peak_private",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        process = ctypes.c_void_p(kernel32.GetCurrentProcess())
        if kernel32.K32GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return counters.private / 2**20
        return None
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return None


@dataclass
class LiveMonitor:
    """For live input (`run --stdin`): a status line each minute of signal, and a
    warning when decoding falls behind the receiver.

    epoch_s is the wall-clock time of sample 0, so the sample at stream time t
    arrived at about epoch_s + t. When the wall clock is well past that, samples
    are queueing in the pipe; once it is full, rtl_sdr starts dropping them.
    The warning repeats at most once per `every_s` of wall-clock time.

    Reading the dongle directly (adsb/rtlsdr.py), dropped_blocks gives the blocks
    of samples dropped so far, and each status line says how many in its minute.
    """

    epoch_s: float
    every_s: float = 60.0
    behind_warn_s: float = 5.0
    clock: Callable[[], float] = time.time
    memory_mb: Callable[[], float | None] = process_memory_mb
    dropped_blocks: Callable[[], int] | None = None
    _next_report_s: float = field(init=False)
    _messages_then: int = field(default=0, init=False)
    _dropped_then: int = field(default=0, init=False)
    _warned_at: float = field(default=-math.inf, init=False)

    def __post_init__(self) -> None:
        self._next_report_s = self.every_s

    def lines(self, tracker: Tracker, now_s: float) -> list[str]:
        """What to print at a snapshot taken at stream time now_s (often nothing)."""
        out = []
        wall = self.clock()
        behind = wall - (self.epoch_s + now_s)
        if behind > self.behind_warn_s and wall - self._warned_at >= self.every_s:
            self._warned_at = wall
            out.append(
                f"adsb run: warning: decoding is {behind:.1f} s behind the receiver;"
                " if that keeps growing, samples will be dropped"
            )
        if now_s >= self._next_report_s:
            stamp = time.strftime("%H:%M:%S", time.localtime(self.epoch_s + now_s))
            placed = sum(a.position is not None for a in tracker.aircraft.values())
            memory = self.memory_mb()
            line = (
                f"adsb run: {stamp} {tracker.messages - self._messages_then} messages in the"
                f" last {self.every_s:.0f} s, {len(tracker.aircraft)} aircraft"
                f" ({placed} with a position), {behind:.1f} s behind"
                + (f", {memory:.0f} MB in use" if memory is not None else "")
            )
            if self.dropped_blocks is not None:
                dropped = self.dropped_blocks()
                line += f", {dropped - self._dropped_then} blocks dropped"
                self._dropped_then = dropped
            out.append(line)
            self._messages_then = tracker.messages
            while self._next_report_s <= now_s:
                self._next_report_s += self.every_s
        return out


def _table_row(*cells: object) -> str:
    """One line of render_table: the header and every row share these widths."""
    address, flight, *right = (str(c) for c in cells)
    widths = (6, 5, 5, 9, 10, 6, 5, 6, 5, 5, 4)  # ALT to CTRY, right-aligned
    cells_right = (f"{c:>{w}}" for c, w in zip(right, widths, strict=True))
    return f"{address:<7} {flight:<8} " + " ".join(cells_right)


TABLE_COLUMNS = _table_row(*"HEX FLIGHT ALT GS TRK LAT LON DIST SQWK MSGS SEEN RSSI CTRY".split())


def render_table(tracker: Tracker, now_s: float, countries: AddressBlocks | None = None) -> str:
    """A plain-text table of the tracked aircraft, for --interactive. With the
    address blocks (countries.py), the last column is each aircraft's country of
    registration, as its two-letter code. DIST is the distance from the receiver
    (NM), when its location is known."""
    rows = [TABLE_COLUMNS, "-" * len(TABLE_COLUMNS)]
    for key in sorted(tracker.aircraft):
        a = tracker.aircraft[key]
        address = ("~" if key & NON_ICAO else "") + f"{key & 0xFFFFFF:06X}"
        alt = "ground" if a.on_ground else "" if a.alt_baro_ft is None else str(a.alt_baro_ft)
        gs = "" if a.gs_kt is None else f"{a.gs_kt:.0f}"
        track = "" if a.track_deg is None else f"{a.track_deg:.0f}"
        lat = "" if a.position is None else f"{a.position.lat_deg:.4f}"
        lon = "" if a.position is None else f"{a.position.lon_deg:.4f}"
        dist = ""
        if a.position is not None and tracker.receiver is not None:
            here = (a.position.lat_deg, a.position.lon_deg)
            dist = f"{great_circle_m(*tracker.receiver, *here) / METERS_PER_NM:.1f}"
        rssi = "" if a.rssi_dbfs is None else f"{a.rssi_dbfs:.1f}"
        seen = f"{now_s - a.last_seen_s:.0f}"
        block = countries.country(key) if countries else None
        country = (block.code or "").upper() if block else ""
        rows.append(
            _table_row(
                address,
                a.callsign or "",
                alt,
                gs,
                track,
                lat,
                lon,
                dist,
                a.squawk or "",
                a.messages,
                seen,
                rssi,
                country,
            )
        )
    return "\n".join(rows)
