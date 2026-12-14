"""What the sightings log adds up to (`adsb sightings FILE`).

`run --log FILE` appends a line per aircraft as it leaves (output.sighting_json):
its address, callsign, the aircraft database's registration, type and operator,
its country, when it was first and last heard, and its lowest and highest
altitude and closest and farthest distance. One line is a *visit*; an aircraft
that comes back later, or is heard on another run, has several.

This reads such a log and summarizes it: visits and distinct aircraft per day,
the most common types, airlines, operators and countries (counting each
aircraft once, however often it came), the farthest and highest aircraft (each
at its best visit), the regulars, and any emergency squawk.

Airlines come from the callsign: an airline flight's callsign is its ICAO
designator, three letters, then the flight number (KLM1023); a callsign that
is a registration (N72453, PHBXA) has no airline.

Days are counted in local time, when the log has Unix time (a live receiver, or
a replay with --wall-clock). A replay's log has file time, seconds from the
start of each file, so it has no days.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Any

Visit = dict[str, Any]

EMERGENCY_SQUAWKS = {"7500": "hijack", "7600": "radio failure", "7700": "emergency"}
AIRLINE_CALLSIGN = re.compile(r"([A-Z]{3})[0-9]")
UNIX_TIME_AFTER_S = 1e9  # 2001: smaller times are file time, from a replay


@dataclass
class Summary:
    visits: int
    aircraft: int
    first_s: float
    last_s: float
    wall_clock: bool  # Unix time, rather than a replay's file time
    per_day: list[tuple[date, int, int]] = field(default_factory=list)  # visits, aircraft
    types: list[tuple[str, int]] = field(default_factory=list)  # (name, aircraft)
    airlines: list[tuple[str, int]] = field(default_factory=list)
    operators: list[tuple[str, int]] = field(default_factory=list)
    countries: list[tuple[str, int]] = field(default_factory=list)
    farthest: list[Visit] = field(default_factory=list)
    highest: list[Visit] = field(default_factory=list)
    regulars: list[tuple[Visit, int]] = field(default_factory=list)  # latest visit, visits
    emergencies: list[Visit] = field(default_factory=list)


def read_log(path: Path) -> tuple[list[Visit], int]:
    """The visits in a sightings log, and the number of lines that aren't one
    (blank lines aside): a log cut short by a crash may end in half a line."""
    visits: list[Visit] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            v = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if (
            isinstance(v, dict)
            and isinstance(v.get("hex"), str)
            and isinstance(v.get("first_seen"), int | float)
            and isinstance(v.get("last_seen"), int | float)
        ):
            visits.append(v)
        else:
            skipped += 1
    return visits, skipped


def _ranked(counts: Counter[str], top: int) -> list[tuple[str, int]]:
    """Most first; ties in alphabetical order, so the same log always reads the same."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]


def _distinct(by_aircraft: dict[str, set[str]], top: int) -> list[tuple[str, int]]:
    return _ranked(Counter({name: len(hexes) for name, hexes in by_aircraft.items()}), top)


def type_name(v: Visit) -> str | None:
    """The aircraft's type as the map shows it: "BOEING 737-800 (B738)"."""
    t, desc = v.get("t"), v.get("desc")
    if t and desc:
        return f"{desc} ({t})"
    return t or desc or None


def airline(v: Visit) -> str | None:
    match = AIRLINE_CALLSIGN.match(v.get("flight") or "")
    return match.group(1) if match else None


def _best(visits: list[Visit], key: str, top: int) -> list[Visit]:
    """Each aircraft's visit with the largest `key`, largest first."""
    best: dict[str, Visit] = {}
    for v in visits:
        if isinstance(v.get(key), int | float):
            if v["hex"] not in best or v[key] > best[v["hex"]][key]:
                best[v["hex"]] = v
    return sorted(best.values(), key=lambda v: (-v[key], v["hex"]))[:top]


def summarize(visits: list[Visit], *, top: int = 10, tz: tzinfo | None = None) -> Summary:
    """Add up a log's visits (see the module docstring). `tz` is the time zone the
    days are counted in; None for the computer's own."""
    visits = sorted(visits, key=lambda v: v["first_seen"])
    first_s = min(v["first_seen"] for v in visits) if visits else 0.0
    last_s = max(v["last_seen"] for v in visits) if visits else 0.0
    wall_clock = bool(visits) and first_s > UNIX_TIME_AFTER_S
    summary = Summary(len(visits), len({v["hex"] for v in visits}), first_s, last_s, wall_clock)

    if wall_clock:
        days: dict[date, list[Visit]] = defaultdict(list)
        for v in visits:
            days[datetime.fromtimestamp(v["first_seen"], tz).date()].append(v)
        summary.per_day = [
            (day, len(vs), len({v["hex"] for v in vs})) for day, vs in sorted(days.items())
        ]

    groups: dict[str, dict[str, set[str]]] = {
        name: defaultdict(set) for name in ("types", "airlines", "operators", "countries")
    }
    for v in visits:
        for name, value in (
            ("types", type_name(v)),
            ("airlines", airline(v)),
            ("operators", v.get("ownOp")),
            ("countries", v.get("country")),
        ):
            if value:
                groups[name][value].add(v["hex"])
    summary.types = _distinct(groups["types"], top)
    summary.airlines = _distinct(groups["airlines"], top)
    summary.operators = _distinct(groups["operators"], top)
    summary.countries = _distinct(groups["countries"], top)

    summary.farthest = _best(visits, "r_max", top)
    summary.highest = _best(visits, "alt_max", top)
    latest: dict[str, Visit] = {v["hex"]: v for v in visits}  # in time order: the last wins
    counts = Counter(v["hex"] for v in visits)
    summary.regulars = [(latest[hex_], n) for hex_, n in _ranked(counts, top) if n > 1]
    summary.emergencies = [v for v in visits if v.get("squawk") in EMERGENCY_SQUAWKS]
    return summary


def _when(t_s: float, summary: Summary, tz: tzinfo | None) -> str:
    if summary.wall_clock:
        return datetime.fromtimestamp(t_s, tz).strftime("%Y-%m-%d %H:%M")
    return f"{t_s:.1f} s"


def _who(v: Visit) -> str:
    """An aircraft in a line: callsign, registration, type, address."""
    cells = [v.get("flight") or "", v.get("r") or "", v.get("t") or "", v["hex"]]
    return f"{cells[0]:<8} {cells[1]:<8} {cells[2]:<4} {cells[3]}"


def format_summary(summary: Summary, path: Path, *, tz: tzinfo | None = None) -> str:
    """The summary as text for the terminal."""
    s = summary
    lines = [f"{path}: {s.visits:,} visits by {s.aircraft:,} aircraft"]
    if not s.visits:
        return lines[0] + "\n"
    span = f"{_when(s.first_s, s, tz)} to {_when(s.last_s, s, tz)}"
    lines[0] += f", {span}" + (" (local time)" if s.wall_clock else " (file time: a replay)")

    def section(title: str, rows: list[str]) -> None:
        if rows:
            lines.extend(["", title, *rows])

    section(
        "Per day          visits  aircraft",
        [f"{d:%Y-%m-%d %a}  {n:>7,}  {a:>8,}" for d, n, a in s.per_day],
    )
    for title, ranked in (
        ("Types", s.types),
        ("Airlines (from callsigns)", s.airlines),
        ("Operators", s.operators),
        ("Countries of registration", s.countries),
    ):
        section(f"{title}, by aircraft", [f"{n:>6,}  {name}" for name, n in ranked])
    section(
        "Farthest",
        [
            f"{v['r_max']:>7.1f} NM  {_who(v):<30}  {_when(v['first_seen'], s, tz)}"
            for v in s.farthest
        ],
    )
    section(
        "Highest",
        [
            f"{v['alt_max']:>7,} ft  {_who(v):<30}  {_when(v['first_seen'], s, tz)}"
            for v in s.highest
        ],
    )
    section("Seen most often", [f"{n:>6,} visits  {_who(v)}" for v, n in s.regulars])
    section(
        "Emergency squawks",
        [
            f"   {v['squawk']} {EMERGENCY_SQUAWKS[v['squawk']]:<13}  {_who(v):<30}"
            f"  {_when(v['first_seen'], s, tz)}"
            for v in s.emergencies
        ],
    )
    return "\n".join(lines) + "\n"
