"""`adsb sightings FILE`: what the sightings log (`run --log`) adds up to: visits
per day, the most common types, airlines, operators and countries, the farthest
and highest aircraft, the regulars and any emergency squawks."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

from adsb.sightings import read_log, summarize
from tests.test_cli import run_cli

DAY1 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()
DAY2 = datetime(2026, 12, 2, 10, 0, tzinfo=UTC).timestamp()


def visit(hex_: str, t_s: float, **fields: object) -> dict[str, object]:
    return {"hex": hex_, "first_seen": t_s, "last_seen": t_s + 300, "messages": 100, **fields}


KLM = {"flight": "KLM1023", "r": "PH-BXA", "t": "B738", "desc": "BOEING 737-800", "ownOp": "KLM"}
LOG = [
    visit(
        "4840d6",
        DAY1,
        **KLM,
        country="Netherlands",
        alt_min=3000,
        alt_max=9000,
        r_min=5.0,
        r_max=40.0,
    ),
    visit(
        "4840d7",
        DAY1 + 60,
        flight="KLM1777",
        t="B738",
        desc="BOEING 737-800",
        ownOp="KLM",
        country="Netherlands",
        alt_max=37000,
        r_max=180.5,
    ),
    visit(
        "3c4acf",
        DAY1 + 120,
        flight="DLH400",
        r="D-ABVO",
        t="B744",
        desc="BOEING 747-400",
        country="Germany",
        alt_max=39000,
        r_max=210.2,
        squawk="7700",
    ),
    visit("4840d6", DAY2, **KLM, country="Netherlands", alt_max=11000, r_max=250.0),
    visit(
        "a9b58b",
        DAY2 + 60,
        flight="N72453",
        r="N72453",
        t="BE36",
        country="United States",
        alt_max=6500,
        r_max=12.0,
    ),
    visit("~123456", DAY2 + 120, alt_max=2000),
]


def test_it_counts_visits_and_aircraft_and_the_span() -> None:
    s = summarize(LOG, top=3, tz=UTC)
    assert (s.visits, s.aircraft) == (6, 5)
    assert (s.first_s, s.last_s) == (DAY1, DAY2 + 420)
    assert s.wall_clock


def test_it_counts_each_day_in_the_local_time_zone() -> None:
    s = summarize(LOG, top=3, tz=UTC)
    assert s.per_day == [(date(2026, 12, 1), 3, 3), (date(2026, 12, 2), 3, 3)]


def test_it_ranks_types_airlines_operators_and_countries_by_aircraft() -> None:
    s = summarize(LOG, top=3, tz=UTC)
    # Distinct aircraft, not visits: 4840d6 came twice but counts once.
    assert s.types == [("BOEING 737-800 (B738)", 2), ("BE36", 1), ("BOEING 747-400 (B744)", 1)]
    # Airlines from ICAO callsigns (three letters, then a digit); N72453 is a registration.
    assert s.airlines == [("KLM", 2), ("DLH", 1)]
    assert s.operators == [("KLM", 2)]
    assert s.countries == [("Netherlands", 2), ("Germany", 1), ("United States", 1)]


def test_the_farthest_and_highest_are_each_aircrafts_best_visit() -> None:
    s = summarize(LOG, top=3, tz=UTC)
    assert [(v["hex"], v["r_max"]) for v in s.farthest] == [
        ("4840d6", 250.0),
        ("3c4acf", 210.2),
        ("4840d7", 180.5),
    ]
    assert [(v["hex"], v["alt_max"]) for v in s.highest] == [
        ("3c4acf", 39000),
        ("4840d7", 37000),
        ("4840d6", 11000),
    ]


def test_it_names_the_regulars_and_the_emergencies() -> None:
    s = summarize(LOG, top=3, tz=UTC)
    assert [(v["hex"], n) for v, n in s.regulars] == [("4840d6", 2)]  # only those seen twice
    assert [v["hex"] for v in s.emergencies] == ["3c4acf"]


def test_a_replay_has_file_time_and_no_days() -> None:
    s = summarize([visit("4840d6", 1.5), visit("4840d7", 20.0)], top=3, tz=UTC)
    assert not s.wall_clock and s.per_day == []


def test_reading_skips_lines_that_are_not_sightings(tmp_path: Path) -> None:
    path = tmp_path / "sightings.jsonl"
    lines = [json.dumps(v) for v in LOG[:2]] + ["not json", "[1, 2]", '{"no": "hex"}', ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    records, skipped = read_log(path)
    assert [r["hex"] for r in records] == ["4840d6", "4840d7"] and skipped == 3


def test_the_command_prints_the_summary(tmp_path: Path) -> None:
    path = tmp_path / "sightings.jsonl"
    path.write_text("".join(json.dumps(v) + "\n" for v in LOG), encoding="utf-8")
    result = run_cli("sightings", str(path), "--top", "2")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "6 visits by 5 aircraft" in out
    assert "BOEING 737-800 (B738)" in out and "PH-BXA" in out and "250.0 NM" in out
    assert "7700" in out


def test_the_command_says_when_there_is_no_log(tmp_path: Path) -> None:
    result = run_cli("sightings", str(tmp_path / "nope.jsonl"))
    assert result.returncode == 1 and "run --log" in result.stderr
