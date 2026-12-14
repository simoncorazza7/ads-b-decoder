"""The sightings log: one line per aircraft heard, written when it leaves
(`run --log FILE`), so a receiver keeps a record of everything it has heard."""

import json
from pathlib import Path

import pytest

from adsb.countries import AddressBlocks
from adsb.decode import decode_message
from adsb.demod import Demodulated
from adsb.encode import encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.message import check_message
from adsb.output import sighting_json
from adsb.tracker import Aircraft, Tracker
from tests.test_cli import RECEIVER, run_cli, synthetic_file

ICAO = 0x4840D6  # in the Netherlands' block
HOME = (52.0, 4.5)  # a public test location


def feed(tracker: Tracker, msg: int, t_s: float) -> None:
    message = check_message(msg, 112, frozenset({ICAO}))
    assert message is not None
    d = Demodulated(round(t_s * 2e6), 0.0, t_s, message, -20.0, 10.0)
    tracker.update(d, decode_message(message))


def position(lat: float, lon: float, alt_ft: int, *, odd: bool) -> int:
    return encode_extended_squitter(ICAO, airborne_position_me(lat, lon, alt_ft, odd=odd))


def flight(tracker: Tracker) -> None:
    """An aircraft that climbs from 3,000 to 9,000 ft while flying away."""
    feed(tracker, encode_extended_squitter(ICAO, identification_me("KLM1023", tc=4)), 0.5)
    for i, (lat, alt) in enumerate([(52.10, 3000), (52.20, 5000), (52.30, 9000)]):
        feed(tracker, position(lat, 4.5, alt, odd=False), 1.0 + 4 * i)
        feed(tracker, position(lat, 4.5, alt, odd=True), 1.5 + 4 * i)


def test_the_tracker_keeps_each_aircrafts_extremes() -> None:
    tracker = Tracker(receiver=HOME)
    flight(tracker)
    a = tracker.aircraft[ICAO]
    assert (a.first_seen_s, a.last_seen_s) == (0.5, 9.5)
    assert (a.alt_min_ft, a.alt_max_ft) == (3000, 9000)
    assert a.range_min_nm == pytest.approx(6.0, abs=0.05)  # 0.1 degree of latitude
    assert a.range_max_nm == pytest.approx(18.0, abs=0.05)


def test_an_aircraft_made_directly_was_first_seen_when_last_seen() -> None:
    assert Aircraft(key=1, last_seen_s=4.0).first_seen_s == 4.0


def test_expiry_hands_each_aircraft_over_and_forget_all_the_rest() -> None:
    gone: list[int] = []
    tracker = Tracker(receiver=HOME, on_expire=lambda a: gone.append(a.key))
    flight(tracker)
    feed(tracker, encode_extended_squitter(0x000002, identification_me("LATE", tc=4)), 70.0)
    tracker.expire(70.0)  # 4840D6 was last heard 60.5 s before
    assert gone == [ICAO] and list(tracker.aircraft) == [0x000002]
    tracker.forget_all()
    assert gone == [ICAO, 0x000002] and not tracker.aircraft


def test_a_sighting_says_who_when_how_high_and_how_close() -> None:
    tracker = Tracker(receiver=HOME)
    flight(tracker)
    data = sighting_json(
        tracker.aircraft[ICAO], epoch_s=1_700_000_000.0, countries=AddressBlocks.load()
    )
    assert list(data) == [
        "hex",
        "flight",
        "category",
        "country",
        "first_seen",
        "last_seen",
        "messages",
        "alt_min",
        "alt_max",
        "r_min",
        "r_max",
    ]
    assert (data["hex"], data["flight"], data["country"]) == ("4840d6", "KLM1023", "Netherlands")
    assert (data["first_seen"], data["last_seen"]) == (1_700_000_000.5, 1_700_000_009.5)
    assert (data["messages"], data["alt_min"], data["alt_max"]) == (7, 3000, 9000)
    assert (data["r_min"], data["r_max"]) == (6.0, 18.0)


def test_a_sighting_leaves_out_what_was_never_heard() -> None:
    data = sighting_json(Aircraft(key=0x000001, last_seen_s=2.0, messages=1), epoch_s=0.0)
    assert data == {"hex": "000001", "first_seen": 2.0, "last_seen": 2.0, "messages": 1}


def test_run_appends_one_line_per_aircraft_to_the_log(tmp_path: Path) -> None:
    ifile, log = synthetic_file(tmp_path), tmp_path / "sightings.jsonl"
    args = ["run", "--ifile", str(ifile), "--log", str(log), "--receiver", RECEIVER]
    assert run_cli(*args).returncode == 0
    first = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(first) == len({s["hex"] for s in first}) > 0  # each aircraft once
    assert run_cli(*args).returncode == 0  # a second run adds to the log
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2 * len(first)
