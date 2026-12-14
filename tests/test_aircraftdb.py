"""The aircraft database: registration, type and operator by ICAO address, read
from tar1090-db's aircraft.csv.gz as readsb reads it (aircraft.c updateDetails).

The tests build small files of their own, so they need neither the real
database nor a network."""

import gzip
import json
from pathlib import Path

import pytest

from adsb.aircraftdb import AircraftDatabase, AircraftInfo
from adsb.decode import decode_message
from adsb.demod import Demodulated
from adsb.encode import encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.message import check_message
from adsb.output import aircraft_json, sighting_json
from adsb.tracker import NON_ICAO, Aircraft, Tracker
from tests.test_cli import one_aircraft_file, run_cli

LINES = [
    "000001;;;10;;;Miscode - VARIOUS;",
    "4840D6;PH-BXA;B738;00;BOEING 737-800;1999;KLM Royal Dutch Airlines;",
    "484175;PH-BFY;B744;00;BOEING 747-400;;;",
    "AE1234;;C17;1001;BOEING C-17 Globemaster III;2005;United States Air Force;",
    "A00001;N1;C172;0101;CESSNA 172 Skyhawk;1979;" + "Ö" * 40 + ";",
    "A00002;REGISTRATION-TOO-LONG;B7378;00;" + "D" * 70 + ";19999;Owner;",
]


def database_file(tmp_path: Path, lines: list[str] = LINES) -> Path:
    path = tmp_path / "aircraft.csv.gz"
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8")))
    return path


@pytest.fixture
def database(tmp_path: Path) -> AircraftDatabase:
    return AircraftDatabase.load(database_file(tmp_path))


def test_an_aircraft_is_found_by_its_address(database: AircraftDatabase) -> None:
    assert len(database) == len(LINES)
    assert database.lookup(0x4840D6) == AircraftInfo(
        registration="PH-BXA",
        type_code="B738",
        flags=0,
        description="BOEING 737-800",
        year="1999",
        owner="KLM Royal Dutch Airlines",
    )
    assert database.lookup(0x484175).owner == ""
    assert database.lookup(0x4840D7) is None and database.lookup(0x000000) is None
    assert database.lookup(0xFFFFFF) is None


def test_flags_are_bits_first_digit_first(database: AircraftDatabase) -> None:
    # readsb: the n-th character of the field, if "1", sets bit n. Bit 0 is
    # military, 1 interesting, 2 PIA and 3 LADD.
    assert database.lookup(0x000001).flags == 1  # "10"
    assert database.lookup(0xAE1234).flags == 0b1001  # "1001": military and LADD
    assert database.lookup(0xA00001).flags == 0b1010  # "0101"


def test_fields_are_cut_to_readsbs_sizes(database: AircraftDatabase) -> None:
    # registration 12 bytes, type 4, description 64, owner 64, year 4; a UTF-8
    # character cut in two is dropped, as readsb's sanitize drops it.
    long = database.lookup(0xA00002)
    assert (long.registration, long.type_code, long.year) == ("REGISTRATION", "B737", "1999")
    assert long.description == "D" * 64
    assert database.lookup(0xA00001).owner == "Ö" * 32  # 2 bytes each: 64 bytes


def test_an_unsorted_file_is_read_too(tmp_path: Path) -> None:
    database = AircraftDatabase.load(database_file(tmp_path, LINES[::-1]))
    assert database.lookup(0x4840D6).registration == "PH-BXA"
    assert database.lookup(0x000001).flags == 1


def test_lines_that_are_not_entries_are_skipped(tmp_path: Path) -> None:
    lines = ["# a comment", "", "XYZ123;bad;;;;;;", "4840D6;PH-BXA;B738;00;;;;", "4840D"]
    database = AircraftDatabase.load(database_file(tmp_path, lines))
    assert len(database) == 1 and database.lookup(0x4840D6).registration == "PH-BXA"


def test_the_tracker_looks_each_aircraft_up_once_heard(database: AircraftDatabase) -> None:
    tracker = Tracker(database=database)
    msg = encode_extended_squitter(0x4840D6, identification_me("KLM1023", tc=4))
    message = check_message(msg, 112, frozenset())
    assert message is not None
    tracker.update(Demodulated(0, 0.0, 0.0, message, -20.0, 10.0), decode_message(message))
    assert tracker.aircraft[0x4840D6].info.registration == "PH-BXA"
    # A non-ICAO address is never in the database, even if its six digits are.
    assert Tracker(database=database).lookup(0x4840D6 | NON_ICAO) is None


def test_aircraft_json_has_readsbs_database_keys_in_its_order(database: AircraftDatabase) -> None:
    # readsb (json_out.c), with its long-type option: after flight, r, t, dbFlags
    # (when not 0), desc, ownOp and year, each only when known.
    tracker = Tracker(database=database)
    for key in (0x4840D6, 0xAE1234, 0x484175):
        tracker.aircraft[key] = Aircraft(key=key, last_seen_s=1.0, info=database.lookup(key))
    by_hex = {a["hex"]: a for a in aircraft_json(tracker, now_s=2.0)["aircraft"]}
    klm = by_hex["4840d6"]
    assert list(klm)[:7] == ["hex", "r", "t", "desc", "ownOp", "year", "messages"]
    assert (klm["r"], klm["t"], klm["desc"]) == ("PH-BXA", "B738", "BOEING 737-800")
    assert "dbFlags" not in klm
    military = by_hex["ae1234"]
    assert list(military)[:4] == ["hex", "t", "dbFlags", "desc"] and military["dbFlags"] == 9
    assert list(by_hex["484175"])[:4] == ["hex", "r", "t", "desc"]


def test_a_sighting_names_the_aircraft(database: AircraftDatabase) -> None:
    a = Aircraft(key=0x4840D6, last_seen_s=1.0, messages=3, info=database.lookup(0x4840D6))
    a.callsign = "KLM1023"
    data = sighting_json(a, epoch_s=0.0)
    assert list(data)[:6] == ["hex", "flight", "r", "t", "desc", "ownOp"]
    assert (data["r"], data["ownOp"]) == ("PH-BXA", "KLM Royal Dutch Airlines")


def test_run_reads_the_database_it_is_given(tmp_path: Path) -> None:
    out = tmp_path / "data"
    args = ["--json", str(out), "--aircraft-db", str(database_file(tmp_path))]
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp_path)), *args)
    assert result.returncode == 0, result.stderr
    (a,) = json.loads((out / "aircraft.json").read_text(encoding="utf-8"))["aircraft"]
    assert (a["hex"], a["r"], a["t"]) == ("4840d6", "PH-BXA", "B738")
    assert "aircraft database: 6 aircraft" in result.stderr


def test_run_says_when_the_database_is_missing(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv.gz"
    ifile = one_aircraft_file(tmp_path)
    result = run_cli("run", "--ifile", str(ifile), "--aircraft-db", str(missing))
    assert result.returncode == 0, result.stderr  # it carries on without one
    assert "no aircraft database" in result.stderr and "fetch_aircraft_db.py" in result.stderr
