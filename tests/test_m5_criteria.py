"""M5 acceptance: tracking a synthetic scenario, and modes1.bin against pyModeS.

Criterion 1 feeds a scenario's messages straight to the tracker (the demodulator
is M4's business and slow in Python); docs/m5_evidence.py runs the whole chain.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyModeS
import pytest

from adsb.decode import decode_extended_squitter
from adsb.demod import Demodulated, demodulate_chunks
from adsb.io import read_chunks
from adsb.message import KnownAddresses, check_message, to_hex
from adsb.output import aircraft_json, write_json_atomic
from adsb.scenario import random_aircraft, schedule
from adsb.tracker import Fix, Tracker
from tests.geo import distance_m

ROOT = Path(__file__).resolve().parents[1]
MODES1 = ROOT / "data" / "modes1.bin"
TEST_RECEIVER = (52.0, 4.5)  # a public test location


# --- Criterion 1: every aircraft in a synthetic scenario within 10 m ---------


def test_every_scenario_aircraft_is_tracked_within_10_m() -> None:
    rng = np.random.default_rng(11)
    fleet = random_aircraft(20, TEST_RECEIVER, 60.0, rng=rng)
    plan = schedule(fleet, 60.0, amplitude=1.0, rng=rng)
    tracker = Tracker(receiver=TEST_RECEIVER)
    known = KnownAddresses()
    errors: dict[str, list[float]] = {}
    for tx, truth in plan:
        message = check_message(tx.msg, tx.nbits, known.at(truth.t_s))
        assert message is not None
        d = Demodulated(truth.sample, truth.offset_samples, truth.t_s, message, -20.0, 1.0)
        fix = tracker.update(d, decode_extended_squitter(message))
        if fix is not None:
            errors.setdefault(truth.icao, []).append(
                distance_m(truth.lat_deg, truth.lon_deg, fix.lat_deg, fix.lon_deg)
            )
    assert len(errors) == 20  # every aircraft got positions
    assert max(max(e) for e in errors.values()) <= 10.0
    assert min(len(e) for e in errors.values()) > 100  # and kept them, at about 2 Hz


# --- Criterion 2: modes1.bin against pyModeS batch ------------------------------

# modes1.bin has its gaps cut out: about 2 minutes of flight in 0.178 s (see
# data/README.md). Stretching its times by this factor gives roughly real time.
STRETCH = 750


@pytest.fixture(scope="module")
def modes1() -> list[Demodulated]:
    if not MODES1.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it as data/README.md describes")
    return list(demodulate_chunks(read_chunks(MODES1), KnownAddresses()))


def track(messages: list[Demodulated]) -> list[Fix | None]:
    tracker = Tracker()
    return [tracker.update(d, decode_extended_squitter(d.message)) for d in messages]


def pymodes_positions(messages: list[Demodulated]) -> list[tuple[float, float] | None]:
    hexes = [to_hex(d.message.raw, d.message.nbits) for d in messages]
    decoded = pyModeS.decode(hexes, timestamps=[d.t_s for d in messages])
    return [
        (r["latitude"], r["longitude"]) if r.get("latitude") is not None else None for r in decoded
    ]


def test_in_file_time_pymodes_finds_no_positions_because_of_its_altitude_check(modes1) -> None:
    ours = track(modes1)
    assert sum(f is not None for f in ours) > 80
    assert all(p is None for p in pymodes_positions(modes1))
    # Why: pyModeS rejects a position frame whose altitude differs from the last
    # accepted one by more than max(500 ft, 100 ft/s x elapsed). The file's first
    # two position frames are 1,175 ft apart but only 11.6 ms apart in file time.
    # The second is rejected, the anchor never moves, and every later frame is
    # further still from it. Our position policy has no altitude check.
    positions = [
        (d.t_s, decode_extended_squitter(d.message).alt_baro_ft)
        for d in modes1
        if d.message.df == 17 and 9 <= (d.message.raw >> 51) & 0x1F <= 18
    ]
    (t1, alt1), (t2, alt2) = positions[:2]
    assert abs(alt2 - alt1) > max(500.0, 100.0 * (t2 - t1))


def test_in_stretched_time_every_pymodes_position_is_one_of_ours(modes1) -> None:
    stretched = [replace(d, t_s=d.t_s * STRETCH) for d in modes1]
    ours = track(stretched)
    theirs = pymodes_positions(stretched)
    fixes = [(i, f) for i, f in enumerate(ours) if f is not None]
    same_message = later_message = 0
    for k, position in enumerate(theirs):
        if position is None:
            continue
        # The same position, to a millimetre, at this message or a later one:
        # pyModeS writes a pair's position into the older half of the pair too,
        # and fills in its first positions once three agree.
        matches = [i for i, f in fixes if distance_m(*position, f.lat_deg, f.lon_deg) < 1e-3]
        assert matches, f"pyModeS position at message {k} matches none of ours"
        assert min(matches) >= k
        if k in matches:
            same_message += 1
        else:
            later_message += 1
    assert same_message + later_message > 80
    assert same_message > 30


# --- Criterion 3: an aircraft.json snapshot ---------------------------------------

SNAPSHOT = ROOT / "tests" / "golden" / "aircraft_snapshot.json"


def snapshot_text(tmp_dir: Path) -> str:
    """aircraft.json after 30 s of a seeded 3-aircraft scenario, as `run` would write it.

    Regenerate tests/golden/aircraft_snapshot.json with tests/update_snapshot.py,
    and only when the output format changes on purpose; review the diff first.
    """
    rng = np.random.default_rng(7)
    fleet = random_aircraft(3, TEST_RECEIVER, 30.0, rng=rng)
    tracker = Tracker(receiver=TEST_RECEIVER)
    for tx, truth in schedule(fleet, 30.0, amplitude=1.0, rng=rng):
        message = check_message(tx.msg, tx.nbits, frozenset())
        assert message is not None
        rssi = -20.0 - 0.1 * (truth.sample % 50)  # varied but deterministic
        d = Demodulated(truth.sample, truth.offset_samples, truth.t_s, message, rssi, 1.0)
        tracker.update(d, decode_extended_squitter(message))
    path = tmp_dir / "aircraft.json"
    write_json_atomic(path, aircraft_json(tracker, now_s=30.0))
    return path.read_text(encoding="utf-8")


def test_aircraft_json_matches_the_snapshot(tmp_path: Path) -> None:
    assert snapshot_text(tmp_path) == SNAPSHOT.read_text(encoding="utf-8")
