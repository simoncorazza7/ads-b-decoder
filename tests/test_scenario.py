"""Synthetic traffic: aircraft paths, message schedules and ground truth."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from adsb.decode import decode_extended_squitter
from adsb.decode.ident import Identification
from adsb.decode.position import AirbornePosition, cpr_local
from adsb.decode.velocity import GroundVelocity
from adsb.encode.ident import identification_me
from adsb.message import check_message, from_hex
from adsb.scenario import (
    Aircraft,
    TruthRecord,
    from_messages,
    random_aircraft,
    read_truth,
    schedule,
    write_truth,
)
from adsb.synth import HI_RATE_HZ, OVERSAMPLE
from tests.geo import distance_m

RECEIVER = (52.0, 4.5)  # a public test location, not anyone's receiver
NM_M = 1852.0


def make(n: int = 3, duration_s: float = 60.0, seed: int = 1) -> list[Aircraft]:
    return random_aircraft(n, RECEIVER, duration_s, rng=np.random.default_rng(seed))


def plan(aircraft: list[Aircraft], duration_s: float, seed: int = 2):
    return schedule(aircraft, duration_s, amplitude=40.0, rng=np.random.default_rng(seed))


# --- Aircraft ----------------------------------------------------------------


def test_aircraft_are_plausible_and_distinct() -> None:
    fleet = make(50, duration_s=300)
    assert len({a.icao for a in fleet}) == 50
    for a in fleet:
        assert 0 < a.icao < 1 << 24
        identification_me(a.callsign)  # encodable
        assert 10 * NM_M <= distance_m(*RECEIVER, a.lat0_deg, a.lon0_deg) <= 120 * NM_M
        assert 140 <= math.hypot(a.v_e_kt, a.v_n_kt) <= 490
        assert float(a.v_e_kt).is_integer() and float(a.v_n_kt).is_integer()
        assert 1 <= a.category <= 5
        assert abs(a.freq_offset_hz) <= 100e3
        for t in (0.0, 300.0):
            assert 1000 <= a.alt_at(t) <= 45000


def test_aircraft_move_at_their_stated_velocity() -> None:
    for a in make(10):
        start, end = a.position_at(0.0), a.position_at(60.0)
        expected_m = math.hypot(a.v_e_kt, a.v_n_kt) * NM_M / 60  # one minute at that speed
        assert distance_m(*start, *end) == pytest.approx(expected_m, rel=0.01)


def test_receiver_near_a_pole_is_refused() -> None:
    with pytest.raises(ValueError):
        random_aircraft(1, (80.0, 0.0), 60.0, rng=np.random.default_rng(0))


# --- Schedules ---------------------------------------------------------------


def test_message_rates_are_realistic() -> None:
    duration = 100.0
    plan_ = plan(make(1), duration)
    counts = Counter(truth.kind for _, truth in plan_)
    assert counts["position"] == pytest.approx(2 * duration, rel=0.1)
    assert counts["velocity"] == pytest.approx(2 * duration, rel=0.1)
    assert counts["all_call"] == pytest.approx(1 * duration, rel=0.1)
    assert counts["identification"] == pytest.approx(0.2 * duration, abs=3)


def test_position_frames_alternate_even_and_odd() -> None:
    for icao in {a.icao for a in make(3)}:
        frames = [
            t.cpr_odd for _, t in plan(make(3), 30.0) if t.icao == icao and t.kind == "position"
        ]
        assert all(a != b for a, b in zip(frames, frames[1:], strict=False))


def test_every_message_fits_in_the_file_and_is_sorted() -> None:
    plan_ = plan(make(5), 20.0)
    starts = [tx.start_hi for tx, _ in plan_]
    assert starts == sorted(starts)
    assert all(0 <= s and s / HI_RATE_HZ + 120e-6 <= 20.0 for s in starts)


def test_same_seed_same_schedule() -> None:
    assert plan(make(), 10.0, seed=5) == plan(make(), 10.0, seed=5)
    assert plan(make(), 10.0, seed=5) != plan(make(), 10.0, seed=6)


def test_truth_timing_matches_the_transmission() -> None:
    for tx, truth in plan(make(2), 5.0):
        assert truth.t_s == tx.start_hi / HI_RATE_HZ
        centre = (tx.start_hi + OVERSAMPLE / 2) / OVERSAMPLE  # preamble slot 0 centre
        assert truth.sample + truth.offset_samples == pytest.approx(centre)
        assert -0.5 <= truth.offset_samples < 0.5
        assert truth.hex == f"{tx.msg:0{tx.nbits // 4}X}"


def test_every_message_decodes_to_the_truth() -> None:
    for _, truth in plan(make(4), 30.0):
        message = check_message(*from_hex(truth.hex), frozenset())
        assert message is not None and message.icao == int(truth.icao, 16)
        if truth.kind == "all_call":
            assert message.df == 11 and message.confirms_address
            continue
        decoded = decode_extended_squitter(message)
        if truth.kind == "identification":
            assert isinstance(decoded, Identification) and decoded.callsign == truth.callsign
        elif truth.kind == "velocity":
            assert isinstance(decoded, GroundVelocity)
            assert (decoded.v_e_kt, decoded.v_n_kt) == (truth.v_e_kt, truth.v_n_kt)
            assert abs(decoded.vrate_fpm - truth.vrate_fpm) <= 32
            assert decoded.vrate_source == "BARO"
        else:
            assert isinstance(decoded, AirbornePosition) and decoded.cpr_odd == truth.cpr_odd
            assert abs(decoded.alt_baro_ft - truth.alt_ft) <= 12.5
            fix = cpr_local(
                decoded.lat_cpr,
                decoded.lon_cpr,
                odd=decoded.cpr_odd,
                ref_lat=truth.lat_deg,
                ref_lon=truth.lon_deg,
            )
            assert distance_m(truth.lat_deg, truth.lon_deg, *fix) <= 10


# --- Given messages ----------------------------------------------------------


MESSAGES = [(int(h, 16), 4 * len(h)) for h in ["8D4840D6202CC371C32CE0576098", "5D484FDEA248E3"]]


def test_given_messages_are_spaced_by_the_gap() -> None:
    plan_ = from_messages(
        MESSAGES * 10,
        gap_s=1e-3,
        overlap=0.0,
        amplitude=40.0,
        max_freq_offset_hz=0.0,
        rng=np.random.default_rng(0),
    )
    starts = [tx.start_hi for tx, _ in plan_]
    gaps = np.diff(starts) / HI_RATE_HZ
    assert np.all((gaps >= 1e-3) & (gaps < 1e-3 + 0.5e-6))  # plus a random sub-sample
    assert [truth.kind for _, truth in plan_] == ["given"] * 20


def test_given_messages_can_overlap() -> None:
    plan_ = from_messages(
        MESSAGES * 200,
        gap_s=1e-3,
        overlap=0.5,
        amplitude=40.0,
        max_freq_offset_hz=50e3,
        rng=np.random.default_rng(0),
    )
    starts = np.array([tx.start_hi for tx, _ in plan_]) / HI_RATE_HZ
    overlapping = np.mean(np.diff(starts) < 120e-6)
    assert overlapping == pytest.approx(0.5, abs=0.07)


# --- Truth file ---------------------------------------------------------------


def test_truth_file_round_trips(tmp_path: Path) -> None:
    records = [truth for _, truth in plan(make(2), 5.0)]
    path = tmp_path / "x.truth.jsonl"
    write_truth(path, records)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(records)
    assert all(isinstance(json.loads(line), dict) for line in lines)
    assert read_truth(path) == records


def test_truth_record_is_a_frozen_dataclass() -> None:
    record = plan(make(1), 2.0)[0][1]
    assert isinstance(record, TruthRecord)
    with pytest.raises(AttributeError):
        record.kind = "x"  # type: ignore[misc]


def test_truth_files_are_gitignored() -> None:
    root = Path(__file__).resolve().parents[1]
    assert "data/*.jsonl" in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
