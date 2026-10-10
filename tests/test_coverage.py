"""The receiver's coverage: the farthest position heard in each direction (stretch goal 5)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.coverage import SECTOR_DEG, RangeOutline, bearing_deg
from adsb.scenario import _destination
from adsb.tracker import Tracker
from tests.test_tracker import ICAO, NEAR, feed, fix_pair, position

HOME = (52.0, 4.5)  # a public test location


# --- Bearing ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("to", "expected"),
    [((53.0, 4.5), 0.0), ((51.0, 4.5), 180.0), ((0.0, 1.0), None), ((0.0, -1.0), None)],
)
def test_bearing_along_meridians_and_the_equator(to: tuple[float, float], expected) -> None:
    if expected is not None:
        assert bearing_deg(*HOME, *to) == pytest.approx(expected)
    else:  # along the equator: due east or due west
        assert bearing_deg(0.0, 0.0, *to) == pytest.approx(90.0 if to[1] > 0 else 270.0)


def test_bearing_across_the_date_line() -> None:
    assert bearing_deg(0.0, 179.5, 0.0, -179.5) == pytest.approx(90.0)


@given(st.floats(0, 360, exclude_max=True), st.floats(1, 300))
def test_bearing_points_back_at_where_it_went(bearing: float, distance_nm: float) -> None:
    there = _destination(*HOME, bearing, distance_nm)
    turn = (bearing_deg(*HOME, *there) - bearing + 180) % 360 - 180
    assert abs(turn) < 1e-6


# --- The outline -----------------------------------------------------------------------


def test_the_farthest_in_each_sector_wins() -> None:
    outline = RangeOutline(HOME)
    # Mid-sector bearings: a point exactly on an edge may round either way.
    for bearing, nm in [(11, 50), (12, 80), (13, 60), (202, 120)]:
        outline.add(*_destination(*HOME, bearing, nm), 30_000, float(nm))
    sectors = {s["bearing"]: s for s in outline.to_json()["sectors"]}
    assert set(sectors) == {10, 200}  # 10-15 degrees, and 200-205
    assert sectors[10]["range_nm"] == pytest.approx(80, abs=0.01)
    assert (sectors[10]["alt_baro"], sectors[10]["time"]) == (30_000, 80.0)
    assert sectors[200]["range_nm"] == pytest.approx(120, abs=0.01)


@pytest.mark.parametrize(
    ("bearing", "sector_start"), [(0.001, 0), (4.999, 0), (5.001, 5), (359.999, 355)]
)
def test_sector_edges(bearing: float, sector_start: int) -> None:
    outline = RangeOutline(HOME)
    outline.add(*_destination(*HOME, bearing, 100), None, 0.0)
    (sector,) = outline.to_json()["sectors"]
    assert sector["bearing"] == sector_start
    assert "alt_baro" not in sector  # unknown altitude: left out, like aircraft.json


def test_there_are_72_sectors_of_5_degrees() -> None:
    assert SECTOR_DEG == 5
    assert RangeOutline(HOME).to_json()["sector_deg"] == 5


def test_the_outline_reloads_for_the_same_receiver() -> None:
    outline = RangeOutline(HOME)
    outline.add(*_destination(*HOME, 92, 150), 35_000, 1.0)
    saved = outline.to_json()
    again = RangeOutline.from_json(saved, HOME)
    assert again is not None and again.to_json() == saved
    again.add(*_destination(*HOME, 92, 100), 35_000, 2.0)  # nearer: the old point stays
    assert again.to_json() == saved


@pytest.mark.parametrize(
    "change", [{"receiver": [52.5, 4.5]}, {"sector_deg": 10}, {"sectors": "nonsense"}]
)
def test_an_outline_for_another_receiver_starts_afresh(change: dict) -> None:
    saved = RangeOutline(HOME).to_json() | change
    assert RangeOutline.from_json(saved, HOME) is None


# --- Fed by the tracker's accepted fixes ----------------------------------------------


def test_only_accepted_fixes_count() -> None:
    outline = RangeOutline(HOME)
    tracker = Tracker(
        receiver=HOME,
        on_fix=lambda a, fix: outline.add(fix.lat_deg, fix.lon_deg, a.alt_baro_ft, fix.t_s),
    )
    fix_pair(tracker, *NEAR, 1.0)
    assert len(outline.to_json()["sectors"]) == 1
    # A frame 400 NM away a second later: the motion check rejects it, so no point.
    far = _destination(*NEAR, 0, 400)
    assert feed(tracker, position(*far, odd=False), 2.0) is None
    assert len(outline.to_json()["sectors"]) == 1
    assert tracker.aircraft[ICAO].position is not None
