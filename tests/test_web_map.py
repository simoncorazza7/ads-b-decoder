"""public/index.html, the web map: what can be checked without a browser.

Whether it shows the traffic correctly is checked in a browser against a replayed
scenario (docs/m7_evidence.md); these tests pin down its contract with the rest.
"""

import re
from pathlib import Path

from adsb.config import load_config
from adsb.health import STRONG_WARN
from adsb.output import HISTORY_INTERVAL_S, HISTORY_SIZE

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "public" / "index.html"


def page() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_leaflet_is_pinned_and_checked() -> None:
    # One stylesheet and one script, each at an exact version with a hash, so a
    # changed file on the CDN is refused rather than run.
    tags = re.findall(r"<(?:link|script)[^>]*leaflet@[^>]*>", page())
    assert len(tags) == 2
    for tag in tags:
        assert "leaflet@1.9.4/dist/" in tag
        assert re.search(r'integrity="sha256-[A-Za-z0-9+/]{43}="', tag)
        assert 'crossorigin=""' in tag


def test_page_reads_what_run_writes() -> None:
    text = page()
    assert "data/aircraft.json" in text
    assert "data/receiver.json" in text
    assert "data/range.json" in text  # the coverage outline (stretch goal 5)


def test_page_uses_readsb_field_names() -> None:
    text = page()
    fields = ("hex", "flight", "alt_baro", "alt_geom", "track", "lat", "lon", "seen_pos", "squawk")
    fields += ("baro_rate", "geom_rate")
    status = ("emergency", "nav_altitude_mcp", "nav_heading", "nav_qnh", "nav_modes")
    comm_b = ("ias", "tas", "mach", "wd", "ws", "oat", "tat")
    for field in (*fields, *status, *comm_b):
        assert re.search(rf"\.{field}\b", text), field


def test_page_holds_no_receiver_location() -> None:
    # The location comes from data/receiver.json at run time, never from the page.
    receiver = load_config(ROOT).receiver
    if receiver is not None:
        lat, lon = receiver
        assert str(lat) not in page() and str(lon) not in page()


def test_page_tells_live_time_from_file_time() -> None:
    # Live, "now" is Unix time (as readsb's is); replaying a file, it is time into the file.
    text = page()
    assert "data.now > 1e9" in text and "file time" in text


def test_page_shows_an_aircraft_on_the_ground() -> None:
    # readsb, and so aircraft.json, puts "ground" in alt_baro for a surface position.
    assert 'a.alt_baro === "ground"' in page()


def test_page_names_the_country_of_registration() -> None:
    # From data/countries.json, which `run --json` writes, as tar1090 does in the browser.
    text = page()
    assert "data/countries.json" in text and "Registered in" in text


def test_the_list_beside_the_map_sorts_by_every_column() -> None:
    text = page()
    for key in ("name", "type", "alt", "gs", "dist", "country"):
        assert f'data-key="{key}"' in text, key
    assert "aria-sort" in text  # the sorted column says so to screen readers too


def test_altitude_colours_are_the_validated_ramp() -> None:
    # One hue, light to dark, low to high: checked with the dataviz skill's validator as
    # an ordinal ramp against the map's background (#f2efe9). Change them only by
    # re-running it. Ground, unknown and emergency sit outside the ramp, with a legend.
    text = page()
    colours = re.findall(r'under: [\w,]+, colour: "(#[0-9a-f]{6})"', text)
    assert colours == ["#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    assert "legend" in text and "altitude unknown" in text and "on the ground" in text


def test_page_shows_the_receivers_last_minute_from_stats_json() -> None:
    # stats.json (adsb/stats.py) in dump1090-fa's layout: the last whole minute, or
    # before there is one, the minute so far.
    text = page()
    assert "data/stats.json" in text
    for field in ("last1min", "latest", "local.signal", "local.noise", "strong_signals"):
        assert field in text, field
    # The page warns of strong signals at the same share as `adsb check` does.
    warn = re.search(r"const STRONG_WARN = ([\d.]+);", text)
    assert warn is not None and float(warn.group(1)) == STRONG_WARN


def test_the_selected_aircraft_shows_its_track_from_the_history_files() -> None:
    # Picking an aircraft draws its track for as far back as the history files go
    # (adsb/output.py), filled in from them when the page opens.
    text = page()
    assert "history_${" in text and "receiver.history" in text
    track = re.search(r"const TRACK_S = (\d+);", text)
    assert track is not None and int(track.group(1)) == HISTORY_SIZE * HISTORY_INTERVAL_S


def test_the_popup_names_the_aircraft_from_the_database() -> None:
    # readsb's keys from the aircraft database (adsb/aircraftdb.py): registration,
    # type, description, owner or operator, year, and the military flag (bit 0).
    text = page()
    for field in ("r", "t", "desc", "ownOp", "year", "dbFlags"):
        assert re.search(rf"\ba\.{field}\b", text), field
    assert "a.dbFlags & 1" in text
