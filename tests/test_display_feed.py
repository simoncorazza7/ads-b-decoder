"""What an LED flight display, or anything else that polls a dump1090 URL, gets
from us (stretch goal 7).

This stands in for the display: `run --json` writes the files, `serve`'s server
hands them out, and the display fetches them over HTTP at the paths dump1090's
variants use. They are checked against dump1090-fa's description of its JSON
(README-json.md, read 2026-10-10), the format such displays are written for.
"""

import gzip
import json
import re
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from adsb.serve import make_server
from tests.test_cli import RECEIVER, one_aircraft_file, run_cli

# Every key README-json.md says an aircraft may have ...
DUMP1090_FA_AIRCRAFT_KEYS = frozenset(
    "hex type flight alt_baro alt_geom gs ias tas mach track track_rate roll mag_heading"
    " true_heading baro_rate geom_rate squawk emergency category nav_qnh nav_altitude_mcp"
    " nav_altitude_fms nav_heading nav_modes lat lon nic rc seen_pos version nic_baro nac_p"
    " nac_v sil sil_type gva sda modea modec mlat tisb messages seen rssi".split()
)
# ... and readsb's additions that we also write: wind and temperature from Comm-B,
# the distance and bearing from the receiver, and the aircraft database's entry.
READSB_EXTRAS = frozenset(
    {"wd", "ws", "oat", "tat", "r_dst", "r_dir", "r", "t", "dbFlags", "desc", "ownOp", "year"}
)

NUMBER = (int, float)
TYPES: dict[str, Any] = {
    "hex": str,
    "flight": str,
    "alt_baro": (int, str),  # feet, or "ground"
    "gs": NUMBER,
    "track": NUMBER,
    "baro_rate": int,
    "squawk": str,
    "category": str,
    "lat": NUMBER,
    "lon": NUMBER,
    "seen_pos": NUMBER,
    "messages": int,
    "seen": NUMBER,
    "rssi": NUMBER,
    "r": str,
    "t": str,
    "desc": str,
}
PATHS = ["/dump1090/data", "/dump1090-fa/data", "/skyaware/data", "/tar1090/data", "/data"]


@pytest.fixture(scope="module")
def feed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """The base URL of a server for what `run --json` wrote from one aircraft."""
    tmp: Path = tmp_path_factory.mktemp("feed")
    site = tmp / "public"
    site.mkdir()
    (site / "index.html").write_text("<!doctype html><title>map</title>", encoding="utf-8")
    # Its own small aircraft database, so the feed is the same with or without the
    # real one in data/aircraft-db/.
    database = tmp / "aircraft.csv.gz"
    database.write_bytes(gzip.compress(b"4840D6;PH-BXA;B738;00;BOEING 737-800;;;\n"))
    args = ["--json", str(site / "data"), "--receiver", RECEIVER, "--aircraft-db", str(database)]
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp)), *args)
    assert result.returncode == 0, result.stderr
    httpd = make_server(site, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def fetch(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10) as response:
        assert response.headers["Content-Type"] == "application/json"
        return json.loads(response.read())


@pytest.mark.parametrize("path", PATHS)
def test_aircraft_json_is_where_dump1090_keeps_it(feed: str, path: str) -> None:
    assert [a["hex"] for a in fetch(f"{feed}{path}/aircraft.json")["aircraft"]] == ["4840d6"]


def test_aircraft_json_follows_dump1090_fa(feed: str) -> None:
    data = fetch(f"{feed}/skyaware/data/aircraft.json")
    assert isinstance(data["now"], NUMBER) and isinstance(data["messages"], int)
    (a,) = data["aircraft"]
    assert set(a) <= DUMP1090_FA_AIRCRAFT_KEYS | READSB_EXTRAS
    for key, kind in TYPES.items():
        assert key not in a or isinstance(a[key], kind), key
    # What a display shows: who, where, how high, how fast and which way.
    assert re.fullmatch(r"~?[0-9a-f]{6}", a["hex"])
    assert a["flight"] == "KLM1023 "  # 8 characters, as README-json.md says
    assert (a["r"], a["t"], a["desc"]) == ("PH-BXA", "B738", "BOEING 737-800")  # readsb's
    assert re.fullmatch(r"[A-D][0-7]", a["category"])
    assert a["alt_baro"] == 38_000 and a["baro_rate"] == -832
    assert abs(a["lat"] - 52.3) < 1e-3 and abs(a["lon"] - 4.8) < 1e-3
    assert round(a["gs"]) == 159 and 0 <= a["track"] < 360
    assert a["messages"] == 4 and a["seen"] >= 0 and a["seen_pos"] >= 0 and a["rssi"] < 0


def test_receiver_json_follows_dump1090_fa(feed: str) -> None:
    data = fetch(f"{feed}/dump1090/data/receiver.json")
    assert isinstance(data["version"], str)
    assert data["refresh"] == 1000  # ms between aircraft.json updates
    assert data["history"] == 1  # history_0.json only: the file is shorter than 30 s
    assert (data["lat"], data["lon"]) == (52.0, 4.5)


@pytest.mark.parametrize("path", PATHS)
def test_history_files_are_where_dump1090_keeps_them(feed: str, path: str) -> None:
    # history_N.json is aircraft.json as it was (README-json.md); SkyAware and
    # tar1090 read them for the trails so far when a page opens.
    assert fetch(f"{feed}{path}/history_0.json") == fetch(f"{feed}{path}/aircraft.json")
