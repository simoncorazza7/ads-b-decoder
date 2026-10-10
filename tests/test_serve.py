"""The web map's server, `python -m adsb serve`: a static server for public/."""

import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from adsb.serve import make_server


@pytest.fixture
def site(tmp_path: Path) -> Path:
    root = tmp_path / "public"
    (root / "data").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><title>map</title>", encoding="utf-8")
    (root / "data" / "aircraft.json").write_text(
        '{"now": 1.0, "messages": 0, "aircraft": []}', encoding="utf-8"
    )
    (tmp_path / "secret.txt").write_text("not for the web", encoding="utf-8")
    return root


@pytest.fixture
def server(site: Path) -> Iterator[str]:
    httpd = make_server(site, "127.0.0.1", 0)  # port 0: any free port
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def get(address: str, path: str) -> tuple[int, http.client.HTTPMessage, bytes]:
    try:
        with urllib.request.urlopen(f"http://{address}{path}", timeout=10) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, b""


def test_serves_the_page(server: str) -> None:
    status, headers, body = get(server, "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"<title>map</title>" in body


def test_serves_aircraft_json_uncached(server: str) -> None:
    status, headers, body = get(server, "/data/aircraft.json")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    assert headers["Cache-Control"] == "no-cache"  # the page polls it every second
    assert json.loads(body)["now"] == 1.0


def test_a_missing_file_is_404(server: str) -> None:
    status, _, _ = get(server, "/data/receiver.json")
    assert status == 404


def test_nothing_outside_its_directory_is_served(server: str) -> None:
    connection = http.client.HTTPConnection(server, timeout=10)
    connection.request("GET", "/../secret.txt")  # sent as is, not normalised by a client
    response = connection.getresponse()
    assert response.status == 404
    assert b"not for the web" not in response.read()
    connection.close()
