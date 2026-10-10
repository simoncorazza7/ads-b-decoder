"""The web map's server, `python -m adsb serve`: a static server for public/."""

import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from adsb.serve import display_url, make_server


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


@pytest.mark.parametrize("prefix", ["/dump1090", "/dump1090-fa", "/skyaware", "/tar1090"])
def test_dump1090_paths_give_the_same_data(server: str, prefix: str) -> None:
    # A display set up for dump1090 (stretch goal 7) asks at its variant's path.
    status, headers, body = get(server, f"{prefix}/data/aircraft.json?_=1")
    assert status == 200
    assert headers["Cache-Control"] == "no-cache"
    assert body == get(server, "/data/aircraft.json")[2]


@pytest.mark.parametrize(
    "path",
    [
        "/dump1090/",  # only the data folder is aliased, not the page
        "/dump1090/index.html",
        "/dump1090/data/../index.html",
        "/skyaware/aircraft.json",
        "/dump1090/data/../../secret.txt",
        "/tar1090x/data/aircraft.json",  # a prefix must match whole
        "/skyaware/data.json",  # antirez's file is aliased at the top only
    ],
)
def test_nothing_but_the_data_is_aliased(server: str, path: str) -> None:
    connection = http.client.HTTPConnection(server, timeout=10)
    connection.request("GET", path)  # sent as is, not normalised by a client
    response = connection.getresponse()
    assert response.status == 404
    assert b"not for the web" not in response.read()
    connection.close()


def test_data_json_is_where_antirez_kept_it(site: Path, server: str) -> None:
    # Programs written for antirez's dump1090 poll /data.json, at the top.
    (site / "data" / "data.json").write_bytes(b"[\n]\n")
    status, headers, body = get(server, "/data.json?_=1")
    assert status == 200 and headers["Content-Type"] == "application/json"
    assert headers["Cache-Control"] == "no-cache"
    assert body == b"[\n]\n"


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("127.0.0.1", "http://127.0.0.1:8080/skyaware/data/aircraft.json"),
        ("192.168.1.20", "http://192.168.1.20:8080/skyaware/data/aircraft.json"),
        # Every interface: another device must use this machine's own address.
        ("0.0.0.0", "http://<this machine's address>:8080/skyaware/data/aircraft.json"),
        ("", "http://<this machine's address>:8080/skyaware/data/aircraft.json"),
    ],
)
def test_the_url_a_display_polls(host: str, url: str) -> None:
    assert display_url(host, 8080) == url


def test_nothing_outside_its_directory_is_served(server: str) -> None:
    connection = http.client.HTTPConnection(server, timeout=10)
    connection.request("GET", "/../secret.txt")  # sent as is, not normalised by a client
    response = connection.getresponse()
    assert response.status == 404
    assert b"not for the web" not in response.read()
    connection.close()
