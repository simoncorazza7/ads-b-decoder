"""The web map's server: `python -m adsb serve`.

A plain static file server for public/: index.html, and data/aircraft.json and
data/receiver.json as `python -m adsb run --json public/data` writes them. The
decoder and the server are separate programs, as dump1090 and tar1090 are, so
the same page works whether `run` replays a file or (in M8) decodes live.

Two details matter for a page that polls:
- JSON files are sent with "Cache-Control: no-cache", so the browser asks again
  every time instead of reusing a stale copy.
- Content types come from a fixed table. Python's own guess consults the Windows
  registry, which some installed programs leave mapping .js to text/plain.

By default it listens on 127.0.0.1 only, so the map (and the receiver location in
receiver.json) is visible on this machine and not to the rest of the network.

Programs written for dump1090, such as LED flight displays (stretch goal 7), poll
aircraft.json at their variant's path rather than at /data/. The data folder is
served under those prefixes too (DUMP1090_PREFIXES), so such a program needs only
this machine's address: http://HOST:8080/skyaware/data/aircraft.json, say. The
original dump1090 (antirez's) had its own format at /data.json; `run --json`
writes that as data/data.json, served at /data.json too. See docs/led_display.md.
"""

import functools
import posixpath
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080  # dump1090's web port
# Where dump1090's variants serve their JSON folder: dump1090-mutability,
# dump1090-fa (old and SkyAware) and readsb's tar1090. Each prefix + /data/ maps
# to our /data/.
DUMP1090_PREFIXES = ("/dump1090", "/dump1090-fa", "/skyaware", "/tar1090")

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class MapRequestHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with fixed content types and uncached JSON."""

    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **CONTENT_TYPES}

    def translate_path(self, path: str) -> str:
        return super().translate_path(dump1090_alias(path))

    def end_headers(self) -> None:
        if self.path.split("?", 1)[0].endswith(".json"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Quiet: an open page asks for aircraft.json every second. Errors still print."""


def dump1090_alias(path: str) -> str:
    """The request path with a dump1090 variant's data folder mapped to /data/,
    and antirez's /data.json to /data/data.json (any query dropped); any other
    path unchanged.

    The path is normalised first, so ".." can't step from the alias to something
    that isn't data, and SimpleHTTPRequestHandler then keeps it inside the root.
    """
    clean = posixpath.normpath(urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0]))
    if clean == "/data.json":  # antirez's
        return "/data/data.json"
    for prefix in DUMP1090_PREFIXES:
        if clean.startswith(prefix + "/data/"):
            return urllib.parse.quote(clean[len(prefix) :])
    return path


def display_url(host: str, port: int) -> str:
    """The aircraft.json URL to give a program written for dump1090. Listening on
    every interface (0.0.0.0), the address to use is this machine's own on the
    network, which only its owner can say for sure (ipconfig shows it)."""
    if host in ("", "0.0.0.0"):
        host = "<this machine's address>"
    return f"http://{host}:{port}/skyaware/data/aircraft.json"


def make_server(
    root: Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT
) -> ThreadingHTTPServer:
    """A server for the files under `root` (not started; call serve_forever).

    Port 0 picks any free port; server_address says which.
    """
    handler = functools.partial(MapRequestHandler, directory=str(root))
    return ThreadingHTTPServer((host, port), handler)
