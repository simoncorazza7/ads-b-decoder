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
"""

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080  # dump1090's web port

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

    def end_headers(self) -> None:
        if self.path.split("?", 1)[0].endswith(".json"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Quiet: an open page asks for aircraft.json every second. Errors still print."""


def make_server(
    root: Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT
) -> ThreadingHTTPServer:
    """A server for the files under `root` (not started; call serve_forever).

    Port 0 picks any free port; server_address says which.
    """
    handler = functools.partial(MapRequestHandler, directory=str(root))
    return ThreadingHTTPServer((host, port), handler)
