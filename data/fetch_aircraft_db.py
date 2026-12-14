"""Fetch data/aircraft-db/aircraft.csv.gz, the aircraft database (adsb/aircraftdb.py).

Run from the repository root, in any shell:

    python data/fetch_aircraft_db.py

It downloads tar1090-db's aircraft.csv.gz (about 9 MB; updated about weekly)
and checks that it unpacks and looks like the database before replacing the
copy there, so a failed download never leaves a broken file. Run it again now
and then for newer entries. There is no SHA-256 to check against, since the
file changes; data/README.md says where it comes from and its terms.
"""

import gzip
import re
import sys
import urllib.request
import zlib
from pathlib import Path

URL = "https://github.com/wiedehopf/tar1090-db/raw/refs/heads/csv/aircraft.csv.gz"
DEST = Path(__file__).resolve().parent / "aircraft-db" / "aircraft.csv.gz"
# An entry: six hex digits, then registration, type, flags, description, year, owner.
ENTRY = re.compile(rb"[0-9A-Fa-f]{6}(;[^;\n]*){6};?")
MIN_ENTRIES = 100_000  # the real file has about 650,000


class NotTheDatabase(Exception):
    """The download isn't a gzipped aircraft.csv."""


def check(data: bytes) -> int:
    """The number of entries in a downloaded aircraft.csv.gz, or NotTheDatabase."""
    try:
        lines = gzip.decompress(data).splitlines()
    except (OSError, EOFError, zlib.error) as error:
        raise NotTheDatabase(f"it doesn't unpack ({error})") from error
    entries = sum(1 for line in lines if ENTRY.fullmatch(line))
    if entries < MIN_ENTRIES or entries < 0.99 * len(lines):
        raise NotTheDatabase(f"only {entries:,} of its {len(lines):,} lines are entries")
    return entries


def fetch(url: str, dest: Path) -> int:
    """Download the database to `dest` if it checks out, and return its number of
    entries; raise NotTheDatabase, leaving any copy already there, if not."""
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    entries = check(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    part.write_bytes(data)
    part.replace(dest)
    return entries


def main() -> int:
    try:
        entries = fetch(URL, DEST)
    except NotTheDatabase as error:
        print(f"fetch_aircraft_db: not keeping the download: {error}", file=sys.stderr)
        return 1
    print(f"{DEST}: {entries:,} aircraft, {DEST.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
