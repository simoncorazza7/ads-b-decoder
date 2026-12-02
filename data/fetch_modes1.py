"""Fetch data/modes1.bin, the test recording, and check it is the right file.

Run from the repository root, in any shell:

    python data/fetch_modes1.py

It downloads the file from antirez's dump1090 repository, pinned to the commit
data/README.md names (about 700 KB), and checks its SHA-256 before keeping it. A
copy already there is checked and left alone. GitHub Actions runs this before
the tests (.github/workflows/tests.yml).
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/antirez/dump1090/"
    "7ca5a4b3a40293343be92f4b9840259935340597/testfiles/modes1.bin"
)
SHA256 = "3a33e16025da8669149c780075950b4e908ca036ea21f9583c113f60d5fb3094"
DEST = Path(__file__).resolve().parent / "modes1.bin"


class WrongFile(Exception):
    """The file's SHA-256 isn't the one expected."""


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, dest: Path, sha256: str) -> str:
    """Make sure `dest` holds the file with this SHA-256, downloading it if it is
    missing. Returns what happened; raises WrongFile rather than keep a wrong copy."""
    if dest.is_file():
        found = sha256_of(dest)
        if found != sha256:
            raise WrongFile(f"{dest} is there but its SHA-256 is {found}, not {sha256}")
        return "already there"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response:
        part.write_bytes(response.read())
    found = sha256_of(part)
    if found != sha256:
        part.unlink()
        raise WrongFile(f"the download's SHA-256 is {found}, not {sha256}")
    part.replace(dest)
    return "fetched"


def main() -> int:
    try:
        outcome = fetch(URL, DEST, SHA256)
    except WrongFile as error:
        print(f"fetch_modes1: {error}", file=sys.stderr)
        return 1
    print(f"{DEST}: {outcome}, SHA-256 checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
