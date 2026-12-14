"""data/fetch_aircraft_db.py: fetch the aircraft database, and never keep a
download that isn't it. Tested with file:// URLs, so without the network."""

import gzip
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fetch_aircraft_db", ROOT / "data" / "fetch_aircraft_db.py"
)
fetch_aircraft_db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_aircraft_db)

ENTRIES = fetch_aircraft_db.MIN_ENTRIES


def served(tmp_path: Path, content: bytes) -> str:
    path = tmp_path / "source.csv.gz"
    path.write_bytes(content)
    return path.as_uri()


def database(entries: int = ENTRIES) -> bytes:
    lines = (f"{i:06X};REG{i};B738;00;BOEING 737-800;2001;Owner;" for i in range(entries))
    return gzip.compress(("\n".join(lines) + "\n").encode("ascii"))


def test_it_fetches_the_database(tmp_path: Path) -> None:
    dest = tmp_path / "aircraft-db" / "aircraft.csv.gz"
    assert fetch_aircraft_db.fetch(served(tmp_path, database()), dest) == ENTRIES
    assert gzip.decompress(dest.read_bytes()).startswith(b"000000;REG0;B738;")
    assert not dest.with_suffix(".part").exists()


@pytest.mark.parametrize(
    "content",
    [b"<html>a page, not the file</html>", gzip.compress(b"a;b\n" * 200_000), database(500)],
)
def test_it_keeps_the_old_copy_rather_than_something_else(tmp_path: Path, content: bytes) -> None:
    dest = tmp_path / "aircraft.csv.gz"
    dest.write_bytes(b"the old copy")
    with pytest.raises(fetch_aircraft_db.NotTheDatabase):
        fetch_aircraft_db.fetch(served(tmp_path, content), dest)
    assert dest.read_bytes() == b"the old copy"
