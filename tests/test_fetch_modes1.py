"""data/fetch_modes1.py: fetch the test recording and refuse a wrong copy. Tested
with file:// URLs, so without the network."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_modes1", ROOT / "data" / "fetch_modes1.py")
fetch_modes1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_modes1)

CONTENT = bytes(range(256)) * 10


def source(tmp_path: Path) -> tuple[str, str]:
    """A file:// URL serving CONTENT, and CONTENT's SHA-256."""
    path = tmp_path / "source.bin"
    path.write_bytes(CONTENT)
    return path.as_uri(), hashlib.sha256(CONTENT).hexdigest()


def test_it_fetches_and_checks_the_file(tmp_path: Path) -> None:
    url, sha256 = source(tmp_path)
    dest = tmp_path / "data" / "modes1.bin"
    assert fetch_modes1.fetch(url, dest, sha256) == "fetched"
    assert dest.read_bytes() == CONTENT


def test_a_good_copy_already_there_is_kept(tmp_path: Path) -> None:
    url, sha256 = source(tmp_path)
    dest = tmp_path / "modes1.bin"
    dest.write_bytes(CONTENT)
    assert fetch_modes1.fetch("file:///nowhere/at/all", dest, sha256) == "already there"


def test_a_wrong_download_is_refused_and_not_kept(tmp_path: Path) -> None:
    url, _ = source(tmp_path)
    dest = tmp_path / "modes1.bin"
    with pytest.raises(fetch_modes1.WrongFile):
        fetch_modes1.fetch(url, dest, "0" * 64)
    assert not dest.exists() and not dest.with_suffix(".bin.part").exists()


def test_a_wrong_copy_already_there_is_reported_not_replaced(tmp_path: Path) -> None:
    url, sha256 = source(tmp_path)
    dest = tmp_path / "modes1.bin"
    dest.write_bytes(b"something else")
    with pytest.raises(fetch_modes1.WrongFile):
        fetch_modes1.fetch(url, dest, sha256)
    assert dest.read_bytes() == b"something else"


def test_the_pinned_values_are_data_readme_s() -> None:
    readme = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    assert fetch_modes1.URL in readme and fetch_modes1.SHA256 in readme
