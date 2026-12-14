"""config.toml holds shared defaults; the receiver location stays out of git."""

import tomllib
from pathlib import Path

import pytest

from adsb.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]
LOCATION_KEYS = {"receiver", "lat", "lon", "lat_deg", "lon_deg", "latitude", "longitude"}


def load(name: str) -> dict:
    with (ROOT / name).open("rb") as f:
        return tomllib.load(f)


def all_keys(table: dict) -> set[str]:
    keys = set(table)
    for value in table.values():
        if isinstance(value, dict):
            keys |= all_keys(value)
    return keys


def test_defaults_match_claude_md() -> None:
    cfg = load("config.toml")
    assert cfg["input"]["sample_rate_hz"] == 2_000_000
    assert cfg["tracker"]["cpr_pair_max_age_s"] == 10
    assert cfg["tracker"]["aircraft_expiry_s"] == 60
    assert cfg["tracker"]["max_range_nm"] == 300
    assert cfg["tracker"]["aircraft_db"] == "data/aircraft-db/aircraft.csv.gz"
    assert cfg["output"]["json_interval_s"] == 1
    assert cfg["output"]["json_dir"] == "public/data"


def test_config_toml_holds_no_receiver_location() -> None:
    assert all_keys(load("config.toml")).isdisjoint(LOCATION_KEYS)


def test_example_local_config_keeps_placeholder_location() -> None:
    # A real location must only ever go in config.local.toml, which is gitignored.
    receiver = load("config.local.example.toml")["receiver"]
    assert (receiver["lat_deg"], receiver["lon_deg"]) == (0.0, 0.0)


def test_local_config_is_gitignored() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "config.local.toml" in ignored


# --- The loader (adsb/config.py) -------------------------------------------


def make_config_dir(tmp_path: Path, local: str | None = None, extra: str = "") -> Path:
    """A directory holding a copy of the repo's config.toml and, optionally, a local file."""
    (tmp_path / "config.toml").write_text(
        (ROOT / "config.toml").read_text(encoding="utf-8") + extra, encoding="utf-8"
    )
    if local is not None:
        (tmp_path / "config.local.toml").write_text(local, encoding="utf-8")
    return tmp_path


def test_loader_reads_the_defaults(tmp_path: Path) -> None:
    cfg = load_config(make_config_dir(tmp_path))
    assert cfg == Config(
        sample_rate_hz=2_000_000,
        cpr_pair_max_age_s=10,
        aircraft_expiry_s=60,
        max_range_nm=300,
        json_dir="public/data",
        json_interval_s=1,
        receiver=None,
        aircraft_db="data/aircraft-db/aircraft.csv.gz",
    )


def test_local_file_supplies_the_receiver(tmp_path: Path) -> None:
    cfg = load_config(make_config_dir(tmp_path, "[receiver]\nlat_deg = 51.5\nlon_deg = -0.12\n"))
    assert cfg.receiver == (51.5, -0.12)


def test_local_file_overrides_a_default(tmp_path: Path) -> None:
    cfg = load_config(make_config_dir(tmp_path, "[output]\njson_interval_s = 2\n"))
    assert cfg.json_interval_s == 2
    assert cfg.json_dir == "public/data"  # the rest of [output] is kept


def test_receiver_in_shared_config_is_refused(tmp_path: Path) -> None:
    directory = make_config_dir(tmp_path, extra="\n[receiver]\nlat_deg = 1.0\nlon_deg = 2.0\n")
    with pytest.raises(ValueError, match="config.local.toml"):
        load_config(directory)


@pytest.mark.parametrize(("lat", "lon"), [(91.0, 0.0), (0.0, 180.5), (-90.5, 0.0)])
def test_impossible_receiver_is_refused(tmp_path: Path, lat: float, lon: float) -> None:
    local = f"[receiver]\nlat_deg = {lat}\nlon_deg = {lon}\n"
    with pytest.raises(ValueError):
        load_config(make_config_dir(tmp_path, local))


def test_missing_config_toml_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path)
