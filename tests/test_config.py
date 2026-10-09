"""config.toml holds shared defaults; the receiver location stays out of git."""

import tomllib
from pathlib import Path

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
