"""Configuration: config.toml defaults, overlaid by the gitignored config.local.toml.

config.local.toml may override any default and is the only place the receiver
location may live (see config.local.example.toml). A [receiver] table in the
shared config.toml is refused, so a location can't end up in git.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHARED_FILE = "config.toml"
LOCAL_FILE = "config.local.toml"


@dataclass(frozen=True)
class Config:
    sample_rate_hz: int
    cpr_pair_max_age_s: float
    aircraft_expiry_s: float
    max_range_nm: float
    json_dir: str
    json_interval_s: float
    receiver: tuple[float, float] | None  # (lat_deg, lon_deg), from config.local.toml only
    aircraft_db: str = ""  # path of aircraft.csv.gz (aircraftdb.py); "" for none


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _overlay(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    """Merge `top` over `base`, table by table."""
    merged = dict(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _overlay(merged[key], value)
        else:
            merged[key] = value
    return merged


def _receiver(table: dict[str, Any] | None) -> tuple[float, float] | None:
    if table is None:
        return None
    lat, lon = float(table["lat_deg"]), float(table["lon_deg"])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"receiver location ({lat}, {lon}) is not on Earth")
    return lat, lon


def load_config(directory: Path | str | None = None) -> Config:
    """Load config.toml and its local overlay from `directory` (default: current directory)."""
    root = Path.cwd() if directory is None else Path(directory)
    shared = _read_toml(root / SHARED_FILE)
    if "receiver" in shared:
        raise ValueError(f"the receiver location belongs in {LOCAL_FILE}, not {SHARED_FILE}")
    local_path = root / LOCAL_FILE
    merged = _overlay(shared, _read_toml(local_path)) if local_path.exists() else shared
    return Config(
        sample_rate_hz=merged["input"]["sample_rate_hz"],
        cpr_pair_max_age_s=merged["tracker"]["cpr_pair_max_age_s"],
        aircraft_expiry_s=merged["tracker"]["aircraft_expiry_s"],
        max_range_nm=merged["tracker"]["max_range_nm"],
        json_dir=merged["output"]["json_dir"],
        json_interval_s=merged["output"]["json_interval_s"],
        receiver=_receiver(merged.get("receiver")),
        aircraft_db=merged["tracker"].get("aircraft_db", ""),
    )
