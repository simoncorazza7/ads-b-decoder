"""The World Magnetic Model (adsb/geomag.py), against NOAA's own test values."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from adsb.geomag import WorldMagneticModel, decimal_year

ROOT = Path(__file__).resolve().parents[1]
TEST_VALUES = ROOT / "tests" / "golden" / "WMM2025_TestValues.txt"


def noaa_rows() -> list[list[float]]:
    """NOAA's WMM2025 test values: year, height (km), lat, lon, then D and I (deg),
    H, X, Y, Z and F (nT), and their yearly changes."""
    lines = TEST_VALUES.read_text(encoding="utf-8").splitlines()
    return [[float(x) for x in line.split()] for line in lines if line.strip() and line[0] != "#"]


@pytest.fixture(scope="module")
def model() -> WorldMagneticModel:
    return WorldMagneticModel.load()


def test_the_coefficients_are_wmm2025(model: WorldMagneticModel) -> None:
    assert (model.name, model.epoch, model.max_degree) == ("WMM-2025", 2025.0, 12)


def test_there_are_100_test_values() -> None:
    assert len(noaa_rows()) == 100


@pytest.mark.parametrize("row", noaa_rows(), ids=lambda r: f"{r[0]}_{r[2]:+.0f}_{r[3]:+.0f}")
def test_noaa_test_values(model: WorldMagneticModel, row: list[float]) -> None:
    year, height_km, lat, lon, decl, incl, h, x, y, z, f = row[:11]
    field = model.field(lat, lon, height_km=height_km, year=year)
    # The components are given to a millionth of a nT; the angles rounded to 0.01 degree.
    for ours, theirs in ((field.x_nt, x), (field.y_nt, y), (field.z_nt, z)):
        assert ours == pytest.approx(theirs, abs=1e-3)
    assert (field.h_nt, field.f_nt) == (pytest.approx(h, abs=1e-3), pytest.approx(f, abs=1e-3))
    assert field.declination_deg == pytest.approx(decl, abs=0.005 + 1e-9)
    assert field.inclination_deg == pytest.approx(incl, abs=0.005 + 1e-9)
    assert model.declination_deg(lat, lon, height_km=height_km, year=year) == field.declination_deg


def test_decimal_year() -> None:
    assert decimal_year(date(2025, 1, 1)) == 2025.0
    assert decimal_year(datetime(2025, 7, 2, 12, tzinfo=UTC)) == pytest.approx(2025 + 182.5 / 365)
    assert decimal_year(date(2028, 12, 31)) == pytest.approx(2028 + 365 / 366)  # a leap year
