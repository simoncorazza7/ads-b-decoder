"""Wind and temperature from an aircraft's own speeds and heading (stretch goal 4)."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from adsb.meteo import Wind, air_temperature_c, total_air_temperature_c, wind

KT_TO_MS = 1852 / 3600


def speed_of_sound_kt(temperature_c: float) -> float:
    return math.sqrt(1.4 * 287.05287 * (temperature_c + 273.15)) / KT_TO_MS


def test_temperature_at_cruise() -> None:
    # The standard atmosphere at FL350 is -54.3 C; at Mach 0.78 that is a TAS of
    # 0.78 times the speed of sound there.
    tas_kt = 0.78 * speed_of_sound_kt(-54.3)
    assert air_temperature_c(tas_kt, 0.78) == pytest.approx(-54.3, abs=1e-9)


def test_total_air_temperature_adds_the_ram_rise() -> None:
    # Brought to rest in the probe, the air warms by a factor 1 + 0.2 M^2.
    assert total_air_temperature_c(-54.3, 0.78) == pytest.approx(
        (218.85 * (1 + 0.2 * 0.78**2)) - 273.15
    )
    assert total_air_temperature_c(15.0, 0.0) == pytest.approx(15.0)


def test_a_tailwind_from_the_west() -> None:
    # Heading east at 400 kt through the air, 450 kt over the ground: 50 kt from 270.
    w = wind(gs_kt=450, track_deg=90, tas_kt=400, true_heading_deg=90)
    assert w.speed_kt == pytest.approx(50)
    assert w.direction_deg == pytest.approx(270)


def test_a_crosswind_pushes_the_track_off_the_heading() -> None:
    # Heading north at 400 kt with 50 kt from the west: the aircraft drifts east.
    gs, track = math.hypot(50, 400), math.degrees(math.atan2(50, 400))
    w = wind(gs_kt=gs, track_deg=track, tas_kt=400, true_heading_deg=0)
    assert (w.direction_deg, w.speed_kt) == (pytest.approx(270), pytest.approx(50))


def test_no_wind_when_air_and_ground_agree() -> None:
    assert wind(gs_kt=420, track_deg=123, tas_kt=420, true_heading_deg=123).speed_kt == (
        pytest.approx(0, abs=1e-9)
    )


@given(
    st.floats(0, 360, exclude_max=True),
    st.floats(1, 200),
    st.floats(0, 360, exclude_max=True),
    st.floats(150, 550),
)
def test_wind_is_recovered_from_the_triangle(
    wind_from: float, wind_kt: float, heading: float, tas_kt: float
) -> None:
    # The wind triangle: ground velocity = air velocity + the wind's velocity
    # (which points the way it blows, opposite to where it comes from).
    to = math.radians(wind_from + 180)
    east = tas_kt * math.sin(math.radians(heading)) + wind_kt * math.sin(to)
    north = tas_kt * math.cos(math.radians(heading)) + wind_kt * math.cos(to)
    gs, track = math.hypot(east, north), math.degrees(math.atan2(east, north)) % 360
    w = wind(gs_kt=gs, track_deg=track, tas_kt=tas_kt, true_heading_deg=heading)
    assert w.speed_kt == pytest.approx(wind_kt, abs=1e-6)
    turn = (w.direction_deg - wind_from + 180) % 360 - 180
    assert abs(turn) < 1e-6


def test_wind_is_a_value() -> None:
    assert Wind(270.0, 50.0) == Wind(direction_deg=270.0, speed_kt=50.0)
