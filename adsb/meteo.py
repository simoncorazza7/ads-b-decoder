"""Wind and temperature from what an aircraft reports about itself (stretch goal 4).

Reference: The 1090MHz Riddle (https://mode-s.org/1090mhz/), on deriving
meteorological data from Mode S enhanced surveillance; readsb, which computes
the same "oat", "tat", "wd" and "ws" for its aircraft.json.

Temperature
-----------
Mach is true airspeed over the local speed of sound, and the speed of sound
depends only on the air's temperature: a = sqrt(gamma R T). So with TAS (from
BDS 5,0) and Mach (from BDS 6,0),

    T = (TAS / M)^2 / (gamma R)

is the static, or outside, air temperature (OAT). The probe on the aircraft
reads warmer, because the air is brought to rest in it; that total air
temperature is TAT = OAT (1 + (gamma - 1)/2 M^2), in kelvin.

Mach comes in steps of 0.004, so at Mach 0.4 one step is 1% of it and the
temperature 2% (about 5 K); the tracker only works it out from Mach 0.4 up.

Wind
----
The wind triangle: the aircraft's velocity over the ground is its velocity
through the air plus the wind's.

    ground = (GS, true track)        from BDS 5,0
    air    = (TAS, true heading)     TAS from BDS 5,0; heading from BDS 6,0

so the wind is ground - air. BDS 6,0's heading is magnetic, though, and true
heading = magnetic heading + the magnetic declination there, which only a model
of the Earth's field gives (adsb/geomag.py). Wind is reported, as in weather
reports, as the direction it blows from.

At 450 kt, a heading error of 1 degree is a wind error of about 8 kt, so the
inputs have to be good: the tracker only combines a 5,0 and a 6,0 taken close
together in time, while the aircraft isn't turning (see tracker.py).
"""

import math
from dataclasses import dataclass

GAMMA = 1.4  # ratio of specific heats for air
R_AIR = 287.05287  # specific gas constant for dry air, J/(kg K)
KT_TO_MS = 1852 / 3600
KELVIN = 273.15


def air_temperature_c(tas_kt: float, mach: float) -> float:
    """Outside (static) air temperature in degrees C, from TAS and Mach."""
    speed_of_sound = tas_kt * KT_TO_MS / mach
    return speed_of_sound**2 / (GAMMA * R_AIR) - KELVIN


def total_air_temperature_c(oat_c: float, mach: float) -> float:
    """The temperature of the air brought to rest: OAT plus the ram rise."""
    return (oat_c + KELVIN) * (1 + (GAMMA - 1) / 2 * mach**2) - KELVIN


@dataclass(frozen=True)
class Wind:
    direction_deg: float  # where it blows from, clockwise from true north
    speed_kt: float


def wind(gs_kt: float, track_deg: float, tas_kt: float, true_heading_deg: float) -> Wind:
    """The wind from the ground and air velocities (both with true directions)."""
    track, heading = math.radians(track_deg), math.radians(true_heading_deg)
    east = gs_kt * math.sin(track) - tas_kt * math.sin(heading)  # where it blows to
    north = gs_kt * math.cos(track) - tas_kt * math.cos(heading)
    blows_to = math.degrees(math.atan2(east, north))
    return Wind(direction_deg=(blows_to + 180) % 360, speed_kt=math.hypot(east, north))
