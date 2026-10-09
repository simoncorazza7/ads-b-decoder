"""Synthetic air traffic: aircraft on straight paths, the messages they send, and ground truth.

Each aircraft flies a straight line at constant ground velocity and climb rate.
Motion uses a flat-earth step from its start point (1 kt north = 1/216,000 degree
of latitude per second), which is accurate to well under 1% over a few minutes
and keeps the velocity messages exactly consistent with the positions.

Message rates follow real transponders, with random jitter so that messages
from different aircraft sometimes overlap:

    airborne position   about 2 Hz, alternating even and odd CPR frames
    airborne velocity   about 2 Hz
    identification      about 0.2 Hz
    DF11 all-call       about 1 Hz (acquisition squitter, 56 bits)

Every message gets a TruthRecord: when it starts, the hex, and the aircraft's
true state at that instant. The truth file is JSON Lines next to the IQ file
and is gitignored, because positions reveal where the receiver is.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from adsb.bits import bits
from adsb.encode import encode_all_call, encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.encode.velocity import ground_velocity_me
from adsb.synth import HI_RATE_HZ, OVERSAMPLE, Transmission

EARTH_RADIUS_M = 6_371_008.8
METERS_PER_NM = 1852.0
DEG_LAT_PER_KT_S = 1 / 216_000  # 1 kt for 1 s, in degrees of latitude
MAX_RECEIVER_LAT_DEG = 75  # flat-earth motion and CPR tests assume we stay below 80

START_RANGE_NM = (10.0, 120.0)
SPEED_KT = (150.0, 480.0)
ALT_FT = (5000.0, 40000.0)
ALT_LIMITS_FT = (1000.0, 45000.0)
LONGEST_MESSAGE_S = 120e-6

# kind: (first message within, shortest interval, longest interval), in seconds
RATES = {
    "position": (0.5, 0.4, 0.6),
    "velocity": (0.5, 0.4, 0.6),
    "identification": (5.0, 4.8, 5.2),
    "all_call": (1.0, 0.8, 1.2),
}


@dataclass(frozen=True)
class Aircraft:
    icao: int
    callsign: str
    category: int  # with TC 4, category 1-5 is emitter category A1-A5
    lat0_deg: float
    lon0_deg: float
    alt0_ft: float
    v_e_kt: int  # whole knots, so velocity messages carry them exactly
    v_n_kt: int
    vrate_fpm: int  # a multiple of 64, likewise
    freq_offset_hz: float

    def position_at(self, t_s: float) -> tuple[float, float]:
        lat = self.lat0_deg + self.v_n_kt * t_s * DEG_LAT_PER_KT_S
        dlon = self.v_e_kt * t_s * DEG_LAT_PER_KT_S / math.cos(math.radians(self.lat0_deg))
        return lat, (self.lon0_deg + dlon + 180) % 360 - 180

    def alt_at(self, t_s: float) -> float:
        return self.alt0_ft + self.vrate_fpm * t_s / 60


@dataclass(frozen=True)
class TruthRecord:
    t_s: float  # preamble leading edge, from the start of the file
    sample: int  # output sample nearest the centre of preamble slot 0
    offset_samples: float  # where that centre really is, relative to `sample`: [-0.5, 0.5)
    hex: str
    kind: str  # position, velocity, identification, all_call, or given
    icao: str | None
    callsign: str | None = None
    lat_deg: float | None = None
    lon_deg: float | None = None
    alt_ft: float | None = None
    v_e_kt: int | None = None
    v_n_kt: int | None = None
    vrate_fpm: int | None = None
    cpr_odd: bool | None = None


def _destination(
    lat: float, lon: float, bearing_deg: float, range_nm: float
) -> tuple[float, float]:
    """The great-circle point `range_nm` from (lat, lon) on `bearing_deg`."""
    phi1, lam1, theta = math.radians(lat), math.radians(lon), math.radians(bearing_deg)
    delta = range_nm * METERS_PER_NM / EARTH_RADIUS_M
    phi2 = math.asin(
        math.sin(phi1) * math.cos(delta) + math.cos(phi1) * math.sin(delta) * math.cos(theta)
    )
    lam2 = lam1 + math.atan2(
        math.sin(theta) * math.sin(delta) * math.cos(phi1),
        math.cos(delta) - math.sin(phi1) * math.sin(phi2),
    )
    return math.degrees(phi2), (math.degrees(lam2) + 180) % 360 - 180


def _callsign(rng: np.random.Generator) -> str:
    letters = "".join(rng.choice(list(ascii_uppercase), 3))
    return letters + str(rng.integers(1, 10_000))


def random_aircraft(
    n: int,
    receiver: tuple[float, float],
    duration_s: float,
    *,
    rng: np.random.Generator,
    max_freq_offset_hz: float = 100e3,
) -> list[Aircraft]:
    """N aircraft starting 10-120 NM from the receiver, staying at 1,000-45,000 ft."""
    if abs(receiver[0]) > MAX_RECEIVER_LAT_DEG:
        raise ValueError(
            f"receivers beyond {MAX_RECEIVER_LAT_DEG} degrees latitude aren't supported"
        )
    icaos: set[int] = set()
    while len(icaos) < n:
        icaos.add(int(rng.integers(1, 1 << 24)))

    fleet = []
    for icao in sorted(icaos):
        lat0, lon0 = _destination(*receiver, rng.uniform(0, 360), rng.uniform(*START_RANGE_NM))
        speed, track = rng.uniform(*SPEED_KT), math.radians(rng.uniform(0, 360))
        alt0 = rng.uniform(*ALT_FT)
        vrate = 0
        if rng.random() < 0.4:
            vrate = 64 * int(rng.integers(8, 40)) * int(rng.choice([-1, 1]))
            end_alt = alt0 + vrate * duration_s / 60
            if not ALT_LIMITS_FT[0] <= end_alt <= ALT_LIMITS_FT[1]:
                vrate = 0
        fleet.append(
            Aircraft(
                icao=icao,
                callsign=_callsign(rng),
                category=int(rng.integers(1, 6)),
                lat0_deg=lat0,
                lon0_deg=lon0,
                alt0_ft=alt0,
                v_e_kt=round(speed * math.sin(track)),
                v_n_kt=round(speed * math.cos(track)),
                vrate_fpm=vrate,
                freq_offset_hz=rng.uniform(-max_freq_offset_hz, max_freq_offset_hz),
            )
        )
    return fleet


def _timing(start_hi: int) -> tuple[float, int, float]:
    """(t_s, nearest output sample, offset) for a burst starting at `start_hi`."""
    centre = (start_hi + OVERSAMPLE / 2) / OVERSAMPLE  # centre of preamble slot 0
    sample = math.floor(centre + 0.5)
    return start_hi / HI_RATE_HZ, sample, centre - sample


def _message(aircraft: Aircraft, kind: str, t_s: float, odd: bool) -> tuple[int, int]:
    if kind == "position":
        lat, lon = aircraft.position_at(t_s)
        me = airborne_position_me(lat, lon, aircraft.alt_at(t_s), odd=odd, tc=11)
    elif kind == "velocity":
        me = ground_velocity_me(
            aircraft.v_e_kt, aircraft.v_n_kt, vrate_fpm=aircraft.vrate_fpm, vrate_source="BARO"
        )
    elif kind == "identification":
        me = identification_me(aircraft.callsign, tc=4, category=aircraft.category)
    else:
        return encode_all_call(aircraft.icao), 56
    return encode_extended_squitter(aircraft.icao, me), 112


def schedule(
    aircraft: Sequence[Aircraft], duration_s: float, *, amplitude: float, rng: np.random.Generator
) -> list[tuple[Transmission, TruthRecord]]:
    """Every message the aircraft send in [0, duration_s), sorted by start time."""
    plan = []
    for a in aircraft:
        for kind, (first, shortest, longest) in RATES.items():
            odd = bool(rng.integers(0, 2))
            t = rng.uniform(0, first)
            while t + LONGEST_MESSAGE_S <= duration_s:
                start_hi = round(t * HI_RATE_HZ)
                t_s, sample, offset = _timing(start_hi)
                msg, nbits = _message(a, kind, t_s, odd)
                lat, lon = a.position_at(t_s)
                tx = Transmission(
                    start_hi=start_hi,
                    msg=msg,
                    nbits=nbits,
                    amplitude=amplitude,
                    phase_rad=rng.uniform(0, 2 * math.pi),
                    freq_offset_hz=a.freq_offset_hz,
                )
                truth = TruthRecord(
                    t_s=t_s,
                    sample=sample,
                    offset_samples=offset,
                    hex=f"{msg:0{nbits // 4}X}",
                    kind=kind,
                    icao=f"{a.icao:06X}",
                    callsign=a.callsign,
                    lat_deg=lat,
                    lon_deg=lon,
                    alt_ft=a.alt_at(t_s),
                    v_e_kt=a.v_e_kt,
                    v_n_kt=a.v_n_kt,
                    vrate_fpm=a.vrate_fpm,
                    cpr_odd=odd if kind == "position" else None,
                )
                plan.append((tx, truth))
                if kind == "position":
                    odd = not odd
                t += rng.uniform(shortest, longest)
    return sorted(plan, key=lambda pair: pair[0].start_hi)


def from_messages(
    messages: Sequence[tuple[int, int]],
    *,
    gap_s: float,
    overlap: float,
    amplitude: float,
    max_freq_offset_hz: float,
    rng: np.random.Generator,
) -> list[tuple[Transmission, TruthRecord]]:
    """Given messages one after another, `gap_s` apart plus a random sub-sample shift.

    With probability `overlap`, a message instead starts 5-60 us after the
    previous one, so the two overlap (the shortest message lasts 64 us).
    """
    plan = []
    start_hi = round(gap_s * HI_RATE_HZ)
    for i, (msg, nbits) in enumerate(messages):
        if i:
            if rng.random() < overlap:
                start_hi += round(rng.uniform(5e-6, 60e-6) * HI_RATE_HZ)
            else:
                start_hi += round(gap_s * HI_RATE_HZ) + int(rng.integers(0, OVERSAMPLE))
        t_s, sample, offset = _timing(start_hi)
        df = bits(msg, nbits, 1, 5)
        icao = f"{bits(msg, nbits, 9, 32):06X}" if df in (11, 17, 18) else None
        tx = Transmission(
            start_hi=start_hi,
            msg=msg,
            nbits=nbits,
            amplitude=amplitude,
            phase_rad=rng.uniform(0, 2 * math.pi),
            freq_offset_hz=rng.uniform(-max_freq_offset_hz, max_freq_offset_hz),
        )
        truth = TruthRecord(t_s, sample, offset, f"{msg:0{nbits // 4}X}", "given", icao)
        plan.append((tx, truth))
    return plan


def write_truth(path: Path | str, records: Sequence[TruthRecord]) -> None:
    """Write truth records as JSON Lines."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")


def read_truth(path: Path | str) -> list[TruthRecord]:
    """Read a truth file written by write_truth."""
    with Path(path).open(encoding="utf-8") as f:
        return [TruthRecord(**json.loads(line)) for line in f if line.strip()]
