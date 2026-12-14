"""The aircraft table: what each aircraft last said, where it is, and when it was heard.

Each accepted message updates the aircraft its address names. Positions follow
CLAUDE.md's policy, with the details agreed for M5:

- A frame pairs with the other parity's latest frame if that is at most
  PAIR_WINDOW_S (10 s) older; the pair is decoded globally, and the newer frame
  decides the reported position (see decode/position.py).
- With no fresh pair, a frame is decoded locally against the aircraft's last fix,
  if that fix is at most LOCAL_REF_MAX_AGE_S (30 s) old. If it is older, the
  receiver serves as the reference instead, provided the last fix was within
  RECEIVER_REF_MAX_NM (150 NM) of it: local decoding is valid within half a
  latitude zone (180 NM) of the reference, and the 30 NM margin covers how far
  an aircraft can travel before it expires. So a track whose position messages
  lapsed resumes from a single frame rather than waiting for a fresh pair.
- The first fix must come from a global decode (never from the receiver).
- Every fix must be within max_range_nm of a known receiver. A global decode of
  two frames from different places is wrong by whole CPR zones, at least about
  360 NM, so this often catches it; when it doesn't, the motion check below
  rejects the fixes that follow and the track resets.

  (A cross-check against a local decode relative to the receiver was planned
  but can never fail: both decodes share the frame's CPR fractions and differ
  only in the zone, and a local decode picks the zone nearest its reference. So
  for any global fix within half a zone of the receiver, the two agree exactly,
  right or wrong. test_tracker.py demonstrates this.)
- Every later fix must be reachable from the previous one: no further than
  MAX_SPEED_KT * elapsed + MOTION_MARGIN_M. These are pyModeS's numbers (1,500 kt
  and 2 km), so M5's comparison with it matches like with like. The margin
  covers CPR rounding and the time between frames.
- After MAX_REJECTIONS (3) rejected fixes in a row, the position is dropped and
  the next one must again be a global first fix, so a single bad fix can't lock
  an aircraft out.
- Surface positions (TC 5-8, decode/surface.py) follow the same policy with
  their own frames, never paired with airborne ones. A surface pair is
  ambiguous by multiples of 90 degrees, so its decode needs a reference: the
  aircraft's last fix (a landing aircraft's last airborne one, say), or else
  the receiver. Without either it gives no fix, as pyModeS gives none without a
  surface reference. The reference only chooses among answers thousands of km
  apart; the pair itself fixes the position. A lone surface frame decodes
  against the last fix if that is at most LOCAL_REF_MAX_AGE_S old (then well
  within the 45 NM surface local decoding needs), never against the receiver.
- A surface position puts the aircraft on the ground; an airborne position or
  velocity, in the air.

Accuracy and integrity (decode/integrity.py) are kept as readsb keeps them:

- An aircraft heard on ADS-B is taken to be version 0 until an operational
  status (TC 31) gives its version. While it is version 0, each message's type
  code gives its NACp and SIL (V0_NAC_P, V0_SIL), as readsb does.
- TC 31 gives NIC-A, NACp and SIL only from version 1 (version 0 doesn't define
  those bits); SIL's type is "unknown" in version 1 and from TC 29, and per hour
  or per sample from version 2's SIL supplement. A known type is never replaced
  by "unknown".
- Each position frame gets the NIC and Rc its type code and the supplements
  known when it arrives give. A pair's fix takes the worse of its two frames
  (the smaller NIC, the larger Rc); a frame decoded against the last fix takes
  the smaller of its own and the last fix's NIC, and likewise the smaller Rc,
  as readsb's doLocalCPR does; one decoded against the receiver keeps its own.

An aircraft is forgotten after expiry_s (60 s) without any message. Times are
message times: sample index / 2 MS/s for files, so a replay is deterministic.

What happens to each position frame and track is counted in `stats`, for
stats.json (stats.py), with dump1090-fa's meanings (its track.c updatePosition):

- cpr_airborne or cpr_surface: every position frame.
- cpr_global_ok, _bad or _skipped: a frame that paired. Bad means the fix was
  refused (cpr_global_range or cpr_global_speed says why), and then no local
  decode is tried; skipped means the pair gave no position (zones straddled, or
  a surface pair with nothing to choose among its answers), and then it is.
- cpr_local_ok (and cpr_local_aircraft_relative or _receiver_relative, for the
  reference) or cpr_local_skipped: a frame decoded alone, or that could not be.
  A refused local fix counts as skipped too, and as cpr_local_range or _speed.
- tracks_all when an aircraft is first heard; when it expires, tracks_single_message
  if it sent one message, and tracks_unreliable unless it became reliable: two
  clean DF17s, three clean DF11s or five messages of any kind (dump1090-fa's
  rule; "clean" is Message.confirms_address).
"""

import math
from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from adsb.aircraftdb import AircraftDatabase, AircraftInfo
from adsb.bits import bits, me_bits
from adsb.decode import DF18_ADSB_CFS, Payload, decode_message
from adsb.decode.commb import (
    CommB,
    CommBIdentification,
    HeadingAndSpeed,
    Known,
    Register,
    TrackAndTurn,
    VerticalIntention,
    resolve,
)
from adsb.decode.ident import INVALID_CHAR, Identification
from adsb.decode.integrity import V0_NAC_P, V0_SIL, nic_rc
from adsb.decode.position import AirbornePosition, cpr_global, cpr_local
from adsb.decode.status import EMERGENCY_NAMES, AircraftStatus, OperationalStatus, TargetState
from adsb.decode.surface import SurfacePosition, cpr_surface_global
from adsb.decode.surveillance import Identity, ReplyAltitude
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.demod import Demodulated, Progress
from adsb.message import Message
from adsb.meteo import Wind, air_temperature_c, total_air_temperature_c, wind

PAIR_WINDOW_S = 10.0
LOCAL_REF_MAX_AGE_S = 30.0
RECEIVER_REF_MAX_NM = 150.0  # half a latitude zone (180 NM) less a margin for travel
GEOM_DELTA_MAX_AGE_S = 30.0  # readsb's: a GNSS-minus-baro difference older is stale
GEOM_MAX_AGE_S = 30.0  # readsb's: a GNSS height older is stale
MAX_SPEED_KT = 1500.0
MOTION_MARGIN_M = 2000.0
MAX_REJECTIONS = 3
RSSI_MESSAGES = 8
NON_ICAO = 1 << 24  # set in an aircraft key when DF18 says the address isn't an ICAO one

EARTH_RADIUS_M = 6_371_008.8
METERS_PER_NM = 1852.0
METERS_PER_S_PER_KT = METERS_PER_NM / 3600

# With TC 1-4 the emitter category set is D, C, B or A, so TC 4 with category 3 is "A3".
CATEGORY_SET = {1: "D", 2: "C", 3: "B", 4: "A"}

# Comm-B weather (meteo.py). A 5,0 and a 6,0 are combined only if taken this close
# together; wind only while the aircraft isn't banking, so its heading and track
# hold still between them; temperature only from Mach 0.4, where Mach's 0.004
# steps make an error of at most about 2.5 K.
COMM_B_PAIR_S = 2.0
MAX_ROLL_FOR_WIND_DEG = 2.0
MIN_MACH_FOR_TEMPERATURE = 0.4
NAV_MODE_ORDER = ("autopilot", "vnav", "althold", "approach", "lnav", "tcas")
Declination = Callable[[float, float], float]  # (lat, lon) -> degrees east of true north
FixHandler = Callable[["Aircraft", "Fix"], None]
# A message, what decode_message made of it, and the fix it completed (if any).
MessageHandler = Callable[[Demodulated, Payload | None, "Fix | None"], None]


def great_circle_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in meters on a sphere of mean Earth radius."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


@dataclass(frozen=True)
class Fix:
    lat_deg: float
    lon_deg: float
    t_s: float


@dataclass(frozen=True)
class CprFrame:
    lat_cpr: int
    lon_cpr: int
    t_s: float
    nic: int = 0  # what the frame's type code and the known supplements give
    rc: int = 0


@dataclass
class Aircraft:
    key: int  # the ICAO address, with NON_ICAO set for DF18 non-ICAO addresses
    last_seen_s: float
    messages: int = 0
    rssi_history: deque[float] = field(default_factory=lambda: deque(maxlen=RSSI_MESSAGES))
    callsign: str | None = None
    category: str | None = None
    alt_baro_ft: int | None = None
    alt_baro_t_s: float | None = None  # when alt_baro_ft was last heard
    squawk: str | None = None
    emergency: str | None = None  # readsb's name, from TC 28
    nav_altitude_mcp_ft: int | None = None  # the autopilot's selected altitude (TC 29)
    nav_altitude_fms_ft: int | None = None
    nav_qnh_hpa: float | None = None
    nav_heading_deg: float | None = None
    nav_modes: tuple[str, ...] | None = None  # readsb's names of the engaged modes
    version: int | None = None  # ADS-B version (TC 31); 0 until then, once heard on ADS-B
    nac_p: int | None = None  # integrity (decode/integrity.py): the latest given
    nac_v: int | None = None
    sil: int | None = None
    sil_type: str | None = None  # readsb's "unknown", "perhour" or "persample"
    nic_baro: int | None = None
    gva: int | None = None
    sda: int | None = None
    nic_a: int = 0  # NIC supplements A and C from TC 31 (0 until known, as readsb)
    nic_c: int = 0
    pos_nic: int | None = None  # the NIC and Rc of the current position
    pos_rc: int | None = None
    # From Comm-B (BDS 5,0 and 6,0), and what they give together:
    tas_kt: int | None = None
    ias_kt: int | None = None
    mach: float | None = None
    mag_heading_deg: float | None = None
    true_heading_deg: float | None = None  # magnetic heading plus the declination
    roll_deg: float | None = None
    track_rate_deg_s: float | None = None
    oat_c: float | None = None
    tat_c: float | None = None
    wind: Wind | None = None
    track_turn: tuple[float, TrackAndTurn] | None = None  # (time, the latest 5,0)
    heading_speed: tuple[float, HeadingAndSpeed] | None = None  # (time, the latest 6,0)
    gs_kt: float | None = None
    track_deg: float | None = None
    baro_rate_fpm: int | None = None
    geom_rate_fpm: int | None = None  # a vertical rate from GNSS
    gnss_minus_baro: tuple[float, int] | None = None  # (time, ft) from TC 19
    gnss_height: tuple[float, int] | None = None  # (time, ft) from TC 20-22
    even: CprFrame | None = None
    odd: CprFrame | None = None
    surface_even: CprFrame | None = None  # surface frames, never paired with airborne ones
    surface_odd: CprFrame | None = None
    on_ground: bool | None = None  # from the latest position or velocity message
    position: Fix | None = None
    rejections: int = 0
    reliable_df11: int = 0  # clean DF11s and DF17s heard, for track reliability
    reliable_df17: int = 0
    info: AircraftInfo | None = None  # what the aircraft database says (aircraftdb.py)
    # For the sightings log (output.sighting_json): the extremes over the whole visit.
    first_seen_s: float | None = None  # None: when last seen (set on creation)
    alt_min_ft: int | None = None
    alt_max_ft: int | None = None
    range_min_nm: float | None = None  # distance from the receiver, when it is known
    range_max_nm: float | None = None

    def __post_init__(self) -> None:
        if self.first_seen_s is None:
            self.first_seen_s = self.last_seen_s

    def set_altitude(self, alt_ft: int, t_s: float) -> None:
        """A barometric altitude heard at t_s, from ADS-B or a reply."""
        self.alt_baro_ft, self.alt_baro_t_s = alt_ft, t_s
        self.alt_min_ft = alt_ft if self.alt_min_ft is None else min(self.alt_min_ft, alt_ft)
        self.alt_max_ft = alt_ft if self.alt_max_ft is None else max(self.alt_max_ft, alt_ft)

    @property
    def reliable(self) -> bool:
        """dump1090-fa's test of a real track (see the module docstring)."""
        return self.reliable_df17 >= 2 or self.reliable_df11 >= 3 or self.messages >= 5

    def alt_geom_ft(self, now_s: float) -> int | None:
        """Geometric (GNSS) altitude, as readsb keeps it: a GNSS height from a TC
        20-22 position (at most GEOM_MAX_AGE_S old), or the barometric altitude plus
        TC 19's GNSS-minus-baro difference (at most GEOM_DELTA_MAX_AGE_S old),
        whichever was heard more recently: readsb derives the second only when the
        barometric altitude is newer than its geometric one. None on the ground."""
        if self.on_ground:
            return None
        direct = None
        if self.gnss_height is not None and now_s - self.gnss_height[0] <= GEOM_MAX_AGE_S:
            direct = self.gnss_height
        diff_ft = self.fresh_gnss_minus_baro(now_s)
        derived = None
        if self.alt_baro_ft is not None and self.alt_baro_t_s is not None and diff_ft is not None:
            derived = (self.alt_baro_t_s, self.alt_baro_ft + diff_ft)
        if direct is None or (derived is not None and derived[0] > direct[0]):
            return None if derived is None else derived[1]
        return direct[1]

    def fresh_gnss_minus_baro(self, now_s: float) -> int | None:
        """TC 19's GNSS-minus-baro difference, if at most GEOM_DELTA_MAX_AGE_S old."""
        if self.gnss_minus_baro is None or now_s - self.gnss_minus_baro[0] > GEOM_DELTA_MAX_AGE_S:
            return None
        return self.gnss_minus_baro[1]

    @property
    def rssi_dbfs(self) -> float | None:
        """The last few messages' signal levels averaged as power, as readsb does."""
        if not self.rssi_history:
            return None
        power = sum(10 ** (r / 10) for r in self.rssi_history) / len(self.rssi_history)
        return 10 * math.log10(power)


def aircraft_key(message: Message) -> int:
    """The tracker's key for a message's aircraft: its address, with NON_ICAO set
    for a DF18 CF 1 device, whose address isn't an ICAO one."""
    key = message.icao
    if message.df == 18 and bits(message.raw, message.nbits, 6, 8) == 1:
        key |= NON_ICAO
    return key


def adsb_type_code(message: Message) -> int | None:
    """The type code of an ADS-B message the decoders read (DF17, or DF18 CF 0
    or 1), or None for anything else."""
    if message.df == 17 or (
        message.df == 18 and bits(message.raw, message.nbits, 6, 8) in DF18_ADSB_CFS
    ):
        return me_bits(message.raw, 1, 5)
    return None


class Tracker:
    def __init__(
        self,
        *,
        receiver: tuple[float, float] | None = None,
        max_range_nm: float = 300.0,
        expiry_s: float = 60.0,
        declination: Declination | None = None,
        on_fix: FixHandler | None = None,
        on_expire: Callable[["Aircraft"], None] | None = None,
        database: AircraftDatabase | None = None,
    ) -> None:
        """`declination` turns BDS 6,0's magnetic heading into a true one; without
        it there is temperature but no wind. `on_fix` is called with each position
        the tracker accepts (coverage.py's range outline counts them), and
        `on_expire` with each aircraft as it is forgotten (the sightings log).
        With the aircraft database, each aircraft is looked up when first heard,
        as readsb does (aircraft.c updateTypeReg)."""
        self.database = database
        self.declination = declination
        self.on_fix = on_fix
        self.on_expire = on_expire
        self.receiver = receiver
        self.max_range_nm = max_range_nm
        self.expiry_s = expiry_s
        self.aircraft: dict[int, Aircraft] = {}
        self.messages = 0  # every message accepted, for aircraft.json's top level
        self.stats: Counter[str] = Counter()  # CPR outcomes and tracks, for stats.json

    def update(self, d: Demodulated, payload: Payload | None) -> Fix | None:
        """Take one accepted message (and what it carries, if decoded: decode_message).
        Returns the fix it produced, if it was a position message that passed the
        policy. Altitude from ADS-B and from replies is the same barometric encoder's
        reading, so the latest of either is kept."""
        key = aircraft_key(d.message)
        aircraft = self.aircraft.get(key)
        if aircraft is None:
            aircraft = self.aircraft[key] = Aircraft(key=key, last_seen_s=d.t_s)
            aircraft.info = self.lookup(key)
            self.stats["tracks_all"] += 1
        aircraft.messages += 1
        if d.message.confirms_address:
            if d.message.df == 11:
                aircraft.reliable_df11 += 1
            elif d.message.df == 17:
                aircraft.reliable_df17 += 1
        aircraft.last_seen_s = d.t_s
        aircraft.rssi_history.append(d.rssi_dbfs)
        self.messages += 1

        tc = adsb_type_code(d.message)
        if tc is not None:
            if aircraft.version is None:
                aircraft.version = 0  # as readsb assumes, until TC 31 says otherwise
            if aircraft.version == 0 and tc in V0_NAC_P:
                aircraft.nac_p = V0_NAC_P[tc]
                self._set_sil(aircraft, V0_SIL[tc], "unknown")

        if isinstance(payload, Identification):
            if INVALID_CHAR not in payload.callsign:
                aircraft.callsign = payload.callsign
            aircraft.category = f"{CATEGORY_SET[payload.tc]}{payload.category}"
        elif isinstance(payload, GroundVelocity):
            aircraft.on_ground = False
            aircraft.nac_v = payload.nac_v
            if payload.gs_kt is not None:
                aircraft.gs_kt, aircraft.track_deg = payload.gs_kt, payload.track_deg
            self._vertical(aircraft, payload, d.t_s)
        elif isinstance(payload, AirVelocity):
            aircraft.on_ground = False
            aircraft.nac_v = payload.nac_v
            self._vertical(aircraft, payload, d.t_s)
        elif isinstance(payload, AirbornePosition | SurfacePosition):
            surface = isinstance(payload, SurfacePosition)
            aircraft.on_ground = surface
            if surface:
                if payload.gs_kt is not None:
                    aircraft.gs_kt = payload.gs_kt
                if payload.track_deg is not None:
                    aircraft.track_deg = payload.track_deg
            else:
                if payload.alt_baro_ft is not None:
                    aircraft.set_altitude(payload.alt_baro_ft, d.t_s)
                if payload.alt_geom_ft is not None:
                    aircraft.gnss_height = (d.t_s, payload.alt_geom_ft)
            fix = self._position(aircraft, payload, d.t_s)
            if fix is not None and self.on_fix is not None:
                self.on_fix(aircraft, fix)
            return fix
        elif isinstance(payload, ReplyAltitude | Identity):
            self._reply(aircraft, payload, d.t_s)
        elif isinstance(payload, CommB):
            self._reply(aircraft, payload.reply, d.t_s)
            register = resolve(payload.mb, self._known(aircraft))
            if register is not None:
                self._comm_b(aircraft, register, d.t_s)
        elif isinstance(payload, AircraftStatus):
            aircraft.emergency = EMERGENCY_NAMES[payload.emergency_state]
            aircraft.squawk = payload.squawk
        elif isinstance(payload, TargetState):
            self._target_state(aircraft, payload)
        elif isinstance(payload, OperationalStatus):
            self._operational_status(aircraft, payload)
        return None

    @staticmethod
    def _set_sil(aircraft: Aircraft, sil: int, sil_type: str) -> None:
        """A SIL and how it is counted; "unknown" never replaces a known type."""
        aircraft.sil = sil
        if aircraft.sil_type is None or sil_type != "unknown":
            aircraft.sil_type = sil_type

    def _operational_status(self, aircraft: Aircraft, status: OperationalStatus) -> None:
        """Version and integrity from TC 31, as readsb takes them."""
        aircraft.version = status.version
        if status.version in (1, 2):  # version 0 (and 3-7) define none of these
            aircraft.nic_a, aircraft.nac_p = status.nic_supplement_a, status.nac_p
            if status.sil_supplement is None:
                sil_type = "unknown"
            else:
                sil_type = "persample" if status.sil_supplement else "perhour"
            self._set_sil(aircraft, status.sil, sil_type)
        for name in ("nic_baro", "gva", "sda", "nac_v"):
            if (value := getattr(status, name)) is not None:
                setattr(aircraft, name, value)
        if status.nic_supplement_c is not None:
            aircraft.nic_c = status.nic_supplement_c

    @staticmethod
    def _reply(aircraft: Aircraft, reply: ReplyAltitude | Identity, t_s: float) -> None:
        if isinstance(reply, ReplyAltitude):
            if reply.alt_baro_ft is not None:
                aircraft.set_altitude(reply.alt_baro_ft, t_s)
        else:
            aircraft.squawk = reply.squawk

    @staticmethod
    def _known(a: Aircraft) -> Known:
        """What decode/commb.py may compare a 5,0 or 6,0 reading with."""
        return Known(
            gs_kt=a.gs_kt,
            track_deg=a.track_deg,
            tas_kt=a.tas_kt,
            mag_heading_deg=a.mag_heading_deg,
            ias_kt=a.ias_kt,
            mach=a.mach,
        )

    def _comm_b(self, aircraft: Aircraft, register: Register, t_s: float) -> None:
        if isinstance(register, CommBIdentification):
            if register.callsign:
                aircraft.callsign = register.callsign
        elif isinstance(register, VerticalIntention):
            if register.selected_alt_mcp_ft is not None:
                aircraft.nav_altitude_mcp_ft = register.selected_alt_mcp_ft
            if register.selected_alt_fms_ft is not None:
                aircraft.nav_altitude_fms_ft = register.selected_alt_fms_ft
            if register.qnh_hpa is not None:
                aircraft.nav_qnh_hpa = register.qnh_hpa
            if register.vnav is not None:  # these three modes; any others stay as they were
                flags = {"vnav": register.vnav, "althold": register.alt_hold}
                flags["approach"] = register.approach
                self._set_modes(aircraft, flags)
        elif isinstance(register, TrackAndTurn):
            aircraft.track_turn = (t_s, register)
            if register.tas_kt is not None:
                aircraft.tas_kt = register.tas_kt
            if register.roll_deg is not None:
                aircraft.roll_deg = register.roll_deg
            if register.track_rate_deg_s is not None:
                aircraft.track_rate_deg_s = register.track_rate_deg_s
        else:
            aircraft.heading_speed = (t_s, register)
            if register.ias_kt is not None:
                aircraft.ias_kt = register.ias_kt
            if register.mach is not None:
                aircraft.mach = register.mach
            if register.mag_heading_deg is not None:
                aircraft.mag_heading_deg = register.mag_heading_deg
                if self.declination is not None and aircraft.position is not None:
                    p = aircraft.position
                    east = self.declination(p.lat_deg, p.lon_deg)
                    aircraft.true_heading_deg = (register.mag_heading_deg + east) % 360
        self._weather(aircraft)

    @staticmethod
    def _weather(aircraft: Aircraft) -> None:
        """Temperature and wind from a 5,0 and a 6,0 taken close together (meteo.py)."""
        if aircraft.track_turn is None or aircraft.heading_speed is None:
            return
        (t_track, track), (t_heading, heading) = aircraft.track_turn, aircraft.heading_speed
        if abs(t_track - t_heading) > COMM_B_PAIR_S:
            return
        tas, mach = track.tas_kt, heading.mach
        if tas and mach is not None and mach >= MIN_MACH_FOR_TEMPERATURE:
            aircraft.oat_c = air_temperature_c(tas, mach)
            aircraft.tat_c = total_air_temperature_c(aircraft.oat_c, mach)
        steady = track.roll_deg is not None and abs(track.roll_deg) <= MAX_ROLL_FOR_WIND_DEG
        if (
            steady
            and tas
            and track.gs_kt is not None
            and track.true_track_deg is not None
            and heading.mag_heading_deg is not None
            and aircraft.true_heading_deg is not None
        ):
            aircraft.wind = wind(track.gs_kt, track.true_track_deg, tas, aircraft.true_heading_deg)

    @staticmethod
    def _set_modes(aircraft: Aircraft, flags: dict[str, bool | None]) -> None:
        """Merge some modes' states into the aircraft's engaged modes."""
        engaged = set(aircraft.nav_modes or ())
        for name, on in flags.items():
            if on:
                engaged.add(name)
            else:
                engaged.discard(name)
        aircraft.nav_modes = tuple(name for name in NAV_MODE_ORDER if name in engaged)

    @staticmethod
    def _target_state(aircraft: Aircraft, state: TargetState) -> None:
        if state.selected_alt_ft is not None:
            if state.selected_alt_source == "FMS":
                aircraft.nav_altitude_fms_ft = state.selected_alt_ft
            else:
                aircraft.nav_altitude_mcp_ft = state.selected_alt_ft
        if state.qnh_hpa is not None:
            aircraft.nav_qnh_hpa = state.qnh_hpa
        if state.selected_heading_deg is not None:
            aircraft.nav_heading_deg = state.selected_heading_deg
        if state.autopilot is not None:  # the mode flags are valid
            flags = {
                "autopilot": state.autopilot,
                "vnav": state.vnav,
                "althold": state.alt_hold,
                "approach": state.approach,
                "lnav": state.lnav,
                "tcas": state.tcas_operational,
            }
            aircraft.nav_modes = tuple(name for name, on in flags.items() if on)
        aircraft.nac_p, aircraft.nic_baro = state.nac_p, state.nic_baro
        Tracker._set_sil(aircraft, state.sil, "unknown")  # readsb ignores TC 29's SIL supplement

    def expire(self, now_s: float) -> None:
        """Forget aircraft silent for more than expiry_s."""
        kept = {}
        for key, aircraft in self.aircraft.items():
            if now_s - aircraft.last_seen_s <= self.expiry_s:
                kept[key] = aircraft
                continue
            self.stats["tracks_single_message"] += aircraft.messages == 1
            self.stats["tracks_unreliable"] += not aircraft.reliable
            if self.on_expire is not None:
                self.on_expire(aircraft)
        self.aircraft = kept

    def lookup(self, key: int) -> AircraftInfo | None:
        """The database's entry for an aircraft key; none for a non-ICAO address."""
        if self.database is None or key & NON_ICAO:
            return None
        return self.database.lookup(key)

    def forget_all(self) -> None:
        """Forget every aircraft, handing each to on_expire: the end of a run."""
        for key in sorted(self.aircraft):
            if self.on_expire is not None:
                self.on_expire(self.aircraft[key])
        self.aircraft = {}

    @staticmethod
    def _vertical(aircraft: Aircraft, v: GroundVelocity | AirVelocity, t_s: float) -> None:
        """The vertical rate, barometric or GNSS by its source (readsb's baro_rate
        and geom_rate), and the GNSS-minus-baro difference."""
        if v.vrate_fpm is not None:
            if v.vrate_source == "BARO":
                aircraft.baro_rate_fpm = v.vrate_fpm
            else:
                aircraft.geom_rate_fpm = v.vrate_fpm
        if v.gnss_minus_baro_ft is not None:
            aircraft.gnss_minus_baro = (t_s, v.gnss_minus_baro_ft)

    def _position(
        self, aircraft: Aircraft, pos: AirbornePosition | SurfacePosition, t_s: float
    ) -> Fix | None:
        surface = isinstance(pos, SurfacePosition)
        self.stats["cpr_surface" if surface else "cpr_airborne"] += 1
        nic_b = 0 if surface else pos.nic_b  # surface positions have no NIC-B
        nic, rc = nic_rc(pos.tc, aircraft.version or 0, aircraft.nic_a, nic_b, aircraft.nic_c)
        frame = CprFrame(pos.lat_cpr, pos.lon_cpr, t_s, nic, rc)
        # Airborne and surface frames are kept apart: they never make a pair.
        even_slot, odd_slot = ("surface_even", "surface_odd") if surface else ("even", "odd")
        other = getattr(aircraft, even_slot if pos.cpr_odd else odd_slot)
        setattr(aircraft, odd_slot if pos.cpr_odd else even_slot, frame)

        last = aircraft.position
        candidate, from_pair = None, False
        integrity = (nic, rc)
        if other is not None and t_s - other.t_s <= PAIR_WINDOW_S:
            even, odd = (other, frame) if pos.cpr_odd else (frame, other)
            integrity = (min(even.nic, odd.nic), max(even.rc, odd.rc))  # the worse of each
            even_cpr, odd_cpr = (even.lat_cpr, even.lon_cpr), (odd.lat_cpr, odd.lon_cpr)
            if not surface:
                candidate = cpr_global(even_cpr, odd_cpr, odd_newer=pos.cpr_odd)
            elif (reference := self._surface_pair_reference(last)) is not None:
                candidate = cpr_surface_global(
                    even_cpr,
                    odd_cpr,
                    odd_newer=pos.cpr_odd,
                    ref_lat=reference[0],
                    ref_lon=reference[1],
                )
            from_pair = candidate is not None
            if not from_pair:
                self.stats["cpr_global_skipped"] += 1
        against_last = False
        if candidate is None and last is not None:
            if surface:
                fresh = t_s - last.t_s <= LOCAL_REF_MAX_AGE_S
                reference = (last.lat_deg, last.lon_deg) if fresh else None
                against_last = True
            else:
                reference, against_last = self._local_reference(last, t_s)
            integrity = (nic, rc)
            if against_last and aircraft.pos_nic is not None and aircraft.pos_rc is not None:
                # readsb's doLocalCPR: the smaller NIC, and the smaller Rc too.
                integrity = (min(nic, aircraft.pos_nic), min(rc, aircraft.pos_rc))
            if reference is not None:
                candidate = cpr_local(
                    pos.lat_cpr,
                    pos.lon_cpr,
                    odd=pos.cpr_odd,
                    ref_lat=reference[0],
                    ref_lon=reference[1],
                    surface=surface,
                )
        if candidate is None:
            self.stats["cpr_local_skipped"] += 1
            return None

        # A local decode needs a last fix, so with none this is a pair's: a first fix.
        fix = Fix(candidate[0], candidate[1], t_s)
        kind = "global" if from_pair else "local"
        refused = None
        if not self._in_range(fix):
            refused = "range"
        elif last is not None and not self._reachable(last, fix):
            refused = "speed"
        if refused is not None:
            self.stats[f"cpr_{kind}_{refused}"] += 1
            self.stats["cpr_global_bad" if from_pair else "cpr_local_skipped"] += 1
            if last is not None:
                aircraft.rejections += 1
                if aircraft.rejections >= MAX_REJECTIONS:
                    aircraft.position, aircraft.rejections = None, 0
            return None

        self.stats[f"cpr_{kind}_ok"] += 1
        if not from_pair:
            relative = "aircraft" if against_last else "receiver"
            self.stats[f"cpr_local_{relative}_relative"] += 1
        aircraft.position, aircraft.rejections = fix, 0
        aircraft.pos_nic, aircraft.pos_rc = integrity
        if self.receiver is not None:
            range_nm = great_circle_m(*self.receiver, fix.lat_deg, fix.lon_deg) / METERS_PER_NM
            low, high = aircraft.range_min_nm, aircraft.range_max_nm
            aircraft.range_min_nm = range_nm if low is None else min(low, range_nm)
            aircraft.range_max_nm = range_nm if high is None else max(high, range_nm)
        return fix

    def _surface_pair_reference(self, last: Fix | None) -> tuple[float, float] | None:
        """What chooses among a surface pair's 90-degree repeats: the aircraft's last
        fix, however old, or else the receiver."""
        if last is not None:
            return last.lat_deg, last.lon_deg
        return self.receiver

    def _local_reference(self, last: Fix, t_s: float) -> tuple[tuple[float, float] | None, bool]:
        """What to decode a lone frame against, and whether that is the last fix:
        the last fix if it is recent, otherwise the receiver if the last fix was
        close enough to it, otherwise nothing."""
        if t_s - last.t_s <= LOCAL_REF_MAX_AGE_S:
            return (last.lat_deg, last.lon_deg), True
        if self.receiver is not None and great_circle_m(
            *self.receiver, last.lat_deg, last.lon_deg
        ) <= (RECEIVER_REF_MAX_NM * METERS_PER_NM):
            return self.receiver, False
        return None, False

    def _in_range(self, fix: Fix) -> bool:
        if self.receiver is None:
            return True
        range_m = great_circle_m(*self.receiver, fix.lat_deg, fix.lon_deg)
        return range_m <= self.max_range_nm * METERS_PER_NM

    @staticmethod
    def _reachable(last: Fix, fix: Fix) -> bool:
        limit_m = MAX_SPEED_KT * METERS_PER_S_PER_KT * abs(fix.t_s - last.t_s) + MOTION_MARGIN_M
        return great_circle_m(last.lat_deg, last.lon_deg, fix.lat_deg, fix.lon_deg) <= limit_m


def replay(
    events: Iterable[Demodulated | Progress],
    tracker: Tracker,
    *,
    interval_s: float,
    end_s: float | None = None,
    on_snapshot: Callable[[float], None],
    on_message: MessageHandler | None = None,
) -> None:
    """Feed messages to the tracker in time order, taking a snapshot each time
    message time passes a whole interval, and once more at the end.

    Silent aircraft expire just before each snapshot. Snapshots follow message
    time, not the wall clock, so a replay gives the same files however fast it
    runs.

    Progress marks (demodulate_chunks with progress=True) take the snapshots a
    quiet spell would otherwise hold up: on live input nothing may be heard for
    seconds, yet aircraft.json should keep updating and silent aircraft expire.
    They change no snapshot. A snapshot at T holds the messages before T; when a
    mark at t >= T arrives, every message so far is before T (a later one would
    already have taken the snapshot) and every message to come is at or after t.

    The end is end_s, or without it, the last mark or message.

    on_message, if given, sees each message after the tracker has (SBS output
    uses it to write one line per message).
    """
    k = 1
    last: float | None = None
    reached = 0.0

    def snapshot(now: float) -> None:
        nonlocal last
        tracker.expire(now)
        on_snapshot(now)
        last = now

    def snapshots_up_to(t: float) -> None:
        """Every snapshot due at or before t (a message at T comes after T's snapshot)."""
        nonlocal k
        while k * interval_s <= t:
            snapshot(k * interval_s)
            k += 1

    for event in events:
        reached = max(reached, event.t_s)
        snapshots_up_to(event.t_s)
        if not isinstance(event, Progress):
            payload = decode_message(event.message)
            fix = tracker.update(event, payload)
            if on_message is not None:
                on_message(event, payload, fix)
    end = reached if end_s is None else end_s
    snapshots_up_to(end)
    if last != end:
        snapshot(end)
