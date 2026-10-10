"""Comm-B replies (DF20/21): which register the 56-bit MB field holds, and the
registers BDS 2,0, 4,0, 5,0 and 6,0 (stretch goal 4).

Reference: The 1090MHz Riddle (https://mode-s.org/1090mhz/), its part on Mode S
Comm-B and enhanced surveillance; ICAO Doc 9871, which defines the registers;
and pyModeS's decoder/bds (the referee). MB bits are numbered 1-56.

What Comm-B is
--------------
A ground radar can ask a transponder for one of its "registers" (BDS, Comm-B
Data Selector, written as two hex digits such as 4,0), and the answer comes
back in a DF20 (with altitude) or DF21 (with identity) reply as the 56-bit MB
field. Only the radar knows which register it asked for; the reply doesn't say.
A receiver listening in has to work it out from the bits.

Which register? (the inference)
-------------------------------
1. Some registers start with their own number: BDS 1,0, 2,0 and 3,0 begin with
   the byte 0x10, 0x20 or 0x30, and BDS 1,7 (the capability report) has its
   own fixed pattern. If one of these checks passes, that is the register.
2. BDS 4,0, 5,0 and 6,0 have no such label. Each field there has a status bit,
   and when a status bit is clear its value bits must be zero; reserved bits
   must be zero; and values must be physically plausible (a bank of at most
   35 degrees, speeds up to 600 kt, Mach up to 1, vertical rates up to
   6,000 ft/min). Random bits rarely pass all that, but a real report of one
   register can pass another's checks too: 5,0 and 6,0 especially.
3. If both 5,0 and 6,0 pass, each is decoded and compared with what is already
   known about the aircraft (its ADS-B ground speed and track, and earlier
   Comm-B speeds and heading); the closer one wins.

candidates() gives the same list, in the same order, as pyModeS's infer().
resolve() then decides more cautiously than taking the first: an ambiguity it
can't settle is dropped, because a wrong register gives wrong winds.

The registers decoded
---------------------
BDS 2,0, aircraft identification: 0x20, then eight 6-bit characters, as in ADS-B
identification (decode/ident.py).

BDS 4,0, selected vertical intention:
    1      MCP/FCU selected altitude status     2-13   value x 16 ft
    14     FMS selected altitude status         15-26  value x 16 ft
    27     barometric setting status            28-39  800 + value x 0.1 hPa
    40-47  reserved (zero)
    48     mode status       49 VNAV    50 altitude hold    51 approach
    52-53  reserved (zero)
    54     target altitude source status        55-56  source

BDS 5,0, track and turn report:
    1      roll status          2 sign   3-11  roll x 45/256 degrees
    12     true track status   13 sign  14-23  track x 90/512 degrees
    24     ground speed status          25-34  value x 2 kt
    35     track rate status   36 sign  37-45  rate x 8/256 degrees/s
    46     true airspeed status         47-56  value x 2 kt

BDS 6,0, heading and speed report:
    1      magnetic heading status    2 sign   3-12  heading x 90/512 degrees
    13     indicated airspeed status          14-23  value kt
    24     Mach status                        25-34  value x 2.048/512
    35     barometric vertical rate status   36 sign  37-45  value x 32 ft/min
    46     inertial vertical rate status     47 sign  48-56  value x 32 ft/min

A sign bit and its magnitude together are a two's complement number: with the
sign set, the value is the magnitude minus 2**width.
"""

import math
from dataclasses import dataclass
from typing import Any

from adsb.decode.ident import CHARSET, INVALID_CHAR
from adsb.decode.surveillance import Identity, ReplyAltitude

MB_BITS = 56
TARGET_ALT_SOURCES = ("unknown", "aircraft_altitude", "mcp_fcu", "fms")


def _field(mb: int, start: int, end: int) -> int:
    """MB bits start..end (1-indexed, inclusive)."""
    return (mb >> (MB_BITS - end)) & ((1 << (end - start + 1)) - 1)


def _bit(mb: int, n: int) -> int:
    return _field(mb, n, n)


def _signed(magnitude: int, width: int, sign: int) -> int:
    return magnitude - (1 << width) if sign else magnitude


def _wrong_status(mb: int, status: int, start: int, end: int) -> bool:
    """A clear status bit with nonzero value bits: not this register."""
    return _bit(mb, status) == 0 and _field(mb, start, end) != 0


# --- The registers -----------------------------------------------------------------


@dataclass(frozen=True)
class CommB:
    """An accepted DF20/21: its altitude or identity, and the MB field still to be
    resolved (that needs the aircraft's state, so the tracker does it)."""

    reply: ReplyAltitude | Identity
    mb: int


@dataclass(frozen=True)
class CommBIdentification:
    """BDS 2,0."""

    callsign: str


@dataclass(frozen=True)
class VerticalIntention:
    """BDS 4,0."""

    selected_alt_mcp_ft: int | None
    selected_alt_fms_ft: int | None
    qnh_hpa: float | None
    vnav: bool | None  # the three modes are None when the mode status bit is clear
    alt_hold: bool | None
    approach: bool | None
    target_alt_source: str | None  # one of TARGET_ALT_SOURCES


@dataclass(frozen=True)
class TrackAndTurn:
    """BDS 5,0."""

    roll_deg: float | None  # positive: right wing down
    true_track_deg: float | None
    gs_kt: int | None
    track_rate_deg_s: float | None
    tas_kt: int | None


@dataclass(frozen=True)
class HeadingAndSpeed:
    """BDS 6,0."""

    mag_heading_deg: float | None
    ias_kt: int | None
    mach: float | None
    baro_rate_fpm: int | None
    inertial_rate_fpm: int | None


Register = CommBIdentification | VerticalIntention | TrackAndTurn | HeadingAndSpeed


def decode_identification(mb: int) -> str:
    """BDS 2,0's callsign, outer spaces stripped."""
    chars = (CHARSET[_field(mb, 9 + 6 * i, 14 + 6 * i)] for i in range(8))
    return "".join(chars).strip(" ")


def decode_vertical_intention(mb: int) -> VerticalIntention:
    modes = _bit(mb, 48) == 1
    return VerticalIntention(
        selected_alt_mcp_ft=_field(mb, 2, 13) * 16 if _bit(mb, 1) else None,
        selected_alt_fms_ft=_field(mb, 15, 26) * 16 if _bit(mb, 14) else None,
        qnh_hpa=_field(mb, 28, 39) * 0.1 + 800.0 if _bit(mb, 27) else None,
        vnav=_bit(mb, 49) == 1 if modes else None,
        alt_hold=_bit(mb, 50) == 1 if modes else None,
        approach=_bit(mb, 51) == 1 if modes else None,
        target_alt_source=TARGET_ALT_SOURCES[_field(mb, 55, 56)] if _bit(mb, 54) else None,
    )


def decode_track_and_turn(mb: int) -> TrackAndTurn:
    roll = track = rate = None
    if _bit(mb, 1):
        roll = _signed(_field(mb, 3, 11), 9, _bit(mb, 2)) * 45.0 / 256.0
    if _bit(mb, 12):
        track = (_signed(_field(mb, 14, 23), 10, _bit(mb, 13)) * 90.0 / 512.0) % 360.0
    if _bit(mb, 35):
        rate = _signed(_field(mb, 37, 45), 9, _bit(mb, 36)) * 8.0 / 256.0
    return TrackAndTurn(
        roll_deg=roll,
        true_track_deg=track,
        gs_kt=_field(mb, 25, 34) * 2 if _bit(mb, 24) else None,
        track_rate_deg_s=rate,
        tas_kt=_field(mb, 47, 56) * 2 if _bit(mb, 46) else None,
    )


def decode_heading_and_speed(mb: int) -> HeadingAndSpeed:
    heading = None
    if _bit(mb, 1):
        heading = (_signed(_field(mb, 3, 12), 10, _bit(mb, 2)) * 90.0 / 512.0) % 360.0
    return HeadingAndSpeed(
        mag_heading_deg=heading,
        ias_kt=_field(mb, 14, 23) if _bit(mb, 13) else None,
        mach=_field(mb, 25, 34) * 2.048 / 512.0 if _bit(mb, 24) else None,
        baro_rate_fpm=_signed(_field(mb, 37, 45), 9, _bit(mb, 36)) * 32 if _bit(mb, 35) else None,
        inertial_rate_fpm=(
            _signed(_field(mb, 48, 56), 9, _bit(mb, 47)) * 32 if _bit(mb, 46) else None
        ),
    )


# --- Plausibility checks, as pyModeS's ------------------------------------------------


def is_bds10(mb: int) -> bool:
    if _field(mb, 1, 8) != 0x10 or _field(mb, 10, 14) != 0:
        return False
    overlay, subnet = _bit(mb, 15), _field(mb, 17, 23)
    return not (overlay == 1 and subnet < 5) and not (overlay == 0 and subnet > 4)


def is_bds17(mb: int) -> bool:
    return mb != 0 and _bit(mb, 7) == 1 and _field(mb, 25, 56) == 0


def is_bds20(mb: int) -> bool:
    if _field(mb, 1, 8) != 0x20:
        return False
    return all(CHARSET[_field(mb, 9 + 6 * i, 14 + 6 * i)] != INVALID_CHAR for i in range(8))


def is_bds30(mb: int) -> bool:
    return _field(mb, 1, 8) == 0x30 and _field(mb, 16, 22) < 48 and _field(mb, 29, 30) != 3


def is_bds40(mb: int) -> bool:
    if mb == 0:
        return False
    gates = ((1, 2, 13), (14, 15, 26), (27, 28, 39), (48, 49, 51), (54, 55, 56))
    if any(_wrong_status(mb, *gate) for gate in gates):
        return False
    return _field(mb, 40, 47) == 0 and _field(mb, 52, 53) == 0


def is_bds50(mb: int) -> bool:
    if mb == 0:
        return False
    gates = ((1, 2, 11), (12, 13, 23), (24, 25, 34), (35, 36, 45), (46, 47, 56))
    if any(_wrong_status(mb, *gate) for gate in gates):
        return False
    if _bit(mb, 1) and abs(_signed(_field(mb, 3, 11), 9, _bit(mb, 2)) * 45.0 / 256.0) > 35.0:
        return False
    gs, tas = _field(mb, 25, 34) * 2, _field(mb, 47, 56) * 2
    if (_bit(mb, 24) and gs > 600) or (_bit(mb, 46) and tas > 600):
        return False
    return not (_bit(mb, 24) and _bit(mb, 46) and abs(tas - gs) > 200)


def is_bds60(mb: int) -> bool:
    if mb == 0:
        return False
    gates = ((1, 2, 12), (13, 14, 23), (24, 25, 34), (35, 36, 45), (46, 47, 56))
    if any(_wrong_status(mb, *gate) for gate in gates):
        return False
    if _bit(mb, 13) and _field(mb, 14, 23) > 500:
        return False
    if _bit(mb, 24) and _field(mb, 25, 34) * 2.048 / 512.0 > 1.0:
        return False
    if _bit(mb, 35) and abs(_signed(_field(mb, 37, 45), 9, _bit(mb, 36)) * 32) > 6000:
        return False
    return not (_bit(mb, 46) and abs(_signed(_field(mb, 48, 56), 9, _bit(mb, 47)) * 32) > 6000)


# Registers that carry their own number (or, for 1,7, a fixed pattern): (code, first byte, check).
LABELLED = (("1,0", 0x10, is_bds10), ("1,7", None, is_bds17), ("2,0", 0x20, is_bds20))
LABELLED += (("3,0", 0x30, is_bds30),)
UNLABELLED = (("4,0", is_bds40), ("5,0", is_bds50), ("6,0", is_bds60))
LABELLED_CODES = frozenset(code for code, _, _ in LABELLED)


# --- Inference --------------------------------------------------------------------------


@dataclass(frozen=True)
class Known:
    """What the tracker already knows about the aircraft, to tell 5,0 from 6,0."""

    gs_kt: float | None = None
    track_deg: float | None = None
    tas_kt: float | None = None
    mag_heading_deg: float | None = None
    ias_kt: float | None = None
    mach: float | None = None

    def as_pymodes(self) -> dict[str, Any]:
        """The same state as pyModeS's `known=` dict (for tests against the referee)."""
        names = {
            "groundspeed": self.gs_kt,
            "track": self.track_deg,
            "tas": self.tas_kt,
            "heading": self.mag_heading_deg,
            "ias": self.ias_kt,
            "mach": self.mach,
        }
        return {name: value for name, value in names.items() if value is not None}


def _score(code: str, mb: int, known: Known) -> float:
    """How far a 5,0 or 6,0 reading is from what is known (lower is closer; inf when
    nothing can be compared). Each difference is divided by a typical spread: 50 kt,
    30 degrees, Mach 0.1. The same scoring as pyModeS's."""
    if code == "5,0":
        r = decode_track_and_turn(mb)
        pairs = [
            (r.gs_kt, known.gs_kt, 50.0, False),
            (r.true_track_deg, known.track_deg, 30.0, True),
            (r.tas_kt, known.tas_kt, 50.0, False),
        ]
    else:
        h = decode_heading_and_speed(mb)
        pairs = [
            (h.mag_heading_deg, known.mag_heading_deg, 30.0, True),
            (h.ias_kt, known.ias_kt, 50.0, False),
            (h.mach, known.mach, 0.1, False),
        ]
    score, compared = 0.0, 0
    for ours, theirs, scale, angular in pairs:
        if ours is None or theirs is None:
            continue
        distance = abs(float(ours) - float(theirs))
        if angular:
            distance %= 360.0
            distance = min(distance, 360.0 - distance)
        score += distance / scale
        compared += 1
    return score if compared else math.inf


def candidates(mb: int, known: Known | None = None) -> list[str]:
    """Every register whose checks the MB passes: a labelled one first (at most
    one), then 4,0, 5,0 and 6,0; with `known`, 5,0 and 6,0 in order of closeness."""
    if mb == 0:
        return []
    found = []
    for code, first_byte, check in LABELLED:
        if (first_byte is None or _field(mb, 1, 8) == first_byte) and check(mb):
            found.append(code)
            break
    found += [code for code, check in UNLABELLED if check(mb)]
    pair = [c for c in found if c in ("5,0", "6,0")]
    if known is not None and known.as_pymodes() and len(pair) > 1:
        ranked = sorted(pair, key=lambda c: _score(c, mb, known))
        first = found.index(pair[0])
        found = found[:first] + ranked + [c for c in found[first:] if c not in pair]
    return found


def resolve(mb: int, known: Known | None) -> Register | None:
    """The register an MB most likely holds, decoded, or None if it isn't one we
    decode or it's ambiguous. Rules, in order:

    - a labelled register (1,0, 1,7, 2,0, 3,0) is that register (only 2,0 is decoded);
    - a single unlabelled candidate is that register;
    - 5,0 against 6,0 is settled by `known`, if one is strictly closer;
    - anything else is ambiguous, and dropped.
    """
    found = candidates(mb)
    if not found:
        return None
    if found[0] in LABELLED_CODES:
        code = found[0]
    elif len(found) == 1:
        code = found[0]
    elif found == ["5,0", "6,0"] and known is not None:
        track, heading = _score("5,0", mb, known), _score("6,0", mb, known)
        if track == heading:  # equally close, or nothing to compare
            return None
        code = "5,0" if track < heading else "6,0"
    else:
        return None
    if code == "2,0":
        return CommBIdentification(decode_identification(mb))
    if code == "4,0":
        return decode_vertical_intention(mb)
    if code == "5,0":
        return decode_track_and_turn(mb)
    if code == "6,0":
        return decode_heading_and_speed(mb)
    return None  # 1,0, 1,7 and 3,0: recognised, not decoded
