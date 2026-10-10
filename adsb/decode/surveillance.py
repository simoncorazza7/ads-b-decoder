"""Replies with address/parity: the 13-bit altitude and identity codes.

Reference: The 1090MHz Riddle (https://mode-s.org/1090mhz/), its part on Mode S
surveillance; ICAO Annex 10 Vol IV; and pyModeS's _altcode.py and _idcode.py.

A ground radar interrogates an aircraft, and the transponder replies. Six reply
formats carry one 13-bit code in bits 20-32:

    DF0   short air-air (ACAS) reply    altitude
    DF4   surveillance, altitude        altitude
    DF16  long air-air (ACAS) reply     altitude
    DF20  Comm-B, altitude              altitude (plus a Comm-B payload, stretch goal 4)
    DF5   surveillance, identity        identity (the squawk)
    DF21  Comm-B, identity              identity

These replies have no parity field of their own: the transponder XORs its
address into the CRC, so the remainder of the whole message *is* the address
(message.py accepts one only if that address is already known). Any bit error
changes the remainder, so an error only gets through if it happens to turn the
remainder into another known address.

The altitude code
-----------------
    1  2  3  4  5  6  7  8  9  10 11 12 13
    C1 A1 C2 A2 C4 A4 M  B1 Q  B2 D2 B4 D4

It is ADS-B's 12-bit altitude field (decode/altitude.py) with one more bit, M,
after the sixth. M = 1 means the altitude is in metres. That is rare and its
format loosely specified, and pyModeS (the referee) doesn't decode it either, so
it decodes to None. With M = 0, deleting M leaves exactly the 12-bit field: Q
then chooses 25 ft steps or Gillham code, as there.

The identity code
-----------------
    1  2  3  4  5  6  7  8  9  10 11 12 13
    C1 A1 C2 A2 C4 A4 X  B1 D1 B2 D2 B4 D4

The squawk set on the transponder is four octal digits, ABCD, and each digit is
three bits: A = A4 A2 A1, B = B4 B2 B1, C = C4 C2 C1, D = D4 D2 D1. The bits are
interleaved as in the altitude code (Mode A and Mode C replies share a layout);
X is unused. Unlike altitude, it isn't Gray-coded: the digits are plain binary.
"""

from dataclasses import dataclass

from adsb.bits import bits
from adsb.decode.altitude import decode_ac12
from adsb.message import Message

ALTITUDE_DFS = frozenset({0, 4, 16, 20})
IDENTITY_DFS = frozenset({5, 21})
CODE_BITS = 13
M_POSITION = 7  # in the altitude code, counted from the most significant bit

# Where each identity bit sits in the 13-bit code (1 = most significant).
IDENTITY_POSITIONS = {
    "C1": 1,
    "A1": 2,
    "C2": 3,
    "A2": 4,
    "C4": 5,
    "A4": 6,
    "B1": 8,
    "D1": 9,
    "B2": 10,
    "D2": 11,
    "B4": 12,
    "D4": 13,
}


@dataclass(frozen=True)
class ReplyAltitude:
    """DF0, 4, 16 or 20: the barometric altitude, or None if unavailable or unreadable."""

    alt_baro_ft: int | None


@dataclass(frozen=True)
class Identity:
    """DF5 or 21: the squawk, four octal digits such as "7000"."""

    squawk: str


def _check(code: int) -> None:
    if not 0 <= code < 1 << CODE_BITS:
        raise ValueError(f"code {code} does not fit in 13 bits")


def decode_ac13(code: int) -> int | None:
    """Return the altitude in feet, or None if unavailable, in metres or invalid."""
    _check(code)
    if (code >> (CODE_BITS - M_POSITION)) & 1:
        return None
    low = CODE_BITS - M_POSITION  # the six bits after M
    return decode_ac12(((code >> (low + 1)) << low) | (code & ((1 << low) - 1)))


def decode_id13(code: int) -> str:
    """Return the squawk as four octal digits."""
    _check(code)
    bit = {name: (code >> (CODE_BITS - p)) & 1 for name, p in IDENTITY_POSITIONS.items()}
    return "".join(str(4 * bit[f"{d}4"] + 2 * bit[f"{d}2"] + bit[f"{d}1"]) for d in "ABCD")


def decode_reply(msg: Message) -> ReplyAltitude | Identity | None:
    """The altitude or identity in an accepted reply, or None for any other DF."""
    if msg.df in ALTITUDE_DFS:
        return ReplyAltitude(decode_ac13(bits(msg.raw, msg.nbits, 20, 32)))
    if msg.df in IDENTITY_DFS:
        return Identity(decode_id13(bits(msg.raw, msg.nbits, 20, 32)))
    return None
