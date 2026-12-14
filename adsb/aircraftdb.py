"""The aircraft database: what each ICAO address belongs to (registration,
type, description, year built, owner or operator).

A Mode S transponder sends its 24-bit address, never its registration or type,
so receivers look the address up in a database kept by enthusiasts. This reads
tar1090-db's aircraft.csv.gz (https://github.com/wiedehopf/tar1090-db, the csv
branch; its data comes from Mictronics' database), the file readsb and tar1090
use, as readsb reads it (aircraft.c, updateDetails). It is fetched by
data/fetch_aircraft_db.py into data/aircraft-db/, which git ignores: the
repository has no licence file, so it is used, not redistributed.

The file
--------
Gzipped text, one aircraft per line, ";" between fields:

    4840D6;PH-BXA;B738;00;BOEING 737-800;1999;KLM Royal Dutch Airlines;

the address (6 hex digits), registration, ICAO type designator, flags,
description, year built, and owner or operator, any of them empty. The flags
field is a string of "0" and "1"; as readsb reads it, a "1" in the n-th place
sets bit n of dbFlags: bit 0 military, 1 interesting, 2 PIA (a privacy ICAO
address) and 3 LADD (an aircraft on the FAA's limited-display list). readsb
keeps each text field in a fixed number of bytes (registration 12, type 4,
description 64, owner 64, year 4), cutting longer ones and dropping a UTF-8
character cut in two; so does this.

readsb also marks known military address blocks as military, whatever the
database says (aircraft.c isMilRange); this does not.

Memory
------
About 650,000 lines, 34 MB unpacked. Rather than a Python object per aircraft
(well over 100 MB), the unpacked text is kept as one bytes object, with NumPy
arrays of each line's address and where it starts and ends; a lookup is a
binary search and reads the one line it finds. About 50 MB in all, loaded in
well under a second.
"""

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# readsb's field sizes in bytes (track.h): longer values are cut.
FIELD_BYTES = {"registration": 12, "type_code": 4, "description": 64, "year": 4, "owner": 64}
FLAG_BITS = 16  # dbFlags is a uint16_t in readsb
HEX_DIGITS = 6


@dataclass(frozen=True)
class AircraftInfo:
    registration: str
    type_code: str  # the ICAO type designator, e.g. B738
    flags: int  # readsb's dbFlags: bit 0 military, 1 interesting, 2 PIA, 3 LADD
    description: str  # e.g. BOEING 737-800
    year: str
    owner: str  # owner or operator


def _field(raw: bytes, size: int) -> str:
    """A text field as readsb keeps it: at most `size` bytes, without a UTF-8
    character cut in two."""
    return raw[:size].decode("utf-8", errors="ignore")


def _flags(raw: bytes) -> int:
    return sum(1 << n for n, c in enumerate(raw[:FLAG_BITS]) if c == ord("1"))


def _hex_values(digits: np.ndarray) -> np.ndarray:
    """ASCII hex digits (any case) to their values, or -1 for anything else."""
    table = np.full(256, -1, dtype=np.int8)
    for i, c in enumerate(b"0123456789abcdef"):
        table[c] = i
    for i, c in enumerate(b"ABCDEF"):
        table[c] = 10 + i
    return table[digits]


class AircraftDatabase:
    def __init__(self, text: bytes) -> None:
        """Index the unpacked file (see the module docstring)."""
        data = np.frombuffer(text, dtype=np.uint8)
        ends = np.flatnonzero(data == ord("\n"))
        if len(text) and text[-1:] != b"\n":
            ends = np.append(ends, len(text))  # a last line without a newline
        starts = np.concatenate(([0], ends[:-1] + 1)) if len(ends) else ends
        # An entry starts with six hex digits and a ";"; any other line is skipped.
        entry = ends - starts > HEX_DIGITS
        starts, ends = starts[entry], ends[entry]
        digits = _hex_values(data[starts[:, None] + np.arange(HEX_DIGITS)])
        entry = (digits >= 0).all(axis=1) & (data[starts + HEX_DIGITS] == ord(";"))
        starts, ends, digits = starts[entry], ends[entry], digits[entry]
        addresses = np.zeros(len(starts), dtype=np.int64)
        for column in range(HEX_DIGITS):  # a column at a time: less memory than all at once
            addresses = addresses * 16 + digits[:, column]
        order = np.argsort(addresses, kind="stable")  # tar1090-db's is sorted already
        self._text = text
        self._addresses = addresses[order]
        self._starts, self._ends = starts[order], ends[order]

    @classmethod
    def load(cls, path: Path | str) -> "AircraftDatabase":
        """Read aircraft.csv.gz (or an unpacked aircraft.csv)."""
        raw = Path(path).read_bytes()
        return cls(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)

    def __len__(self) -> int:
        return len(self._addresses)

    def lookup(self, address: int) -> AircraftInfo | None:
        """What the database says about this 24-bit address, if anything."""
        i = int(np.searchsorted(self._addresses, address))
        if i == len(self._addresses) or self._addresses[i] != address:
            return None
        line = self._text[self._starts[i] : self._ends[i]].rstrip(b"\r")
        fields = line.split(b";")[1:7]
        fields += [b""] * (6 - len(fields))
        registration, type_code, flags, description, year, owner = fields
        size = FIELD_BYTES
        return AircraftInfo(
            registration=_field(registration, size["registration"]),
            type_code=_field(type_code, size["type_code"]),
            flags=_flags(flags),
            description=_field(description, size["description"]),
            year=_field(year, size["year"]),
            owner=_field(owner, size["owner"]),
        )
