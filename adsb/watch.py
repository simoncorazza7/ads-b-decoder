"""The watchlist: say when an aircraft worth a look is heard (`run --watch FILE`).

The file is plain text, one rule per line; `#` starts a comment. A rule is one
or more conditions, all of which must hold:

    type A388                     # any A380
    flight ACA* type B77?         # an Air Canada 777
    reg C-F*                      # a Canadian registration
    operator "*Air Force*"        # quotes for a pattern with spaces
    country Canada
    hex 4840d6
    squawk 7[567]00               # hijack, radio failure, emergency
    military                      # the aircraft database's flags
    interesting

Conditions name a field and give a pattern, as in file names: `*` is anything,
`?` one character, `[567]` one of those; case doesn't matter. The fields:

    hex       the 24-bit address, six hex digits
    flight    the callsign
    reg       the registration       )
    type      the ICAO type code     )  from the aircraft database
    desc      its description        )  (aircraftdb.py), so never matched
    operator  owner or operator      )  without it
    country   of registration, from the address (countries.py)
    squawk    the Mode A code

and four flags from the database, which take no pattern: military,
interesting, pia (a privacy ICAO address) and ladd (on the FAA's
limited-display list).

Each rule alerts once per visit: when it first matches an aircraft, which may
be after the aircraft was first heard (a callsign or squawk comes later). An
aircraft forgotten and heard again is a new visit (tracker.py's expiry).
"""

import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from adsb.countries import AddressBlocks
from adsb.tracker import METERS_PER_NM, NON_ICAO, Aircraft, great_circle_m


class WatchlistError(ValueError):
    """A line of the watchlist that can't be read; the message gives its number."""


def _hex(a: Aircraft, countries: AddressBlocks | None) -> str | None:
    return f"{a.key & 0xFFFFFF:06X}"


def _country(a: Aircraft, countries: AddressBlocks | None) -> str | None:
    if countries is None or a.key & NON_ICAO:
        return None
    block = countries.country(a.key)
    return block.country if block else None


# What each field reads from an aircraft (None: unknown, which matches nothing).
FIELDS: dict[str, Callable[[Aircraft, AddressBlocks | None], str | None]] = {
    "hex": _hex,
    "flight": lambda a, _: a.callsign,
    "reg": lambda a, _: a.info.registration if a.info else None,
    "type": lambda a, _: a.info.type_code if a.info else None,
    "desc": lambda a, _: a.info.description if a.info else None,
    "operator": lambda a, _: a.info.owner if a.info else None,
    "country": _country,
    "squawk": lambda a, _: a.squawk,
}
# The aircraft database's flags (readsb's dbFlags bits).
FLAGS = {"military": 1, "interesting": 2, "pia": 4, "ladd": 8}


@dataclass(frozen=True)
class Rule:
    text: str  # the line as written, without its comment
    patterns: tuple[tuple[str, str], ...]  # (field, pattern in upper case)
    flags: int  # every one of these bits must be set

    def matches(self, a: Aircraft, countries: AddressBlocks | None) -> bool:
        if self.flags and (a.info is None or a.info.flags & self.flags != self.flags):
            return False
        for name, pattern in self.patterns:
            value = FIELDS[name](a, countries)
            if not value or not fnmatchcase(value.upper(), pattern):
                return False
        return True


def _rule(line: str, number: int) -> Rule | None:
    try:
        words = shlex.split(line, comments=True)
    except ValueError as error:  # an unclosed quote
        raise WatchlistError(f"line {number}: {error}") from error
    if not words:
        return None
    patterns: list[tuple[str, str]] = []
    flags = 0
    i = 0
    while i < len(words):
        name = words[i].lower()
        if name in FLAGS:
            flags |= FLAGS[name]
            i += 1
        elif name in FIELDS:
            if i + 1 == len(words):
                raise WatchlistError(f"line {number}: {name} needs a pattern")
            patterns.append((name, words[i + 1].upper()))
            i += 2
        else:
            raise WatchlistError(f"line {number}: unknown field {words[i]!r}")
    return Rule(_without_comment(line), tuple(patterns), flags)


def _without_comment(line: str) -> str:
    """The line up to a `#` outside quotes, trimmed."""
    quoted = False
    for i, c in enumerate(line):
        if c == '"':
            quoted = not quoted
        elif c == "#" and not quoted:
            return line[:i].strip()
    return line.strip()


@dataclass(frozen=True)
class Watchlist:
    rules: tuple[Rule, ...]

    @classmethod
    def parse(cls, text: str) -> "Watchlist":
        rules = (_rule(line, n) for n, line in enumerate(text.splitlines(), start=1))
        return cls(tuple(rule for rule in rules if rule is not None))

    @classmethod
    def load(cls, path: Path) -> "Watchlist":
        return cls.parse(path.read_text(encoding="utf-8"))

    def matches(self, a: Aircraft, countries: AddressBlocks | None = None) -> list[Rule]:
        return [rule for rule in self.rules if rule.matches(a, countries)]


class Watcher:
    """Checks aircraft against a watchlist and remembers what each visit has
    already been alerted for."""

    def __init__(self, watchlist: Watchlist, countries: AddressBlocks | None = None) -> None:
        self.watchlist = watchlist
        self.countries = countries
        # Per aircraft key: the Aircraft object of this visit (a new one after
        # expiry) and the rules it has matched.
        self._alerted: dict[int, tuple[Aircraft, set[Rule]]] = {}

    def check(self, aircraft: Iterable[Aircraft]) -> list[tuple[Aircraft, Rule]]:
        """The new matches among the aircraft heard now (all of them, so that the
        ones gone can be forgotten)."""
        alerts: list[tuple[Aircraft, Rule]] = []
        alerted: dict[int, tuple[Aircraft, set[Rule]]] = {}
        for a in aircraft:
            before = self._alerted.get(a.key)
            done = before[1] if before is not None and before[0] is a else set()
            for rule in self.watchlist.matches(a, self.countries):
                if rule not in done:
                    done.add(rule)
                    alerts.append((a, rule))
            alerted[a.key] = (a, done)
        self._alerted = alerted
        return alerts


def alert_text(
    a: Aircraft,
    rule: Rule,
    *,
    when: str,
    receiver: tuple[float, float] | None = None,
    countries: AddressBlocks | None = None,
) -> str:
    """One alert as a line: when, who, how high and far, and which rule."""
    info = a.info
    parts = [when, a.callsign or "-"]
    if info and info.registration:
        parts.append(info.registration)
    if info and (info.description or info.type_code):
        parts.append(
            f"{info.description} ({info.type_code})"
            if info.description and info.type_code
            else info.description or info.type_code
        )
    parts.append(("~" if a.key & NON_ICAO else "") + f"{a.key & 0xFFFFFF:06x}")
    country = _country(a, countries)
    if country:
        parts.append(country)
    if a.on_ground:
        parts.append("on the ground")
    elif a.alt_baro_ft is not None:
        parts.append(f"{a.alt_baro_ft:,} ft")
    if receiver is not None and a.position is not None:
        metres = great_circle_m(*receiver, a.position.lat_deg, a.position.lon_deg)
        parts.append(f"{metres / METERS_PER_NM:.1f} NM")
    if a.squawk:
        parts.append(f"squawk {a.squawk}")
    return "  ".join(parts) + f"  [{rule.text}]"
