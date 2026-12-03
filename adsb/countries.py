"""The country an aircraft is registered in, from its 24-bit ICAO address.

ICAO hands each state blocks of addresses (Annex 10, Volume III, Chapter 9), and
a state gives its aircraft addresses from its own blocks, so an address says
where the aircraft is registered (not who operates it, nor where it flies):
4840D6 is in the Netherlands' block 480000-487FFF, A00001 in the United
States' A00000-AFFFFF.

The table, adsb/data/icao_ranges.csv, comes from tar1090's html/flags.js
(adsb/data/README.md says which copy and how it was converted). Some blocks lie
inside others: a territory such as Bermuda inside the United Kingdom's, Hong
Kong inside China's. As in tar1090's findICAORange, an address belongs to the
first block in the table that holds it, and the table lists the smaller blocks
first.

This is a lookup for the map and the table, not a decoded message field.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "data" / "icao_ranges.csv"


@dataclass(frozen=True)
class AddressBlock:
    start: int
    end: int
    country: str
    code: str | None  # ISO 3166 two-letter code; None for ICAO's own blocks


@dataclass(frozen=True)
class AddressBlocks:
    blocks: tuple[AddressBlock, ...]

    @classmethod
    def load(cls, path: Path = TABLE) -> "AddressBlocks":
        with path.open(encoding="utf-8", newline="") as f:
            return cls(
                tuple(
                    AddressBlock(
                        int(row["start"], 16),
                        int(row["end"], 16),
                        row["country"],
                        row["code"] or None,
                    )
                    for row in csv.DictReader(f)
                )
            )

    def country(self, address: int) -> AddressBlock | None:
        """The first block that holds the address, or None (unassigned, or not an
        ICAO address at all)."""
        for block in self.blocks:
            if block.start <= address <= block.end:
                return block
        return None

    def to_json(self) -> list[list]:
        """[start, end, country, code] for each block, in order, for the web map."""
        return [[b.start, b.end, b.country, b.code] for b in self.blocks]
