"""Make adsb/data/icao_ranges.csv, the countries ICAO address blocks belong to,
from tar1090's html/flags.js. adsb/data/README.md records which copy of that
file was used and why.

    python -I docs/make_icao_ranges.py PATH/TO/flags.js adsb/data/icao_ranges.csv

The rows keep flags.js's order, because order decides overlaps: an address
belongs to the first block that holds it, so a territory listed before the
United Kingdom's catch-all block wins its addresses, and Hong Kong's block, listed
before China's, wins those. One correction: flags.js gives the Cook Islands the
code "sk", which ISO 3166 gives Slovakia; the Cook Islands' code is "ck".

Every line of the file that holds a block must match the expected pattern, or
the script stops: nothing is half-read.
"""

import csv
import re
import sys
from pathlib import Path

ENTRY = re.compile(
    r"\{ start: 0x(?P<start>[0-9A-F]{6}), end: 0x(?P<end>[0-9A-F]{6}), "
    r'country: "(?P<country>[^"]+)", country_code: (?:"(?P<code>[a-z]{2})"|null) \},'
)
CORRECTIONS = {("Cook Islands", "sk"): "ck"}  # ISO 3166: sk is Slovakia


def blocks(text: str) -> list[dict]:
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if "start:" not in line:
            continue
        match = ENTRY.search(line)
        if match is None:
            raise ValueError(f"line {number} holds a block in an unexpected form: {line!r}")
        row = match.groupdict()
        start, end = int(row["start"], 16), int(row["end"], 16)
        if start > end:
            raise ValueError(f"line {number}: the block ends before it starts")
        code = CORRECTIONS.get((row["country"], row["code"]), row["code"])
        rows.append({"start": f"{start:06X}", "end": f"{end:06X}", "country": row["country"],
                     "code": code or ""})  # fmt: skip
    return rows


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = blocks(source.read_text(encoding="utf-8"))
    with out.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(
            f, fieldnames=["start", "end", "country", "code"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}: {len(rows)} blocks")


if __name__ == "__main__":
    main()
