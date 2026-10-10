"""The receiver's coverage: the farthest position heard in each direction (stretch goal 5).

Seen from the receiver, every position an aircraft reports has a bearing (the
direction, clockwise from true north) and a range. Split the compass into 72
sectors of 5 degrees and keep, in each, the farthest position ever heard: joined
up, those points outline how far the receiver can hear in each direction. Out
in the open it is roughly a circle set by the horizon (a few hundred NM for
aircraft at cruise height); hills, buildings and the antenna's mounting take
bites out of it, which is what makes the plot useful.

Only positions the tracker accepted count (tracker.py: a global CPR decode
first, then the range and speed checks), so one corrupt message can't plant a
spike. The bearing is the initial great-circle bearing from the receiver.

The outline is written as range.json beside aircraft.json and reloaded at the
next start, if it was made for the same receiver, so it builds up over days.
It reveals where the receiver is, like receiver.json, so it lives in
public/data, which git ignores.
"""

import math
from dataclasses import dataclass
from typing import Any

from adsb.tracker import METERS_PER_NM, great_circle_m

SECTOR_DEG = 5
SECTORS = 360 // SECTOR_DEG
SAME_PLACE_DEG = 1e-6  # receivers this close are the same receiver


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """The initial great-circle bearing from point 1 to point 2, in [0, 360)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360


@dataclass(frozen=True)
class Farthest:
    """The farthest position heard in one sector."""

    range_nm: float
    lat_deg: float
    lon_deg: float
    alt_baro_ft: int | None
    time_s: float  # as aircraft.json's "now": Unix time live, file time for files


class RangeOutline:
    def __init__(self, receiver: tuple[float, float]) -> None:
        self.receiver = receiver
        self.sectors: list[Farthest | None] = [None] * SECTORS

    def add(self, lat_deg: float, lon_deg: float, alt_baro_ft: int | None, time_s: float) -> None:
        """Count a position: it replaces its sector's farthest if it is farther."""
        bearing = bearing_deg(*self.receiver, lat_deg, lon_deg)
        sector = int(bearing // SECTOR_DEG) % SECTORS
        range_nm = great_circle_m(*self.receiver, lat_deg, lon_deg) / METERS_PER_NM
        current = self.sectors[sector]
        if current is None or range_nm > current.range_nm:
            self.sectors[sector] = Farthest(range_nm, lat_deg, lon_deg, alt_baro_ft, time_s)

    def to_json(self) -> dict[str, Any]:
        """range.json: the receiver, the sector size and each heard sector's farthest point."""
        sectors = []
        for i, farthest in enumerate(self.sectors):
            if farthest is None:
                continue
            entry: dict[str, Any] = {
                "bearing": i * SECTOR_DEG,  # where the sector starts
                "range_nm": round(farthest.range_nm, 2),
                "lat": round(farthest.lat_deg, 6),
                "lon": round(farthest.lon_deg, 6),
            }
            if farthest.alt_baro_ft is not None:
                entry["alt_baro"] = farthest.alt_baro_ft
            entry["time"] = round(farthest.time_s, 1)
            sectors.append(entry)
        return {"receiver": list(self.receiver), "sector_deg": SECTOR_DEG, "sectors": sectors}

    @classmethod
    def from_json(
        cls, data: dict[str, Any], receiver: tuple[float, float]
    ) -> "RangeOutline | None":
        """A saved outline, if it was made for this receiver with these sectors;
        otherwise None, to start afresh."""
        try:
            saved = data["receiver"]
            same = all(abs(a - b) <= SAME_PLACE_DEG for a, b in zip(saved, receiver, strict=True))
            if not same or data["sector_deg"] != SECTOR_DEG:
                return None
            outline = cls(receiver)
            for s in data["sectors"]:
                outline.sectors[int(s["bearing"]) // SECTOR_DEG] = Farthest(
                    float(s["range_nm"]),
                    float(s["lat"]),
                    float(s["lon"]),
                    s.get("alt_baro"),
                    float(s["time"]),
                )
        except (KeyError, TypeError, ValueError, IndexError):
            return None
        return outline
