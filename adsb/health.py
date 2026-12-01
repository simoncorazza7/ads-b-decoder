"""Receiver health: what `python -m adsb check` measures, for bringing up and
tuning a receiver (docs/hardware/README.md).

Two kinds of numbers. From the raw samples, before any decoding:

- The noise floor, in dBFS: power relative to full scale (127.5 counts), the
  scale RSSI uses (demod.rssi_dbfs). Messages fill only a few percent of the
  samples, so the median sample power stands for the noise. For Gaussian noise
  the power |s|^2 is exponentially distributed, and its median is ln 2 times its
  mean; dividing by ln 2 gives the mean noise power.
- Clipped samples: I or Q at either end of the 8-bit converter (byte 0 or 255,
  -127.5 or +127.5 counts). Then the dongle is overloaded: pulses are flattened,
  and a strong signal can swamp everything else.

From the decoded messages: how many, of which kinds, how many needed a bit
fixed, how strong they arrived, and how many aircraft they came from.

The hints are rules of thumb, not referee values. "Strong" is dump1090-fa's
measure (its stats count messages above -3 dBFS as strong_signals); the other
thresholds are chosen to flag a clear problem, not to tune finely. The gain
sweep (docs/gain_sweep.py) does the fine tuning.
"""

import math
import statistics
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from adsb.demod import FULL_SCALE
from adsb.io import CENTRE, Chunk

STRONG_DBFS = -3.0  # dump1090-fa: a message above this is a strong signal
CLIPPED_WARN = 1e-3  # more clipped samples than 1 in 1,000
STRONG_WARN = 0.05  # more than 5% of messages strong
QUIET_DBFS = -40.0  # noise floor below this: hardly any gain


@dataclass
class SampleStats:
    """Noise floor and clipping over a stream, each sample counted once: only a
    chunk's own samples (first_owned to end_owned) count, not its overlaps."""

    samples: int = 0
    clipped: int = 0
    _median_powers: list[float] = field(default_factory=list)

    def add(self, chunk: Chunk) -> None:
        own = chunk.samples[chunk.first_owned : chunk.end_owned]
        if own.size == 0:
            return
        self.samples += own.size
        at_end = (np.abs(own.real) >= CENTRE) | (np.abs(own.imag) >= CENTRE)
        self.clipped += int(np.count_nonzero(at_end))
        power = own.real.astype(np.float64) ** 2 + own.imag.astype(np.float64) ** 2
        self._median_powers.append(float(np.median(power)))

    def watch(self, chunks: Iterable[Chunk]) -> Iterator[Chunk]:
        """Pass the chunks on, measuring each on the way."""
        for chunk in chunks:
            self.add(chunk)
            yield chunk

    @property
    def noise_floor_dbfs(self) -> float:
        if not self._median_powers:
            return -math.inf
        mean_noise_power = statistics.median(self._median_powers) / math.log(2)
        if mean_noise_power <= 0:
            return -math.inf
        return 10 * math.log10(mean_noise_power / FULL_SCALE**2)

    @property
    def clipped_fraction(self) -> float:
        return self.clipped / self.samples if self.samples else 0.0


@dataclass(frozen=True)
class Health:
    seconds: float
    noise_floor_dbfs: float
    clipped_fraction: float
    messages: int
    corrected: int  # needed a bit fixed
    by_df: dict[int, int]
    rssi_dbfs: list[float]
    aircraft: int
    placed: int  # aircraft with a position
    farthest: tuple[float, float] | None  # (NM, bearing) from the receiver, if it is known

    @property
    def strong_fraction(self) -> float:
        if not self.rssi_dbfs:
            return 0.0
        return sum(r > STRONG_DBFS for r in self.rssi_dbfs) / len(self.rssi_dbfs)

    @property
    def messages_per_minute(self) -> float:
        return 60 * self.messages / self.seconds if self.seconds else 0.0

    def to_json(self) -> dict[str, Any]:
        """The numbers, for programs (docs/gain_sweep.py) rather than people."""
        return {
            "seconds": self.seconds,
            "noise_floor_dbfs": self.noise_floor_dbfs,
            "clipped_fraction": self.clipped_fraction,
            "messages": self.messages,
            "messages_per_minute": self.messages_per_minute,
            "corrected": self.corrected,
            "by_df": {str(df): n for df, n in sorted(self.by_df.items())},
            "rssi_dbfs": {
                "min": min(self.rssi_dbfs, default=None),
                "median": statistics.median(self.rssi_dbfs) if self.rssi_dbfs else None,
                "max": max(self.rssi_dbfs, default=None),
            },
            "strong_fraction": self.strong_fraction,
            "aircraft": self.aircraft,
            "placed": self.placed,
            "farthest_nm": self.farthest[0] if self.farthest else None,
            "hints": hints(self),
        }


def hints(h: Health) -> list[str]:
    """What looks wrong, and what to try; nothing if all looks well."""
    out = []
    if h.clipped_fraction > CLIPPED_WARN:
        out.append(
            f"{h.clipped_fraction:.2%} of samples clip at the ends of the converter's range: "
            "the dongle is overloaded. Lower the gain (--gain 40, then lower), or filter "
            "out a strong transmitter nearby."
        )
    if h.messages == 0:
        out.append(
            "No messages. Check the antenna is connected (an SMA plug with a centre pin, not "
            "RP-SMA), that it can see the sky, and that aircraft are about (any flight-tracking "
            "site shows them)."
        )
    elif h.strong_fraction > STRONG_WARN:
        out.append(
            f"{h.strong_fraction:.0%} of messages are strong (above {STRONG_DBFS:.0f} dBFS, near "
            "full scale): the gain is probably too high. Try --gain 40."
        )
    if h.noise_floor_dbfs < QUIET_DBFS:
        out.append(
            f"The signal is very quiet (noise floor {h.noise_floor_dbfs:.1f} dBFS): the gain "
            "may be very low. Try --gain max."
        )
    return out


def format_health(h: Health, source: str) -> str:
    per_minute = h.messages_per_minute
    lines = [
        f"adsb check: {h.seconds:.1f} s of signal from {source}",
        f"  noise floor {h.noise_floor_dbfs:.1f} dBFS; {h.clipped_fraction:.3%} of samples clipped",
        f"  {h.messages:,} messages ({per_minute:,.0f} a minute);"
        f" {h.corrected:,} needed a bit fixed",
    ]
    if h.by_df:
        ordered = sorted(h.by_df.items(), key=lambda item: (-item[1], item[0]))
        lines.append("  by type: " + ", ".join(f"DF{df} {n:,}" for df, n in ordered))
    if h.rssi_dbfs:
        strong = sum(r > STRONG_DBFS for r in h.rssi_dbfs)
        lines.append(
            f"  signal {min(h.rssi_dbfs):.1f} to {max(h.rssi_dbfs):.1f} dBFS, median"
            f" {statistics.median(h.rssi_dbfs):.1f}; {strong:,} strong (above"
            f" {STRONG_DBFS:.0f} dBFS)"
        )
    aircraft = f"  {h.aircraft} aircraft, {h.placed} with a position"
    if h.farthest is not None:
        aircraft += f", the farthest {h.farthest[0]:.0f} NM (bearing {h.farthest[1]:.0f})"
    lines.append(aircraft)
    found = hints(h)
    if found:
        lines += ["Hints:"] + [f"  - {hint}" for hint in found]
    else:
        lines.append("No problems seen.")
    return "\n".join(lines)
