"""Receiver statistics: stats.json, as dump1090-fa writes it.

References: dump1090-fa's README-json.md ("stats.json") and net_io.c
(appendStatsJson, generateStatsJson), whose key order and formats this follows,
and stats.c (how the periods roll).

What is in it
-------------
Five periods: "latest" (the minute so far), "last1min", "last5min" and
"last15min" (the last 1, 5 and 15 whole minutes) and "total" (since the run
began). Each has "start" and "end" (Unix time live, or with --wall-clock; file
time otherwise, as aircraft.json's "now") and:

- local: what the demodulator saw.
    samples_processed, samples_dropped   each sample once; dropped: the dongle's
                                         blocks lost when decoding fell behind
    modeac                               always 0: Mode A/C isn't decoded
    modes                                preambles that passed (demod.PreambleCounts)
    bad                                  of those, ones that gave no message
    unknown_icao                         of those, address/parity replies (and
                                         DF 24+) from addresses not known
    accepted                             messages with 0 and 1 bits corrected
    signal, noise, peak_signal           dBFS: the mean power of the messages,
                                         the noise floor, the strongest message
    strong_signals                       messages above -3 dBFS (close to clipping)
    gain_db                              the tuner's gain, when set (the dongle)
- cpr: what happened to position frames (tracker.py's module docstring).
- cpu: milliseconds of CPU time demodulating, reading and on everything else.
- tracks: aircraft first heard ("all"), and of those that expired, the ones
  with only one message and the ones never reliable.
- messages, and messages_by_df: messages accepted, in total and per DF (0-31).

Mean signal and noise are means of power, not of dB: 10 log10(mean(10^(dB/10))),
as dump1090-fa averages them. The noise is health.py's estimate (each chunk's
median sample power / ln 2) averaged over the chunks.

Where it differs from dump1090-fa
---------------------------------
- modes, bad and unknown_icao: dump1090-fa counts every preamble its
  demodulator tries (and at 2.4 MS/s tries several phases of each); ours
  counts the positions where the scan stopped, once each. The proportions
  are comparable, not the numbers.
- cpu: dump1090-fa reads each thread's own CPU clock. This reads the process's
  (time.process_time), split by what the main thread was doing at the time:
  inside the demodulator, inside the reader, or anything else. The fast
  demodulator's worker threads count as demodulating.
- filtered and altitude_suppressed are 0: there are no such filters here.
- No "remote" (no network input) and no "adaptive" (no adaptive gain).

How it is gathered
------------------
The run counts as it goes: SampleMeter and CpuMeter wrap the input and the
demodulator, the demodulator fills a PreambleCounts and the tracker its `stats`.
Each snapshot, ReceiverStats asks for those running totals, adds what has grown
since the last snapshot to the minute in progress, and rolls the minute when it
is over. Messages are counted one at a time (ReceiverStats.message), since each
brings a signal level.
"""

import math
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np

from adsb.demod import FULL_SCALE, Demodulated
from adsb.io import Chunk

T = TypeVar("T")

PERIOD_S = 60.0  # a minute: stats.json's periods are counted in them
KEPT_MINUTES = 15  # for last15min
STRONG_DBFS = -3.0  # dump1090-fa's strong signal: above this
CORRECTED_BITS = (0, 1)  # accepted[]: messages with 0 and 1 bits corrected
CPR_KEYS = (
    "surface",
    "airborne",
    "global_ok",
    "global_bad",
    "global_range",
    "global_speed",
    "global_skipped",
    "local_ok",
    "local_aircraft_relative",
    "local_receiver_relative",
    "local_skipped",
    "local_range",
    "local_speed",
)


@dataclass
class Period:
    """Counts over one span of stream time (seconds, as message times)."""

    start_s: float
    end_s: float
    counts: Counter[str] = field(default_factory=Counter)
    peak_power: float = 0.0  # the strongest message, as power relative to full scale


def combined(periods: Iterable[Period]) -> Period:
    """One period covering these, in order: their counts summed."""
    periods = list(periods)
    total = Period(periods[0].start_s, periods[-1].end_s)
    for period in periods:
        total.counts.update(period.counts)
        total.peak_power = max(total.peak_power, period.peak_power)
    return total


def _dbfs(power: float) -> float:
    return round(10 * math.log10(power), 1)


def period_json(period: Period, epoch_s: float, gain_db: float | None) -> dict[str, Any]:
    """One period as dump1090-fa writes it (net_io.c appendStatsJson)."""
    c = period.counts
    local: dict[str, Any] = {
        "samples_processed": c["samples_processed"],
        "samples_dropped": c["samples_dropped"],
        "modeac": 0,
        "modes": c["preambles"],
        "bad": c["bad"],
        "unknown_icao": c["unknown_icao"],
        "accepted": [c[f"accepted_{n}"] for n in CORRECTED_BITS],
    }
    if c["signals"] and c["signal_power_sum"] > 0:
        local["signal"] = _dbfs(c["signal_power_sum"] / c["signals"])
    if c["noise_chunks"] and c["noise_power_sum"] > 0:
        local["noise"] = _dbfs(c["noise_power_sum"] / c["noise_chunks"])
    if period.peak_power > 0:
        local["peak_signal"] = _dbfs(period.peak_power)
    local["strong_signals"] = c["strong_signals"]
    if gain_db is not None:
        local["gain_db"] = round(gain_db, 1)
    return {
        "start": round(epoch_s + period.start_s, 1),
        "end": round(epoch_s + period.end_s, 1),
        "local": local,
        "cpr": {key: c[f"cpr_{key}"] for key in CPR_KEYS} | {"filtered": 0},
        "altitude_suppressed": 0,
        "cpu": {name: int(c[f"cpu_{name}_s"] * 1000) for name in ("demod", "reader", "background")},
        "tracks": {name: c[f"tracks_{name}"] for name in ("all", "single_message", "unreliable")},
        "messages": c["messages"],
        "messages_by_df": [c[f"df_{df}"] for df in range(32)],
    }


class ReceiverStats:
    """The five periods of stats.json, kept up to date from running totals.

    `totals` returns everything counted so far that isn't counted per message:
    samples, preambles, noise, CPU time, the tracker's CPR and track counts.
    Each update takes what has grown since the last one into the minute in
    progress ("latest"); a minute ends at the first update at least PERIOD_S
    after it began, as dump1090-fa's do at its periodic update."""

    def __init__(
        self,
        totals: Callable[[], Counter[str]],
        *,
        start_s: float = 0.0,
        gain_db: float | None = None,
    ) -> None:
        self._totals = totals
        self._seen: Counter[str] = Counter()  # the totals at the last update
        self.start_s = start_s
        self.gain_db = gain_db
        self.latest = Period(start_s, start_s)
        self.minutes: deque[Period] = deque(maxlen=KEPT_MINUTES)
        self.done = Period(start_s, start_s)  # every whole minute so far, combined

    def message(self, d: Demodulated) -> None:
        """Count one accepted message, and its signal level."""
        c = self.latest.counts
        c["messages"] += 1
        c[f"df_{d.message.df}"] += 1
        c[f"accepted_{0 if d.message.corrected_bit is None else 1}"] += 1
        power = 10 ** (d.rssi_dbfs / 10)
        c["signal_power_sum"] += power
        c["signals"] += 1
        c["strong_signals"] += d.rssi_dbfs > STRONG_DBFS
        self.latest.peak_power = max(self.latest.peak_power, power)

    def update(self, now_s: float) -> None:
        """Bring the periods up to stream time now_s."""
        totals = Counter(self._totals())  # a copy: the caller may keep counting into it
        self.latest.counts.update(totals - self._seen)  # only what grew
        self._seen = totals
        self.latest.end_s = now_s
        if now_s - self.latest.start_s >= PERIOD_S:
            self.minutes.append(self.latest)
            self.done = combined([self.done, self.latest])
            self.latest = Period(now_s, now_s)

    def to_json(self, epoch_s: float = 0.0) -> dict[str, Any]:
        """stats.json. Before the first whole minute, the minute periods are
        empty and start and end where the run began."""

        def last(n: int) -> Period:
            if not self.minutes:
                return Period(self.start_s, self.start_s)
            return combined(list(self.minutes)[-n:])

        periods = {
            "latest": self.latest,
            "last1min": last(1),
            "last5min": last(5),
            "last15min": last(15),
            "total": combined([self.done, self.latest]),
        }
        return {name: period_json(p, epoch_s, self.gain_db) for name, p in periods.items()}


class SampleMeter:
    """Counts the samples, each once (a chunk's own, not its overlap), and
    estimates the noise floor of each chunk, as health.py does."""

    def __init__(self) -> None:
        self.samples = 0
        self.noise_power_sum = 0.0  # relative to full scale
        self.noise_chunks = 0

    def watch(self, chunks: Iterable[Chunk]) -> Iterator[Chunk]:
        """Pass the chunks on, measuring each on the way."""
        for chunk in chunks:
            own = chunk.samples[chunk.first_owned : chunk.end_owned]
            if own.size:
                self.samples += own.size
                power = own.real.astype(np.float64) ** 2 + own.imag.astype(np.float64) ** 2
                # Noise power is exponentially distributed: its median is ln 2 x its mean.
                self.noise_power_sum += float(np.median(power)) / math.log(2) / FULL_SCALE**2
                self.noise_chunks += 1
            yield chunk

    def totals(self) -> Counter[str]:
        return Counter(
            samples_processed=self.samples,
            noise_power_sum=self.noise_power_sum,
            noise_chunks=self.noise_chunks,
        )


class CpuMeter:
    """CPU time, split by what the main thread was doing: reading input (inside
    the iterator reading() wraps), demodulating (inside the one demodulating()
    wraps, less the reading done from within it) or anything else since the
    meter was made (tracking, writing files)."""

    def __init__(self, clock: Callable[[], float] = time.process_time) -> None:
        self._clock = clock
        self._start = clock()
        self._reading_s = 0.0
        self._inside_s = 0.0  # in the demodulator, reading included

    def _timed(self, items: Iterable[T], add: Callable[[float], None]) -> Iterator[T]:
        iterator = iter(items)
        while True:
            before = self._clock()
            try:
                item = next(iterator)
            except StopIteration:
                add(self._clock() - before)
                return
            add(self._clock() - before)
            yield item

    def reading(self, chunks: Iterable[T]) -> Iterator[T]:
        def add(s: float) -> None:
            self._reading_s += s

        return self._timed(chunks, add)

    def demodulating(self, events: Iterable[T]) -> Iterator[T]:
        def add(s: float) -> None:
            self._inside_s += s

        return self._timed(events, add)

    def totals(self) -> Counter[str]:
        return Counter(
            cpu_reader_s=self._reading_s,
            cpu_demod_s=self._inside_s - self._reading_s,
            cpu_background_s=self._clock() - self._start - self._inside_s,
        )
