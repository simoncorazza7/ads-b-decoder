"""M5 evidence: the whole chain on a synthetic scenario, and modes1.bin against pyModeS.

Run from the repository root (a few minutes; the demodulator is the plain
Python reference):

    python docs/m5_evidence.py

Writes docs/m5_evidence.md.
"""

import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyModeS  # noqa: E402

from adsb.decode import decode_extended_squitter  # noqa: E402
from adsb.demod import demodulate_chunks  # noqa: E402
from adsb.io import chunked, read_chunks  # noqa: E402
from adsb.message import KnownAddresses, to_hex  # noqa: E402
from adsb.scenario import random_aircraft, schedule  # noqa: E402
from adsb.synth import HI_RATE_HZ, amplitude_for_snr, render  # noqa: E402
from adsb.tracker import Tracker  # noqa: E402
from tests.geo import distance_m  # noqa: E402

TEST_RECEIVER = (52.0, 4.5)  # a public test location, not anyone's receiver
AIRCRAFT, SECONDS, SNR_DB, NOISE_RMS = 20, 10.0, 20.0, 5.0
STRETCH = 750  # modes1.bin: about 2 minutes of flight in 0.178 s


def scenario_chain() -> list[str]:
    """Synthesise a scenario, demodulate it, track it; compare every fix with the truth."""
    rng = np.random.default_rng(21)
    fleet = random_aircraft(AIRCRAFT, TEST_RECEIVER, SECONDS, rng=rng)
    plan = schedule(fleet, SECONDS, amplitude=amplitude_for_snr(SNR_DB, NOISE_RMS), rng=rng)
    n = round((plan[-1][0].start_hi / HI_RATE_HZ + 1e-3) * 2e6)
    samples = np.concatenate(list(render([tx for tx, _ in plan], n, noise_rms=NOISE_RMS, rng=rng)))

    truth_by_hex = defaultdict(list)
    for _, truth in plan:
        truth_by_hex[truth.hex].append(truth)

    tracker = Tracker(receiver=TEST_RECEIVER)
    errors: dict[str, list[float]] = defaultdict(list)
    for d in demodulate_chunks(chunked([samples]), KnownAddresses()):
        fix = tracker.update(d, decode_extended_squitter(d.message))
        if fix is None:
            continue
        # The truth record for this message: same hex, nearest in time.
        hex_ = to_hex(d.message.raw, d.message.nbits)
        truth = min(truth_by_hex[hex_], key=lambda r: abs(r.t_s - d.t_s))
        errors[truth.icao].append(
            distance_m(truth.lat_deg, truth.lon_deg, fix.lat_deg, fix.lon_deg)
        )

    worst = max(max(e) for e in errors.values())
    rows = [f"| {icao} | {len(e)} | {max(e):.1f} |" for icao, e in sorted(errors.items())]
    return [
        "## Criterion 1: a synthetic scenario, end to end",
        "",
        f"{AIRCRAFT} aircraft for {SECONDS:.0f} s at {SNR_DB:.0f} dB, synthesised, demodulated and "
        f"tracked. {len(errors)} of {AIRCRAFT} aircraft got positions; the largest error of any "
        f"fix against the truth file is **{worst:.1f} m** (the limit is 10 m).",
        "",
        "| Aircraft | Fixes | Largest error (m) |",
        "|---|---|---|",
        *rows,
        "",
    ]


def modes1_comparison() -> list[str]:
    found = list(demodulate_chunks(read_chunks(ROOT / "data" / "modes1.bin"), KnownAddresses()))

    def compare(scale: float) -> tuple[int, int, int, int]:
        messages = [replace(d, t_s=d.t_s * scale) for d in found]
        tracker = Tracker()
        ours = [tracker.update(d, decode_extended_squitter(d.message)) for d in messages]
        decoded = pyModeS.decode(
            [to_hex(d.message.raw, d.message.nbits) for d in messages],
            timestamps=[d.t_s for d in messages],
        )
        fixes = [(i, f) for i, f in enumerate(ours) if f is not None]
        same = later = unmatched = 0
        for k, r in enumerate(decoded):
            if r.get("latitude") is None:
                continue
            at = [
                i
                for i, f in fixes
                if distance_m(r["latitude"], r["longitude"], f.lat_deg, f.lon_deg) < 1e-3
            ]
            if not at:
                unmatched += 1
            elif k in at:
                same += 1
            else:
                later += 1
        return len(fixes), same, later, unmatched

    file_ours, file_same, file_later, file_unmatched = compare(1)
    ours, same, later, unmatched = compare(STRETCH)
    return [
        "## Criterion 2: modes1.bin against pyModeS batch mode",
        "",
        "Both decoders were fed the same messages (our 335 demodulated from the file) with the "
        "same timestamps, at two time scales. modes1.bin has its gaps cut out: about two minutes "
        "of flight in 0.178 s of file (see data/README.md).",
        "",
        "| Timestamps | Our fixes | pyModeS positions | equal to our fix at the same message | "
        "equal to our fix at a later message | matching none of ours |",
        "|---|---|---|---|---|---|",
        f"| file time | {file_ours} | {file_same + file_later + file_unmatched} | {file_same} | "
        f"{file_later} | {file_unmatched} |",
        f"| file time x {STRETCH} (about real time) | {ours} | {same + later + unmatched} "
        f"| {same} | {later} | {unmatched} |",
        "",
        "**File time.** pyModeS gives no positions. It rejects a position frame whose altitude "
        "differs from the last accepted one by more than max(500 ft, 100 ft/s x elapsed). The "
        "file's first two position frames are 1,175 ft apart but only 11.6 ms apart in file time, "
        "so the second is rejected; rejected frames don't update the anchor, and every later frame "
        "is further still from it. Our position policy (CLAUDE.md) has no altitude check, so we "
        "track normally.",
        "",
        "**Stretched time.** Every position pyModeS reports is one of our fixes, to within a "
        "millimetre. They differ only in which message carries it: pyModeS writes a pair's "
        "position into the older half of the pair too, and holds its first positions until three "
        "agree, then fills them in. So the positions match; only the attribution differs.",
        "",
    ]


def main() -> None:
    started = time.monotonic()
    report = ["# M5 evidence", "", *scenario_chain(), *modes1_comparison()]
    report += [
        f"Generated by `python docs/m5_evidence.py` in {time.monotonic() - started:.0f} s.",
        "",
    ]
    out = Path(__file__).resolve().parent / "m5_evidence.md"
    out.write_text("\n".join(report), encoding="utf-8", newline="\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
