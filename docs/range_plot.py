"""Stretch goal 5: a polar range plot, the farthest position heard in each direction.

Run from the repository root:

    python docs/range_plot.py          # synthetic demo: writes docs/range_plot.png (~2 min)
    python docs/range_plot.py --from public/data/range.json --out range.png

The second form plots what `python -m adsb run --json public/data` has built up
for a real receiver. That outline shows where the receiver is, so keep its plot
out of git (as public/data is) unless you mean to publish it.

The demo replays data/range_demo.bin, made on first use and gitignored: 120
aircraft for 20 s around a public test location at 15 dB, decoded and tracked as
`run` does. Its aircraft start 10-120 NM out with nothing in the way, so its
outline is close to a circle; a real one is shaped by the horizon, the terrain
and the antenna.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsb.coverage import SECTOR_DEG, RangeOutline  # noqa: E402
from adsb.demod_fast import demodulate_chunks  # noqa: E402
from adsb.io import SAMPLE_RATE_HZ, read_chunks, write_iq_file  # noqa: E402
from adsb.message import KnownAddresses  # noqa: E402
from adsb.scenario import random_aircraft, schedule  # noqa: E402
from adsb.synth import amplitude_for_snr, render  # noqa: E402
from adsb.tracker import Tracker, replay  # noqa: E402

DEMO = ROOT / "data" / "range_demo.bin"
TEST_RECEIVER = (52.0, 4.5)  # a public test location
AIRCRAFT, SECONDS, SNR_DB, NOISE_RMS, SEED = 120, 20.0, 15.0, 5.0, 5


def demo_outline() -> dict:
    if not DEMO.is_file():
        print(f"generating {DEMO} (once) ...", flush=True)
        rng = np.random.default_rng(SEED)
        fleet = random_aircraft(AIRCRAFT, TEST_RECEIVER, SECONDS, rng=rng)
        plan = schedule(fleet, SECONDS, amplitude=amplitude_for_snr(SNR_DB, NOISE_RMS), rng=rng)
        n = round(SECONDS * SAMPLE_RATE_HZ)
        write_iq_file(DEMO, render([tx for tx, _ in plan], n, noise_rms=NOISE_RMS, rng=rng))
    outline = RangeOutline(TEST_RECEIVER)
    tracker = Tracker(
        receiver=TEST_RECEIVER,
        on_fix=lambda a, fix: outline.add(fix.lat_deg, fix.lon_deg, a.alt_baro_ft, fix.t_s),
    )
    events = demodulate_chunks(read_chunks(DEMO), KnownAddresses(), progress=True)
    replay(events, tracker, interval_s=1.0, on_snapshot=lambda now: None)
    return outline.to_json()


def plot(outline: dict, path: Path, note: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference palette (light), as docs/m4_synthetic.py: categorical slot 1 and the ink tokens.
    surface, ink, muted, grid, series = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#2a78d6"
    sectors = outline["sectors"]
    width = np.radians(outline["sector_deg"])
    # One wedge per sector, from its start to its end, out to the farthest position.
    starts = np.radians([s["bearing"] for s in sectors])
    ranges = [s["range_nm"] for s in sectors]

    fig = plt.figure(figsize=(6.4, 7.0), dpi=150, facecolor=surface)
    ax = fig.add_axes((0.08, 0.06, 0.84, 0.76), projection="polar", facecolor=surface)
    ax.set_theta_zero_location("N")  # bearings: north up, clockwise, as on a compass
    ax.set_theta_direction(-1)
    ax.bar(
        starts + width / 2,
        ranges,
        width=width,
        color=series,
        alpha=0.35,
        edgecolor=series,
        linewidth=0.8,
        zorder=3,
    )
    top = max(ranges, default=50)
    ax.set_rlim(0, top * 1.1)
    ax.set_rlabel_position(112.5)
    ax.tick_params(colors=muted, labelsize=8)
    ax.set_xticks(np.radians(range(0, 360, 45)))
    ax.set_xticklabels(["N", "45", "E", "135", "S", "225", "W", "315"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda r, _: f"{r:.0f} NM"))
    ax.grid(True, color=grid, linewidth=0.6)
    ax.spines["polar"].set_color(grid)

    heard = len(sectors)
    fig.text(0.06, 0.955, "Farthest position heard, by bearing", color=ink, fontsize=12)
    fig.text(
        0.06,
        0.92,
        f"{heard} of {360 // SECTOR_DEG} sectors of {SECTOR_DEG} degrees heard;"
        f" farthest {top:.0f} NM. {note}",
        color=muted,
        fontsize=8,
    )
    fig.savefig(path, facecolor=surface)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a receiver's range outline.")
    parser.add_argument("--from", dest="source", type=Path, help="a range.json to plot")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("range_plot.png"))
    args = parser.parse_args()
    if args.source:
        outline = json.loads(args.source.read_text(encoding="utf-8"))
        note = f"From {args.source.name}."
    else:
        outline = demo_outline()
        note = f"Synthetic: {AIRCRAFT} aircraft for {SECONDS:.0f} s, 10-120 NM out."
    plot(outline, args.out, note)


if __name__ == "__main__":
    main()
