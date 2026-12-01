"""Look at the signal itself: the converter's input, and real pulses.

Run from the repository root:

    python docs/signal_plot.py --ifile data/modes1.bin            # writes docs/signal_plot.png
    python docs/signal_plot.py --ifile data/first.bin --out first.png --seconds 5

For a recording from `python -m adsb record` (docs/hardware/README.md), or any
2 MS/s RTL-SDR file. Three panels, each on its own axes:

- The raw I and Q bytes. Noise makes a bell around 127.5, the converter's
  middle. Its width is the noise level, which the gain sets. Spikes at 0 and
  255 are clipping: the signal ran off the ends of the 8-bit range, the dongle
  is overloaded, and pulses lose their shape.
- The strongest and the weakest message decoded, sample by sample: the
  preamble (pulses in samples 0, 2, 7 and 9, CLAUDE.md) and the first bits,
  each a pair of samples, high in the first for a 1 and in the second for a 0.
  A strong message stands far above the noise; a weak one shows why some fail.

The plot holds signal levels only, nothing about where the receiver is.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsb.demod import FULL_SCALE, Demodulated, magnitude  # noqa: E402
from adsb.demod_fast import demodulate_chunks  # noqa: E402
from adsb.io import SAMPLE_RATE_HZ, chunked, from_uint8_iq  # noqa: E402
from adsb.message import KnownAddresses  # noqa: E402

PREAMBLE_HIGH = (0, 2, 7, 9)
SHOWN_BITS = 12  # after the 16 preamble samples
# Reference palette (light), as docs/m4_synthetic.py: categorical slots 1 and 2, ink tokens.
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9"
SERIES, ACCENT = "#2a78d6", "#eb6834"


def load(path: Path, seconds: float) -> np.ndarray:
    """The first `seconds` of a recording, as bytes."""
    return np.fromfile(path, dtype=np.uint8, count=2 * round(seconds * SAMPLE_RATE_HZ))


def strongest_and_weakest(raw: np.ndarray) -> tuple[Demodulated | None, Demodulated | None]:
    """Of the messages found on the original stream (not the half-sample one, so
    the plot's sample positions are the recording's), the strongest and weakest."""
    samples = from_uint8_iq(raw[: raw.size - raw.size % 2])
    found = [d for d in demodulate_chunks(chunked([samples]), KnownAddresses()) if not d.phase]
    if not found:
        return None, None
    return max(found, key=lambda d: d.rssi_dbfs), min(found, key=lambda d: d.rssi_dbfs)


def plot(path: Path, out: Path, seconds: float) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = load(path, seconds)
    strong, weak = strongest_and_weakest(raw)
    mag = magnitude(from_uint8_iq(raw[: raw.size - raw.size % 2]))

    fig = plt.figure(figsize=(9.0, 7.0), dpi=150, facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.1), hspace=0.55, wspace=0.25)
    ax = fig.add_subplot(grid[0, :], facecolor=SURFACE)
    counts = np.bincount(raw, minlength=256)
    ax.bar(np.arange(256), counts, width=1.0, color=SERIES, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlim(-2, 257)
    clipped = int(counts[0] + counts[255])
    ax.set_title(
        f"Raw I and Q bytes: {clipped / raw.size:.3%} at the ends (0 or 255, clipped)",
        color=INK,
        fontsize=10,
        loc="left",
    )
    ax.set_xlabel("byte value (the converter's middle is 127.5)", color=MUTED, fontsize=8)
    ax.set_ylabel("count", color=MUTED, fontsize=8)
    _style(ax)

    for column, (d, name) in enumerate(((strong, "Strongest"), (weak, "Weakest"))):
        ax = fig.add_subplot(grid[1, column], facecolor=SURFACE)
        _style(ax)
        if d is None:
            ax.set_title(f"{name}: no messages decoded", color=INK, fontsize=10, loc="left")
            continue
        _message(ax, mag, d, name)

    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(
                color=ACCENT,
                label="where a pulse belongs: a preamble slot, or the bit's half that carries it",
            ),
            Patch(color=SERIES, label="every other sample"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.06, -0.04),
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
    )
    fig.suptitle(f"{path.name}, first {raw.size / 2 / SAMPLE_RATE_HZ:.1f} s", color=INK, x=0.06,
                 ha="left", fontsize=12)  # fmt: skip
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return {
        "clipped_fraction": clipped / raw.size,
        "strongest_dbfs": strong.rssi_dbfs if strong else None,
        "weakest_dbfs": weak.rssi_dbfs if weak else None,
    }


def _message(ax, mag: np.ndarray, d: Demodulated, name: str) -> None:
    span = 16 + 2 * SHOWN_BITS
    values = mag[d.sample : d.sample + span] / FULL_SCALE  # as a fraction of full scale
    x = np.arange(values.size)
    high = set(PREAMBLE_HIGH)
    for k in range(SHOWN_BITS):  # where each bit's pulse should be: first sample for a 1
        bit = (d.message.raw >> (d.message.nbits - 1 - k)) & 1
        high.add(16 + 2 * k + (0 if bit else 1))
    colours = [ACCENT if i in high else SERIES for i in x]
    ax.bar(x, values, width=0.8, color=colours, linewidth=0)
    for k in range(SHOWN_BITS + 1):
        ax.axvline(16 + 2 * k - 0.5, color=GRID, linewidth=0.6, zorder=0)
    for k in range(SHOWN_BITS):
        bit = (d.message.raw >> (d.message.nbits - 1 - k)) & 1
        ax.text(16 + 2 * k + 0.5, 1.02, str(bit), transform=ax.get_xaxis_transform(),
                ha="center", color=MUTED, fontsize=7)  # fmt: skip
    ax.set_xlim(-1, span)
    ax.set_title(
        f"{name}: DF{d.message.df} {d.message.icao:06X}, {d.rssi_dbfs:.1f} dBFS",
        color=INK,
        fontsize=10,
        loc="left",
        pad=14,
    )
    ax.set_xlabel(
        f"sample (0.5 us): preamble 0-15, then the first {SHOWN_BITS} bits", color=MUTED, fontsize=8
    )
    ax.set_ylabel("magnitude / full scale", color=MUTED, fontsize=8)


def _style(ax) -> None:
    ax.tick_params(colors=MUTED, labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ifile", type=Path, required=True, help="a 2 MS/s RTL-SDR recording")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("signal_plot.png"))
    parser.add_argument("--seconds", type=float, default=5.0, help="how much to read (default 5)")
    args = parser.parse_args()
    summary = plot(args.ifile, args.out, args.seconds)
    print(f"wrote {args.out}: {summary}")


if __name__ == "__main__":
    main()
