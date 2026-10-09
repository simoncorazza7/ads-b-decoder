"""M4 evidence on synthetic signals: the 20 dB criterion and decode rate vs SNR.

Run from the repository root (takes a while; the M4 demodulator is the plain
Python reference that M6 will speed up):

    python docs/m4_synthetic.py
    python docs/m4_synthetic.py --plot-only    # redraw the chart from the CSV

Writes, next to this script:
    m4_synthetic.md           the numbers
    decode_rate_vs_snr.csv    the sweep, as a table
    decode_rate_vs_snr.png    the sweep, as a chart

SNR is as defined in adsb/synth.py: pulse amplitude before the receiver filter,
squared, over the complex noise power per 2 MS/s sample.
"""

import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsb.demod import Demodulated, demodulate_chunks  # noqa: E402
from adsb.io import chunked  # noqa: E402
from adsb.message import KnownAddresses  # noqa: E402
from adsb.scenario import TruthRecord, from_messages, random_aircraft, schedule  # noqa: E402
from adsb.synth import HI_RATE_HZ, Transmission, amplitude_for_snr, render  # noqa: E402

OUT = Path(__file__).resolve().parent
NOISE_RMS = 5.0
MAX_FREQ_OFFSET_HZ = 100e3
TEST_RECEIVER = (52.0, 4.5)  # a public test location, not anyone's receiver
SWEEP_SNRS_DB = list(range(0, 26))
SWEEP_MESSAGES = 500
CRITERION_MESSAGES = 2000
SCENARIO_AIRCRAFT, SCENARIO_S = 20, 10.0


def message_pool(seed: int = 3) -> list[tuple[int, int]]:
    """Realistic messages: DF17 identification, position and velocity, and DF11."""
    rng = np.random.default_rng(seed)
    fleet = random_aircraft(30, TEST_RECEIVER, 30.0, rng=rng)
    return [(tx.msg, tx.nbits) for tx, _ in schedule(fleet, 30.0, amplitude=1.0, rng=rng)]


def decode(
    plan: Sequence[tuple[Transmission, TruthRecord]], rng: np.random.Generator
) -> list[bool]:
    """Render the plan with noise, demodulate it, and say which messages came back intact."""
    n = round((plan[-1][0].start_hi / HI_RATE_HZ + 1e-3) * 2e6)
    samples = np.concatenate(list(render([tx for tx, _ in plan], n, noise_rms=NOISE_RMS, rng=rng)))
    found: list[Demodulated] = list(demodulate_chunks(chunked([samples]), KnownAddresses()))
    by_message: dict[tuple[int, int], list[float]] = {}
    for d in found:
        by_message.setdefault((d.message.raw, d.message.nbits), []).append(d.sample + d.phase)
    return [
        any(
            abs(t - (truth.sample + truth.offset_samples)) <= 0.5
            for t in by_message.get((tx.msg, tx.nbits), [])
        )
        for tx, truth in plan
    ]


def given_messages(snr_db: float, count: int, seed: int) -> tuple[list[bool], list[float]]:
    """`count` pool messages 1 ms apart with random timing, phase and frequency offset."""
    rng = np.random.default_rng(seed)
    pool = message_pool()
    messages = [pool[i] for i in rng.choice(len(pool), count)]
    plan = from_messages(
        messages,
        gap_s=1e-3,
        overlap=0.0,
        amplitude=amplitude_for_snr(snr_db, NOISE_RMS),
        max_freq_offset_hz=MAX_FREQ_OFFSET_HZ,
        rng=rng,
    )
    return decode(plan, rng), [abs(truth.offset_samples) for _, truth in plan]


def overlapping(plan: Sequence[tuple[Transmission, TruthRecord]]) -> list[bool]:
    """Which messages overlap another in time."""
    spans = [
        (tx.start_hi / HI_RATE_HZ, tx.start_hi / HI_RATE_HZ + (8 + tx.nbits) * 1e-6)
        for tx, _ in plan
    ]
    hit = [False] * len(spans)
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    for a, b in zip(order, order[1:], strict=False):
        if spans[b][0] < spans[a][1]:
            hit[a] = hit[b] = True
    return hit


def scenario(snr_db: float, seed: int) -> tuple[list[bool], list[bool]]:
    rng = np.random.default_rng(seed)
    fleet = random_aircraft(SCENARIO_AIRCRAFT, TEST_RECEIVER, SCENARIO_S, rng=rng)
    plan = schedule(fleet, SCENARIO_S, amplitude=amplitude_for_snr(snr_db, NOISE_RMS), rng=rng)
    return decode(plan, rng), overlapping(plan)


def rate(flags: Sequence[bool]) -> float:
    return 100 * sum(flags) / len(flags) if flags else float("nan")


def plot(rows: list[tuple[int, float, float, float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference palette (light): categorical slots 1-3 in order, chrome and ink tokens.
    surface, ink, ink2, muted, grid, axis = (
        "#fcfcfb",
        "#0b0b0b",
        "#52514e",
        "#898781",
        "#e1e0d9",
        "#c3c2b7",
    )
    series = [
        ("All messages", 1, "#2a78d6", "o"),
        ("Aligned (within 0.25 samples)", 2, "#eb6834", "s"),
        ("Half-sample off (0.25-0.5)", 3, "#1baf7a", "^"),
    ]
    snr = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    for label, col, colour, marker in series:
        values = [r[col] for r in rows]
        ax.plot(
            snr,
            values,
            color=colour,
            linewidth=2,
            marker=marker,
            markersize=5.5,
            markeredgecolor=surface,
            markeredgewidth=1,
            label=label,
            zorder=3,
        )
    ax.axhline(99, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax.axvline(20, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    # The criterion note sits in the empty space right of the 20 dB line.
    ax.text(20.4, 90, "M4 criterion:\n99% at 20 dB", fontsize=8, color=ink2, va="top")
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 102)
    ax.set_xlabel("SNR (dB)", color=ink2)
    ax.set_ylabel("Messages decoded (%)", color=ink2)
    fig.text(0.07, 0.955, "Decode rate vs SNR, synthetic 2 MS/s signals", color=ink, fontsize=11)
    fig.text(
        0.07,
        0.915,
        f"{SWEEP_MESSAGES} messages per level; random timing, phase and ±100 kHz offsets",
        color=muted,
        fontsize=8,
    )
    ax.grid(True, color=grid, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.tick_params(colors=muted, labelsize=8)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0.01, 0.93), fontsize=8, frameon=False, labelcolor=ink2
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


def read_sweep(path: Path) -> list[tuple[int, float, float, float]]:
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    return [
        (int(a), float(b), float(c), float(d)) for a, b, c, d in (ln.split(",") for ln in lines)
    ]


def main() -> None:
    if "--plot-only" in sys.argv:  # redraw from the CSV without measuring again
        plot(read_sweep(OUT / "decode_rate_vs_snr.csv"), OUT / "decode_rate_vs_snr.png")
        return
    started = time.monotonic()
    report = ["# M4 on synthetic signals", ""]

    ok, _ = given_messages(20.0, CRITERION_MESSAGES, seed=1)
    print(f"given messages at 20 dB: {rate(ok):.2f}%", flush=True)
    sc_ok, sc_overlap = scenario(20.0, seed=2)
    clear = [o for o, x in zip(sc_ok, sc_overlap, strict=True) if not x]
    crossed = [o for o, x in zip(sc_ok, sc_overlap, strict=True) if x]
    print(f"scenario: clear {rate(clear):.2f}%, overlapping {rate(crossed):.1f}%", flush=True)
    criterion_rows = [
        (f"{CRITERION_MESSAGES} given messages, random timing, phase, +-100 kHz", ok, ".2f"),
        (
            f"{SCENARIO_AIRCRAFT}-aircraft scenario, {SCENARIO_S:.0f} s, non-overlapping",
            clear,
            ".2f",
        ),
        ("same scenario, overlapping another message (reported only)", crossed, ".1f"),
    ]
    report += [
        "## Criterion: at least 99% at 20 dB, on messages that don't overlap",
        "",
        "| Test | Messages | Decoded |",
        "|---|---|---|",
        *[
            f"| {name} | {len(flags)} | {rate(flags):{fmt}}% |"
            for name, flags, fmt in criterion_rows
        ],
        "",
    ]

    rows = []
    for snr_db in SWEEP_SNRS_DB:
        flags, offsets = given_messages(float(snr_db), SWEEP_MESSAGES, seed=100 + snr_db)
        aligned = [f for f, o in zip(flags, offsets, strict=True) if o <= 0.25]
        half = [f for f, o in zip(flags, offsets, strict=True) if o > 0.25]
        rows.append((snr_db, rate(flags), rate(aligned), rate(half)))
        _, everything, near, far = rows[-1]
        print(
            f"{snr_db:2d} dB: {everything:5.1f}% (aligned {near:5.1f}%, half-off {far:5.1f}%)",
            flush=True,
        )

    with (OUT / "decode_rate_vs_snr.csv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("snr_db,all_pct,aligned_pct,half_sample_off_pct\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.1f},{r[2]:.1f},{r[3]:.1f}\n")
    plot(rows, OUT / "decode_rate_vs_snr.png")

    report += [
        "## Decode rate vs SNR",
        "",
        "![Decode rate vs SNR](decode_rate_vs_snr.png)",
        "",
        "| SNR (dB) | All | Aligned (<= 0.25 samples) | Half-sample off (> 0.25) |",
        "|---|---|---|---|",
        *[f"| {r[0]} | {r[1]:.1f}% | {r[2]:.1f}% | {r[3]:.1f}% |" for r in rows],
        "",
        f"Generated by `python docs/m4_synthetic.py` in {time.monotonic() - started:.0f} s.",
        "",
    ]
    (OUT / "m4_synthetic.md").write_text("\n".join(report), encoding="utf-8", newline="\n")
    print("wrote docs/m4_synthetic.md, decode_rate_vs_snr.csv, decode_rate_vs_snr.png")


if __name__ == "__main__":
    main()
