"""Find the dongle's best gain: `python -m adsb check` at each gain step, then a pick.

Run from the repository root, with the dongle and antenna set up as they will
stay (docs/hardware/README.md, stage H3):

    python docs/gain_sweep.py                              # 11 steps x 20 s x 2 passes: ~8 min
    python docs/gain_sweep.py --seconds 30 --gains 49.6,40.2,29.7
    python docs/gain_sweep.py --ppm 2 --device-index 1     # passed on to check

Traffic changes while the sweep runs, so it sweeps twice, high to low and then
low to high: a steady rise or fall in traffic then weighs on both ends alike.
Each gain's two passes are added together. It writes docs/gain_sweep.md: a row
per gain and the pick.

The pick. More gain helps only while it lifts weak signals out of the noise; past
that it amplifies the noise too, and nearby aircraft or transmitters overload
the dongle, so the message count levels off and then falls. Of the gains where
the dongle isn't overloaded (clipped samples and strong messages both under
check's warning levels, adsb/health.py), the pick is the one that decoded the
most messages; a tie goes to the lower gain. If every gain overloads, the pick
is the one that clips least, and something strong nearby needs a 1090 MHz
filter, or the antenna moving.

The report holds counts only, no positions or the receiver's location.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsb.health import CLIPPED_WARN, STRONG_WARN  # noqa: E402

REPORT = Path(__file__).resolve().parent / "gain_sweep.md"
# The R820T/R828D tuner's steps, from its highest down (dump1090's default is the highest).
GAINS = [49.6, 48.0, 44.5, 42.1, 40.2, 38.6, 36.4, 33.8, 29.7, 25.4, 20.7]


def combine(gain: float, runs: list[dict]) -> dict:
    """One gain's passes (each `check --json`) as one result."""
    seconds = sum(r["seconds"] for r in runs)
    messages = sum(r["messages"] for r in runs)
    strong = sum(r["strong_fraction"] * r["messages"] for r in runs)
    return {
        "gain": gain,
        "seconds": seconds,
        "messages": messages,
        "messages_per_minute": 60 * messages / seconds if seconds else 0.0,
        "aircraft": max(r["aircraft"] for r in runs),
        "noise_floor_dbfs": sum(r["noise_floor_dbfs"] for r in runs) / len(runs),
        "clipped_fraction": max(r["clipped_fraction"] for r in runs),
        "strong_fraction": strong / messages if messages else 0.0,
    }


def overloaded(step: dict) -> bool:
    return step["clipped_fraction"] > CLIPPED_WARN or step["strong_fraction"] > STRONG_WARN


def recommend(steps: list[dict]) -> tuple[float, str]:
    """The gain to use, and why."""
    fine = [s for s in steps if not overloaded(s)]
    if fine:
        best = max(fine, key=lambda s: (s["messages"], -s["gain"]))
        return best["gain"], (
            f"the most messages ({best['messages_per_minute']:,.0f} a minute) without overload"
        )
    best = min(steps, key=lambda s: (s["clipped_fraction"], s["gain"]))
    return best["gain"], (
        "every gain overloads, so the one that clips least; something strong nearby needs a "
        "1090 MHz filter, or the antenna moving"
    )


def report(steps: list[dict], pick: tuple[float, str], *, settings: str) -> str:
    lines = [
        "# Gain sweep",
        "",
        f"Made by `python docs/gain_sweep.py` on {datetime.now():%Y-%m-%d} ({settings}).",
        "",
        f"**Use `--gain {pick[0]}`:** {pick[1]}.",
        "",
        "| Gain (dB) | Messages a minute | Aircraft | Noise floor (dBFS) | Clipped | Strong |"
        " Overloaded |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in sorted(steps, key=lambda s: -s["gain"]):
        lines.append(
            f"| {s['gain']} | {s['messages_per_minute']:,.0f} | {s['aircraft']}"
            f" | {s['noise_floor_dbfs']:.1f} | {s['clipped_fraction']:.3%}"
            f" | {s['strong_fraction']:.1%} | {'yes' if overloaded(s) else ''} |"
        )
    return "\n".join(lines) + "\n"


def run_check(gain: float, seconds: float, extra: list[str]) -> dict:
    command = [sys.executable, "-m", "adsb", "check", "--rtlsdr", "--gain", str(gain)]
    command += ["--seconds", str(seconds), "--json", *extra]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(result.stderr.strip() or f"check failed at gain {gain}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=20.0, help="per gain, per pass")
    parser.add_argument("--gains", type=lambda t: [float(g) for g in t.split(",")], default=GAINS)
    parser.add_argument("--ppm", type=int, default=0)
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()
    extra = ["--ppm", str(args.ppm), "--device-index", str(args.device_index)]

    runs: dict[float, list[dict]] = {g: [] for g in args.gains}
    order = sorted(args.gains, reverse=True)
    for pass_gains in (order, order[::-1]):
        for gain in pass_gains:
            result = run_check(gain, args.seconds, extra)
            runs[gain].append(result)
            print(
                f"gain {gain:5}: {result['messages_per_minute']:7,.0f} messages a minute,"
                f" {result['clipped_fraction']:.3%} clipped, {result['strong_fraction']:.1%}"
                " strong",
                flush=True,
            )
    steps = [combine(g, r) for g, r in runs.items()]
    pick = recommend(steps)
    settings = f"{args.seconds:g} s per gain per pass, ppm {args.ppm}"
    REPORT.write_text(report(steps, pick, settings=settings), encoding="utf-8", newline="\n")
    print(f"use --gain {pick[0]}: {pick[1]} (wrote {REPORT})")


if __name__ == "__main__":
    main()
