"""M8's live criterion: an hour from a real RTL-SDR, steady and without a crash.

Run from the repository root, with the dongle plugged in and its antenna up:

    python docs/m8_live.py                        # an hour, read straight from the dongle
    python docs/m8_live.py --minutes 5            # a quick look first
    python docs/m8_live.py --gain 40.2 --ppm -3   # passed on to `run`
    python docs/m8_live.py --pipe                 # rtl_sdr piped into `run --stdin` instead

It starts `python -m adsb run --rtlsdr --json public/data` (so `python -m adsb
serve` can show the map meanwhile), or with --pipe, rtl_sdr (from PATH) piped
into `run --stdin`; this script does the piping, so it works from any shell. It
records the status line `run` prints for each minute of signal, and any
warning, stops it once the time is up, and writes docs/m8_live.md.

The verdict, as agreed for M8:
- no crash: `run` is still running when the time is up, with no traceback;
- every minute reported, with messages in each;
- a steady rate: no minute below a quarter of the hour's median. Traffic varies
  with the time of day, so the floor is low; a dongle or decoder fault shows up
  as a cliff, not a dip.

The report holds counts and the time of day only, never positions or the
receiver's location, so it can go in git.
"""

import argparse
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(__file__).resolve().parent / "m8_live.md"
STEADY_FLOOR = 0.25  # of the median minute
MARGIN_S = 15.0  # past the last minute, for its status line to arrive
# run's status line for each minute of signal (adsb/output.py, LiveMonitor).
STATUS = re.compile(
    r"adsb run: (?P<clock>\d\d:\d\d:\d\d) (?P<messages>\d+) messages in the last \d+ s,"
    r" (?P<aircraft>\d+) aircraft \((?P<placed>\d+) with a position\),"
    r" (?P<behind>[-\d.]+) s behind(?:, (?P<memory>\d+) MB in use)?"
    r"(?:, (?P<dropped>\d+) blocks dropped)?"
)


@dataclass(frozen=True)
class Minute:
    clock: str
    messages: int
    aircraft: int
    placed: int
    behind_s: float
    memory_mb: int | None
    dropped_blocks: int | None


def parse_status(line: str) -> Minute | None:
    if not (m := STATUS.search(line)):
        return None
    return Minute(
        m["clock"],
        int(m["messages"]),
        int(m["aircraft"]),
        int(m["placed"]),
        float(m["behind"]),
        int(m["memory"]) if m["memory"] else None,
        int(m["dropped"]) if m["dropped"] else None,
    )


def verdict(minutes: list[Minute], *, wanted: int, survived: bool) -> list[str]:
    """What fails M8's criterion; nothing if it passes."""
    problems = []
    if not survived:
        problems.append("`run` stopped before the time was up, or printed a traceback")
    if len(minutes) < wanted:
        problems.append(f"only {len(minutes)} of {wanted} minutes reported")
    if silent := [i for i, m in enumerate(minutes, 1) if m.messages == 0]:
        problems.append(f"no messages in minute {', '.join(map(str, silent))}")
    if minutes:
        median = statistics.median(m.messages for m in minutes)
        low = [i for i, m in enumerate(minutes, 1) if 0 < m.messages < STEADY_FLOOR * median]
        if low:
            problems.append(
                f"minute {', '.join(map(str, low))} below a quarter of the median"
                f" ({median:,.0f} messages)"
            )
    return problems


def report(
    minutes: list[Minute], problems: list[str], *, command: str, wanted: int, stderr: list[str]
) -> str:
    counts = [m.messages for m in minutes]
    dropped = sum(m.dropped_blocks or 0 for m in minutes)
    lines = [
        "# M8 live: an hour from the RTL-SDR",
        "",
        f"Made by `python docs/m8_live.py` on {datetime.now():%Y-%m-%d}: `{command}` for"
        f" {wanted} minutes.",
        "",
        "**Verdict: " + ("passed.**" if not problems else "not passed.**"),
    ]
    lines += [f"- {p}" for p in problems]
    if counts:
        lines += [
            "",
            f"- Messages per minute: {min(counts):,} to {max(counts):,},"
            f" median {statistics.median(counts):,.0f}.",
            f"- Most behind: {max(m.behind_s for m in minutes):.1f} s. Blocks dropped: {dropped}.",
        ]
    warnings = [line for line in stderr if "warning" in line]
    lines += ["", f"Warnings: {len(warnings)}."] + [f"- `{w}`" for w in warnings[:10]]
    lines += [
        "",
        "| Minute | Clock | Messages | Aircraft | With a position | Behind (s) | Memory (MB)"
        " | Dropped |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, m in enumerate(minutes, 1):
        memory = "-" if m.memory_mb is None else str(m.memory_mb)
        drops = "-" if m.dropped_blocks is None else str(m.dropped_blocks)
        lines.append(
            f"| {i} | {m.clock} | {m.messages:,} | {m.aircraft} | {m.placed}"
            f" | {m.behind_s:.1f} | {memory} | {drops} |"
        )
    lines += ["", "The decoder's last words:", "", "```", *stderr[-3:], "```", ""]
    return "\n".join(lines)


def stop(process: subprocess.Popen) -> None:
    """Ctrl+C where there is one to send; on Windows, terminate (the dongle is
    released when the process ends either way)."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        process.terminate()
    else:
        process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=int, default=60, help="minutes to run (default 60)")
    parser.add_argument("--gain", default="max", help='dB, "max" (default) or "auto"')
    parser.add_argument("--ppm", type=int, default=0, help="the dongle's frequency error")
    parser.add_argument("--device-index", type=int, default=0, help="which dongle")
    parser.add_argument("--pipe", action="store_true", help="rtl_sdr | run --stdin instead")
    args = parser.parse_args()

    run = [sys.executable, "-m", "adsb", "run", "--json", "public/data"]
    feeder = None
    if args.pipe:
        rtl = ["rtl_sdr", "-f", "1090000000", "-s", "2000000", "-d", str(args.device_index)]
        rtl += ["-p", str(args.ppm)] + ([] if args.gain in ("max", "auto") else ["-g", args.gain])
        try:
            feeder = subprocess.Popen(
                rtl, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
        except FileNotFoundError:
            sys.exit("rtl_sdr isn't on PATH (it comes with the RTL-SDR driver tools)")
        run.append("--stdin")
        command = " ".join(rtl + ["-", "|"] + run[1:])
    else:
        run += ["--rtlsdr", "--gain", args.gain, "--ppm", str(args.ppm)]
        run += ["--device-index", str(args.device_index)]
        command = " ".join(["python"] + run[1:])
    decoder = subprocess.Popen(
        run,
        cwd=ROOT,
        stdin=feeder.stdout if feeder else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if feeder:
        feeder.stdout.close()  # the decoder holds it now

    minutes: list[Minute] = []
    stderr: list[str] = []

    def read() -> None:
        for raw in decoder.stderr:
            line = raw.rstrip()
            stderr.append(line)
            if minute := parse_status(line):
                minutes.append(minute)
            print(line, flush=True)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    print(f"running `{command}` for {args.minutes} minutes; Ctrl+C to stop early", flush=True)
    deadline = time.monotonic() + 60 * args.minutes + MARGIN_S
    try:
        while time.monotonic() < deadline and decoder.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        print("stopped early", flush=True)
    survived = decoder.poll() is None
    stop(decoder)
    if feeder:
        stop(feeder)
    reader.join(timeout=10)
    survived = survived and not any(line.startswith("Traceback") for line in stderr)

    problems = verdict(minutes, wanted=args.minutes, survived=survived)
    text = report(minutes, problems, command=command, wanted=args.minutes, stderr=stderr)
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {REPORT}: " + ("passed" if not problems else "; ".join(problems)))


if __name__ == "__main__":
    main()
