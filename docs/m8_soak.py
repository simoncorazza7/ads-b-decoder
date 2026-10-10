"""M8 soak test without hardware: an hour of signal through `run --stdin`.

Run from the repository root:

    python docs/m8_soak.py                 # 60 minutes of signal (~10 min on mains power)
    python docs/m8_soak.py --minutes 5     # a quick look

It pipes data/bench60.bin (made by `python docs/m6_benchmark.py`) into
`python -m adsb run --stdin` again and again, as fast as the decoder takes it,
exactly as rtl_sdr would pipe samples in. `run` prints a status line for each
minute of signal; this script records those, and the decoder process's private
memory at each one, then writes docs/m8_soak.md.

What it shows: whether the message rate stays steady and memory stays flat over
an hour of input (no slow leak, no slowdown, no crash). The live criterion still
needs a real receiver for an hour, which this can't stand in for: the wall
clock, USB and rtl_sdr itself. Because the same minute repeats, aircraft jump
back each time it starts again; the tracker rejects those jumps and starts the
tracks afresh, which is part of what gets exercised.
"""

import argparse
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "data" / "bench60.bin"
REPORT = Path(__file__).resolve().parent / "m8_soak.md"
TEST_RECEIVER = "52.0,4.5"  # bench60.bin's public test location
BLOCK_BYTES = 1 << 22
# run's status line for each minute of signal (adsb/output.py, LiveMonitor), which
# includes the decoder's own memory use where it can measure it.
STATUS = re.compile(
    r"(?P<messages>\d+) messages in the last \d+ s, (?P<aircraft>\d+) aircraft"
    r" \((?P<placed>\d+) with a position\), [-\d.]+ s behind(?:, (?P<memory>\d+) MB in use)?"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=int, default=60, help="minutes of signal (default 60)")
    args = parser.parse_args()
    if not RECORDING.is_file():
        sys.exit(f"{RECORDING} is missing; make it with `python docs/m6_benchmark.py`")

    minutes: list[dict] = []
    stderr_lines: list[str] = []
    with tempfile.TemporaryDirectory() as out:
        command = [sys.executable, "-m", "adsb", "run", "--stdin", "--json", out]
        command += ["--receiver", TEST_RECEIVER]
        decoder = subprocess.Popen(
            command,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        def read_status() -> None:
            for raw in decoder.stderr:
                line = raw.decode(errors="replace").rstrip()
                stderr_lines.append(line)
                if match := STATUS.search(line):
                    memory = float(match["memory"]) if match["memory"] else None
                    minutes.append(
                        {
                            "messages": int(match["messages"]),
                            "aircraft": int(match["aircraft"]),
                            "placed": int(match["placed"]),
                            "memory_mb": memory,
                        }
                    )
                    print(f"minute {len(minutes):3d}: {line}  [{memory or 0:.0f} MB]", flush=True)

        reader = threading.Thread(target=read_status, daemon=True)
        reader.start()
        started = time.perf_counter()
        try:
            with RECORDING.open("rb") as f:
                for _ in range(args.minutes):
                    f.seek(0)
                    while block := f.read(BLOCK_BYTES):
                        decoder.stdin.write(block)
            decoder.stdin.close()
        except BrokenPipeError:
            print("the decoder stopped reading", file=sys.stderr)
        exit_code = decoder.wait()
        reader.join(timeout=10)
        elapsed = time.perf_counter() - started

    counts = [m["messages"] for m in minutes]
    memory = [m["memory_mb"] for m in minutes if m["memory_mb"] is not None]
    signal_s = 60.0 * args.minutes
    lines = [
        "# M8 soak test: an hour of signal through `run --stdin`",
        "",
        f"Made by `python docs/m8_soak.py --minutes {args.minutes}`: data/bench60.bin "
        f"(60 s, 20 aircraft) piped {args.minutes} times into `python -m adsb run --stdin`, "
        "as fast as it would take it.",
        "",
        f"- **Exit code {exit_code}**, after {signal_s / 60:.0f} minutes of signal in "
        f"{elapsed / 60:.1f} minutes ({signal_s / elapsed:.1f}x real time).",
        f"- **Messages per minute:** {min(counts, default=0):,} to {max(counts, default=0):,}"
        f" over {len(counts)} status lines.",
    ]
    if memory:
        lines.append(
            f"- **Private memory:** {memory[0]:.0f} MB at the first minute, "
            f"{max(memory):.0f} MB at most, {memory[-1]:.0f} MB at the last."
        )
    lines += [
        "",
        "The status lines say decoding is a negative number of seconds behind: the",
        "samples arrive faster than real time here, so stream time runs ahead of the",
        "wall clock. Live, it should stay near zero.",
        "",
        "| Minute | Messages | Aircraft | With a position | Memory (MB) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i, m in enumerate(minutes, 1):
        memory_text = f"{m['memory_mb']:.0f}" if m["memory_mb"] is not None else "-"
        lines.append(
            f"| {i} | {m['messages']:,} | {m['aircraft']} | {m['placed']} | {memory_text} |"
        )
    lines += ["", "The decoder's last words:", "", "```", *stderr_lines[-3:], "```", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
