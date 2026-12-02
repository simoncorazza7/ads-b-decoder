"""M6 benchmark: demodulator throughput on a 60 s synthetic recording.

Run from the repository root:

    python docs/m6_benchmark.py              # time both demodulators, write docs/m6_benchmark.md
    python docs/m6_benchmark.py --profile    # also print where the fast path spends its time
    python docs/m6_benchmark.py --recording-only   # just make data/bench60.bin (CI does, for tests)

The recording (data/bench60.bin, 240 MB, gitignored) is generated on first use
from a fixed seed: 20 aircraft for 60 s at 15 dB, CLAUDE.md's example settings.
The reference demodulator is timed on its first REFERENCE_SECONDS only, because
on the whole minute it would take the better part of an hour.

The fast path is warmed up first on the recording's first WARM_UP_SECONDS:
that loads Numba's compiled kernels from its cache (or compiles them, the very
first time) and fills the weight tables. Those are one-off costs at start-up,
reported separately; the table shows the steady rate. A laptop on battery may
run at a fraction of its speed, so benchmark on mains power.

M6 is done when the fast path reaches 3x real time: 6 MS/s.
"""

import cProfile
import functools
import io
import os
import platform
import pstats
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsb.demod import demodulate_chunks as reference_demodulate  # noqa: E402
from adsb.io import SAMPLE_RATE_HZ, Chunk, read_chunks  # noqa: E402
from adsb.message import KnownAddresses  # noqa: E402
from adsb.scenario import random_aircraft, schedule, write_truth  # noqa: E402
from adsb.synth import amplitude_for_snr, render  # noqa: E402

RECORDING = ROOT / "data" / "bench60.bin"
TEST_RECEIVER = (52.0, 4.5)  # a public test location
AIRCRAFT, SECONDS, SNR_DB, NOISE_RMS, SEED = 20, 60.0, 15.0, 5.0, 60
REFERENCE_SECONDS = 2.0
WARM_UP_SECONDS = 2.0
TARGET_SAMPLES_PER_S = 3 * SAMPLE_RATE_HZ

Demodulator = Callable[[Iterable[Chunk], KnownAddresses], Iterator]


def ensure_recording() -> None:
    if RECORDING.is_file():
        return
    from adsb.io import write_iq_file

    print(f"generating {RECORDING} (once) ...", flush=True)
    rng = np.random.default_rng(SEED)
    fleet = random_aircraft(AIRCRAFT, TEST_RECEIVER, SECONDS, rng=rng)
    plan = schedule(fleet, SECONDS, amplitude=amplitude_for_snr(SNR_DB, NOISE_RMS), rng=rng)
    n = round(SECONDS * SAMPLE_RATE_HZ)
    write_iq_file(RECORDING, render([tx for tx, _ in plan], n, noise_rms=NOISE_RMS, rng=rng))
    write_truth(RECORDING.with_suffix(".truth.jsonl"), [truth for _, truth in plan])


def limited(chunks: Iterable[Chunk], samples: int) -> Iterator[Chunk]:
    """The chunks owning the first `samples` preamble positions."""
    for chunk in chunks:
        if chunk.start + chunk.first_owned >= samples:
            return
        yield chunk


def timed(demodulate: Demodulator, samples: int) -> tuple[float, int]:
    """(seconds, messages) to demodulate the recording's first `samples` samples."""
    chunks = list(limited(read_chunks(RECORDING), samples))  # read before the clock starts
    started = time.perf_counter()
    messages = sum(1 for _ in demodulate(chunks, KnownAddresses()))
    return time.perf_counter() - started, messages


def main() -> None:
    ensure_recording()
    if "--recording-only" in sys.argv:
        return
    total = RECORDING.stat().st_size // 2
    results = []

    ref_samples = round(REFERENCE_SECONDS * SAMPLE_RATE_HZ)
    ref_s, ref_messages = timed(reference_demodulate, ref_samples)
    results.append(("reference (adsb/demod.py)", ref_samples, ref_s, ref_messages))
    print(f"reference: {ref_samples / ref_s:,.0f} samples/s", flush=True)

    try:
        from adsb.demod_fast import demodulate_chunks as fast_demodulate
    except ImportError:
        fast_demodulate = None
    if fast_demodulate is not None:
        warm_up_s, _ = timed(fast_demodulate, round(WARM_UP_SECONDS * SAMPLE_RATE_HZ))
        print(f"fast: warmed up in {warm_up_s:.1f} s", flush=True)
        for threads in (1, os.cpu_count() or 1):
            fast_s, fast_messages = timed(
                functools.partial(fast_demodulate, threads=threads), total
            )
            name = f"fast (adsb/demod_fast.py), {threads} thread{'s' * (threads > 1)}"
            results.append((name, total, fast_s, fast_messages))
            print(f"{name}: {total / fast_s:,.0f} samples/s", flush=True)
        if "--profile" in sys.argv:
            profile = cProfile.Profile()
            profile.enable()
            timed(fast_demodulate, round(10 * SAMPLE_RATE_HZ))
            profile.disable()
            text = io.StringIO()
            pstats.Stats(profile, stream=text).sort_stats("tottime").print_stats(15)
            print(text.getvalue())

    lines = [
        "# M6 benchmark",
        "",
        f"Recording: data/bench60.bin, {AIRCRAFT} aircraft for {SECONDS:.0f} s at {SNR_DB:.0f} dB "
        f"(seed {SEED}). Machine: {platform.processor() or platform.machine()}, "
        f"Python {platform.python_version()}.",
        "",
        "| Demodulator | Samples timed | Seconds | Samples/s | x real time | Messages |",
        "|---|---|---|---|---|---|",
    ]
    for name, samples, seconds, messages in results:
        rate = samples / seconds
        lines.append(
            f"| {name} | {samples:,} | {seconds:.1f} | {rate:,.0f} | "
            f"{rate / SAMPLE_RATE_HZ:.2f} | {messages:,} |"
        )
    lines += ["", f"Target: {TARGET_SAMPLES_PER_S:,} samples/s (3x real time).", ""]
    if fast_demodulate is not None:
        lines += [
            f"The fast path was first warmed up on the recording's first {WARM_UP_SECONDS:.0f} s "
            f"({warm_up_s:.1f} s: loading compiled kernels and filling weight tables).",
            "",
            "Measured on mains power. On battery the same laptop runs far slower: on",
            "2026-10-09 the reference managed about 35,000 samples/s and the fast path",
            "about 2.8 MS/s.",
            "",
        ]
    (Path(__file__).resolve().parent / "m6_benchmark.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
