r"""M3 and M4 evidence against antirez's dump1090, the demodulation referee.

Run from the repository root, in two steps:

    python docs/dump1090_evidence.py     # 1. writes data/m3_clean.bin, says what to run

    # 2. in WSL or on Linux, from the repository root, with ./dump1090 built:
    ( cat data/modes1.bin; head -c 1048576 /dev/zero | tr '\0' '\177' ) |
        ./dump1090 --ifile - --raw > tests/golden/modes1_dump1090.txt
    ( cat data/m3_clean.bin; head -c 1048576 /dev/zero | tr '\0' '\177' ) |
        ./dump1090 --ifile - --raw > data/m3_clean.dump1090.txt

    python docs/dump1090_evidence.py     # 3. compares, writes docs/dump1090_evidence.md

The files go to dump1090 on standard input, followed by 1 MiB of byte 127 (no
signal), because with --ifile it skips a file's last partial 256 KiB buffer
(tests/golden/README.md explains). That skip once cost modes1.bin 67 of its 284
messages and m3_clean.bin 14 of dump1090's 831.

M4: we must recover at least 95% of the golden list (dump1090's messages from
modes1.bin), with each miss investigated here.
M3: dump1090 must decode a clean, high-SNR file from our synthesiser.

The clean file is 1,000 messages from a 20-aircraft scenario (DF17 position,
velocity and identification, and DF11), 1 ms apart with no overlaps, at 30 dB.
That SNR comes from low noise (RMS 1.5 counts), not loud pulses: at the default
noise of 5 counts, 30 dB would need pulses beyond the 8-bit full scale, and
clipped pulses are not clean (`synth` warns about this).
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pyModeS import util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adsb.demod import demodulate_chunks as reference_demodulate  # noqa: E402
from adsb.demod_fast import demodulate_chunks as fast_demodulate  # noqa: E402
from adsb.io import SAMPLE_RATE_HZ, read_chunks, write_iq_file  # noqa: E402
from adsb.message import KnownAddresses, to_hex  # noqa: E402
from adsb.scenario import (  # noqa: E402
    from_messages,
    random_aircraft,
    read_truth,
    schedule,
    write_truth,
)
from adsb.synth import HI_RATE_HZ, amplitude_for_snr, render  # noqa: E402
from tests.golden_compare import Comparison, compare, read_avr  # noqa: E402

DUMP1090 = "antirez/dump1090 at commit efe64db (2026-02-15), built under WSL (Ubuntu)"
MODES1 = ROOT / "data" / "modes1.bin"
GOLDEN = ROOT / "tests" / "golden" / "modes1_dump1090.txt"
CLEAN = ROOT / "data" / "m3_clean.bin"
CLEAN_DUMP1090 = ROOT / "data" / "m3_clean.dump1090.txt"
REPORT = Path(__file__).resolve().parent / "dump1090_evidence.md"

TEST_RECEIVER = (52.0, 4.5)  # a public test location
CLEAN_MESSAGES, CLEAN_SNR_DB, CLEAN_NOISE_RMS, CLEAN_GAP_S, SEED = 1000, 30.0, 1.5, 1e-3, 3


def make_clean_file() -> None:
    rng = np.random.default_rng(SEED)
    fleet = random_aircraft(20, TEST_RECEIVER, 60.0, rng=rng)
    pool = schedule(fleet, 60.0, amplitude=1.0, rng=rng)[:CLEAN_MESSAGES]
    plan = from_messages(
        [(tx.msg, tx.nbits) for tx, _ in pool],
        gap_s=CLEAN_GAP_S,
        overlap=0.0,
        amplitude=amplitude_for_snr(CLEAN_SNR_DB, CLEAN_NOISE_RMS),
        max_freq_offset_hz=100e3,
        rng=rng,
    )
    duration_s = plan[-1][0].start_hi / HI_RATE_HZ + CLEAN_GAP_S
    samples = np.concatenate(
        list(
            render(
                [tx for tx, _ in plan],
                round(duration_s * SAMPLE_RATE_HZ),
                noise_rms=CLEAN_NOISE_RMS,
                rng=rng,
            )
        )
    )
    re, im = samples.real, samples.imag
    clipped = int(np.count_nonzero((re < -128) | (re >= 128) | (im < -128) | (im >= 128)))
    assert clipped == 0, f"{clipped} samples clipped: not a clean file"
    write_iq_file(CLEAN, [samples])
    write_truth(CLEAN.with_suffix(".truth.jsonl"), [truth for _, truth in plan])
    print(f"wrote {CLEAN} ({len(plan)} messages, {CLEAN_SNR_DB:.0f} dB, nothing clipped)")


def hexes(demodulate, path: Path) -> list[tuple[str, object]]:
    found = demodulate(read_chunks(path), KnownAddresses())
    return [(to_hex(d.message.raw, d.message.nbits), d) for d in found]


def df_of(h: str) -> int:
    return int(h[:2], 16) >> 3


def golden_section() -> tuple[list[str], float]:
    golden = read_avr(GOLDEN)
    ours = hexes(reference_demodulate, MODES1)
    c = compare(golden, [h for h, _ in ours])

    # Describe each extra message: one of our outputs per extra copy.
    golden_set, pending, rows = set(golden), Counter(c.extra), Counter()
    for h, d in ours:
        if pending[h]:
            pending[h] -= 1
            rows[
                (
                    f"DF{d.message.df}",
                    "single-bit corrected" if d.message.corrected_bit is not None else "clean",
                    "another copy of a golden message"
                    if h in golden_set
                    else "not in the golden list",
                    "half-sample stream" if d.phase else "original stream",
                )
            ] += 1
    extra_df17_bad_crc = sum(1 for h in c.extra if df_of(h) in (17, 18) and util.crc(h) != 0)
    aircraft = {d.message.icao for _, d in ours}
    lines = [
        "## M4: the golden list from modes1.bin",
        "",
        f"`tests/golden/modes1_dump1090.txt` holds dump1090's {c.total} messages; our",
        f"reference demodulator outputs {len(ours)} from the same file.",
        "",
        f"- **Recovered: {c.recovered} of {c.total} ({c.recovered_fraction:.1%}).** "
        f"Criterion: at least 95%.",
        f"- **Missed: {len(c.missed)}.**" + (" Nothing to investigate." if not c.missed else ""),
    ]
    lines += [f"  - `{h}`" for h in c.missed]
    lines += [
        f"- **Extra: {len(c.extra)}** messages that dump1090 does not output. All pass our",
        f"  CRC policy; {extra_df17_bad_crc} extra DF17/18 have a nonzero remainder in",
        f"  pyModeS; our output names {len(aircraft)} aircraft in all. They are messages",
        "  dump1090's simpler demodulator loses:",
        "  ones half a sample off (which it only partly recovers), and ones whose plain",
        "  slicing fails but our phase fit and coherent retries recover.",
        "",
        "| Count | DF | CRC | Golden list | Found on |",
        "|---:|---|---|---|---|",
    ]
    by_df = sorted(rows.items(), key=lambda row: (int(row[0][0][2:]), row[0][1:]))
    lines += [f"| {n} | {' | '.join(k)} |" for k, n in by_df]
    lines += [
        "",
        "Golden messages by DF: "
        + ", ".join(f"DF{df} {n}" for df, n in sorted(Counter(map(df_of, golden)).items()))
        + ". Ours: "
        + ", ".join(f"DF{df} {n}" for df, n in sorted(Counter(df_of(h) for h, _ in ours).items()))
        + ".",
        "",
    ]
    return lines, c.total / len(ours)


def table_row(name: str, c: Comparison) -> str:
    return f"| {name} | {c.recovered} ({c.recovered_fraction:.1%}) | {len(c.extra)} |"


def clean_section(modes1_ratio: float) -> list[str]:
    truth = read_truth(CLEAN.with_suffix(".truth.jsonl"))
    sent = [r.hex for r in truth]
    theirs = compare(sent, read_avr(CLEAN_DUMP1090))
    ours = compare(sent, [h for h, _ in hexes(fast_demodulate, CLEAN)])
    offset = {}
    for r in truth:
        offset.setdefault(r.hex, []).append(abs(r.offset_samples))
    # A missed copy of a message sent several times can't be pinned to one offset,
    # so misses are binned only for messages sent once.
    once = {h for h, n in Counter(sent).items() if n == 1}
    missed_bins = Counter(round(offset[h][0], 1) for h in theirs.missed if h in once)
    once_bins = Counter(round(abs(r.offset_samples), 1) for r in truth if r.hex in once)
    half_missed = missed_bins[0.4] + missed_bins[0.5]
    synthetic_ratio = theirs.recovered / ours.recovered
    if abs(synthetic_ratio - modes1_ratio) < 0.05:
        comparison = "about as hard for it as real data"
    elif synthetic_ratio > modes1_ratio:
        comparison = "no harder for it than real data"
    else:
        comparison = "harder for it than real data"
    lines = [
        "## M3: dump1090 on a clean synthetic file",
        "",
        f"`data/m3_clean.bin`: {len(sent)} messages, {CLEAN_SNR_DB:.0f} dB (noise RMS "
        f"{CLEAN_NOISE_RMS} counts), 1 ms apart, no overlaps, nothing clipped, with random",
        "sub-sample timing, carrier phase and frequency offset (up to 100 kHz).",
        "",
        "| Decoder | Decoded | Output not sent |",
        "|---|---:|---:|",
        table_row("dump1090", theirs),
        table_row("ours (fast path)", ours),
        "",
        f"dump1090 decodes the file, and {len(theirs.extra)} of its outputs were never sent:",
        "an independent decoder reads our signal as valid Mode S. It decodes",
        f"{synthetic_ratio:.0%} as many messages as we do here, against",
        f"{modes1_ratio:.0%} on the real recording, so our synthetic signal is",
        f"{comparison}. Of its misses among messages sent once,",
        f"{half_missed} of {sum(missed_bins.values())} are 0.4 to 0.5 samples off, the case its",
        "phase correction only partly handles (binned by |offset| in samples):",
        "",
        "| abs(offset) | " + " | ".join(f"{b:.1f}" for b in sorted(once_bins)) + " |",
        "|---|" + "---:|" * len(once_bins),
        "| sent | " + " | ".join(str(once_bins[b]) for b in sorted(once_bins)) + " |",
        "| dump1090 missed | " + " | ".join(str(missed_bins[b]) for b in sorted(once_bins)) + " |",
        "",
    ]
    if ours.missed or ours.extra:
        lines += [
            f"Ours missed {len(ours.missed)}: "
            + ", ".join(f"`{h}`" for h in ours.missed)
            + (
                f". In their place it output {len(ours.extra)} not sent: "
                + ", ".join(f"`{h}`" for h in ours.extra)
                if ours.extra
                else ""
            )
            + ". Where a DF11 comes out with errors only in its last 7 bits, the",
            "remainder looks like an interrogator ID, and a nonzero IID for a known",
            "address is accepted (as dump1090-fa and readsb do): the ambiguity",
            "CLAUDE.md lists among the expected differences.",
            "",
        ]
    return lines


def main() -> None:
    if not CLEAN.is_file():
        make_clean_file()
    missing = [p for p in (GOLDEN, CLEAN_DUMP1090) if not p.is_file()]
    if missing:
        print("Now run dump1090 (in WSL or on Linux, from the repository root):")
        for name, out in (("modes1", GOLDEN), ("m3_clean", CLEAN_DUMP1090)):
            print(rf"  ( cat data/{name}.bin; head -c 1048576 /dev/zero | tr '\0' '\177' ) |")
            print(f"      ./dump1090 --ifile - --raw > {out.relative_to(ROOT).as_posix()}")
        print("then run this script again (the docstring says why stdin and the silence).")
        return
    golden, modes1_ratio = golden_section()
    lines = [
        "# M3 and M4 evidence: dump1090",
        "",
        f"Referee: {DUMP1090}. Made by `python docs/dump1090_evidence.py`.",
        "",
        "Both files went to dump1090 on standard input, followed by silence: with",
        "`--ifile` it skips a file's last partial 256 KiB buffer (tests/golden/README.md",
        "explains), which once cost modes1.bin 67 of its messages and m3_clean.bin 14.",
        "",
        *golden,
        *clean_section(modes1_ratio),
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
