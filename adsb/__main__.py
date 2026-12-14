"""Command-line interface: `python -m adsb decode | run | check | record | synth | serve`.

Installed with pip, the same is the `adsb` command (`adsb run ...`); `--version`
gives the version.

Each subcommand gets its flags in the milestone that builds it, so `--help`
never advertises options that do nothing yet.

To watch traffic on the web map, run the two halves side by side:

    python -m adsb serve                                           # one terminal
    python -m adsb run --ifile data/scenario.bin --json public/data --realtime

then open http://127.0.0.1:8080/.

For programs that read BaseStation's SBS-1 stream (Virtual Radar Server, say),
add --sbs-port 30003 to `run` and point them at 127.0.0.1:30003. Programs that
read the Beast binary feed (readsb, tar1090, feeders) take --beast-port 30005.
"""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

import numpy as np

from adsb import __version__, demod, rtlsdr
from adsb.aircraftdb import AircraftDatabase
from adsb.beast import beast_frame
from adsb.config import load_config
from adsb.countries import AddressBlocks
from adsb.coverage import RangeOutline, bearing_deg
from adsb.decode import Payload, decode_message
from adsb.geomag import WorldMagneticModel, decimal_year
from adsb.health import Health, SampleStats, format_health
from adsb.io import SAMPLE_RATE_HZ, Chunk, WallClock, read_chunks, read_stream, write_iq_file
from adsb.message import KnownAddresses, from_hex
from adsb.net import Broadcaster
from adsb.output import (
    History,
    LiveMonitor,
    Pacer,
    aircraft_json,
    avr_line,
    describe,
    legacy_data_json,
    receiver_json,
    render_table,
    sighting_json,
    write_json_atomic,
    write_text_atomic,
)
from adsb.sbs import sbs_line
from adsb.scenario import from_messages, random_aircraft, schedule, write_truth
from adsb.serve import DEFAULT_HOST, DEFAULT_PORT, display_url, make_server
from adsb.sightings import format_summary, read_log, summarize
from adsb.stats import CpuMeter, ReceiverStats, SampleMeter
from adsb.synth import HI_RATE_HZ, amplitude_for_snr, render
from adsb.tracker import METERS_PER_NM, Aircraft, Declination, Fix, Tracker, great_circle_m, replay
from adsb.watch import Watcher, Watchlist, WatchlistError, alert_text

# --- the demodulator ------------------------------------------------------------

Demodulator = Callable[..., Iterator[demod.Demodulated | demod.Progress]]


def _demodulator(args: argparse.Namespace, command: str) -> Demodulator:
    """The fast demodulator (the default), or with --reference the readable one in
    adsb/demod.py. Both give exactly the same messages; the fast one needs Numba."""
    if not args.reference:
        from adsb import demod_fast, demod_kernels

        if demod_kernels.COMPILED:
            return demod_fast.demodulate_chunks
        print(
            f"adsb {command}: Numba is not installed (pip install -e .[fast]), "
            "so using the slower reference demodulator",
            file=sys.stderr,
        )
    return demod.demodulate_chunks


def _add_reference_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--reference",
        action="store_true",
        help="use the reference demodulator (adsb/demod.py): the same messages, far slower",
    )


# --- input ----------------------------------------------------------------------


def _add_input(p: argparse.ArgumentParser) -> None:
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--ifile", type=Path, help="RTL-SDR raw file (uint8 I/Q, 2 MS/s)")
    source.add_argument(
        "--stdin",
        action="store_true",
        help="read the same raw I/Q from standard input, piped from rtl_sdr: "
        "rtl_sdr -f 1090000000 -s 2000000 - | python -m adsb run --stdin",
    )
    source.add_argument(
        "--rtlsdr",
        action="store_true",
        help="read an RTL-SDR dongle directly (needs pip install -e .[sdr] and librtlsdr)",
    )
    _add_dongle_options(p, "RTL-SDR, with --rtlsdr")


def _add_dongle_options(p: argparse.ArgumentParser, title: str) -> None:
    dongle = p.add_argument_group(title)
    dongle.add_argument(
        "--gain",
        type=_gain,
        default="max",
        help='tuner gain in dB, "max" (the default, as dump1090) or "auto"',
    )
    dongle.add_argument(
        "--ppm", type=int, default=0, help="the dongle's frequency error in ppm (default 0)"
    )
    dongle.add_argument(
        "--device-index", type=int, default=0, help="which dongle, if there are several (default 0)"
    )


def _gain(text: str) -> float | str:
    if text in ("max", "auto"):
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'decibels, "max" or "auto", not {text!r}') from None


@dataclass
class _Input:
    """Where the samples come from."""

    chunks: Iterator[Chunk]
    live: bool  # arriving as they are received (stdin or the dongle): wall-clock time
    dropped_blocks: Callable[[], int] | None = None  # the dongle's, when read directly
    gain_db: float | None = None  # the dongle's gain, when set to a number of dB

    def close(self) -> None:
        """Stop reading (for the dongle: cancel its reads and close it)."""
        close = getattr(self.chunks, "close", None)
        if close is not None:
            close()


def _input(args: argparse.Namespace, command: str) -> _Input | None:
    """The input, or None (having said why) when it can't be opened."""
    if args.stdin:
        return _Input(read_stream(sys.stdin.buffer), live=True)
    if args.rtlsdr:
        receiver = _open_receiver(args, command)
        if receiver is None:
            return None
        return _Input(
            receiver.chunks(),
            live=True,
            dropped_blocks=lambda: receiver.dropped_blocks,
            gain_db=None if args.gain == "auto" else receiver.gain_db,
        )
    if not args.ifile.is_file():
        print(f"adsb {command}: no such file: {args.ifile}", file=sys.stderr)
        return None
    return _Input(read_chunks(args.ifile), live=False)


def _aircraft_database(path: Path | str | None, command: str) -> AircraftDatabase | None:
    """The aircraft database at `path` (aircraftdb.py), or None, having said why."""
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        print(
            f"adsb {command}: no aircraft database at {path}, so no registrations or types"
            " (python data/fetch_aircraft_db.py fetches it)",
            file=sys.stderr,
        )
        return None
    database = AircraftDatabase.load(path)
    print(
        f"adsb {command}: aircraft database: {len(database):,} aircraft ({path})", file=sys.stderr
    )
    return database


def _open_receiver(args: argparse.Namespace, command: str) -> rtlsdr.Receiver | None:
    """The dongle, opened and tuned, or None (having said why) if it can't be."""
    settings = rtlsdr.Settings(args.device_index, args.gain, args.ppm)
    try:
        return rtlsdr.Receiver(rtlsdr.open_device(settings))
    except rtlsdr.RtlSdrError as error:
        print(f"adsb {command}: {error}", file=sys.stderr)
        return None


# --- decode -------------------------------------------------------------------


def _decode(args: argparse.Namespace) -> int:
    source = _input(args, "decode")
    if source is None:
        return 1
    by_df: Counter[int] = Counter()
    corrected = 0
    demodulate = _demodulator(args, "decode")
    try:
        for d in demodulate(source.chunks, KnownAddresses()):
            line = avr_line(d.message)
            if not args.raw:
                line += "\n  " + describe(d, decode_message(d.message))
            print(line, flush=source.live)  # live, each message as it comes
            by_df[d.message.df] += 1
            corrected += d.message.corrected_bit is not None
    except KeyboardInterrupt:
        pass  # Ctrl+C ends live decoding; the summary still follows
    finally:
        source.close()
    counts = ", ".join(f"DF{df} {n}" for df, n in sorted(by_df.items()))
    total = sum(by_df.values())
    print(
        f"adsb decode: {total} messages ({corrected} with a corrected bit): {counts}",
        file=sys.stderr,
    )
    return 0


def _add_decode(sub: argparse._SubParsersAction) -> None:
    text = "Demodulate an IQ file (or standard input) and print AVR lines with decoded fields."
    p = sub.add_parser("decode", help=text, description=text)
    _add_input(p)
    p.add_argument("--raw", action="store_true", help="print only the AVR lines")
    _add_reference_flag(p)
    p.set_defaults(handler=_decode)


# --- run ----------------------------------------------------------------------

CLEAR_SCREEN = "\x1b[2J\x1b[H"


def _enable_ansi() -> None:
    """Let the Windows console understand ANSI codes (other terminals already do)."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # standard output
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # virtual terminal processing


def _run(args: argparse.Namespace) -> int:
    stdout_users = [
        name
        for name, uses in (
            ("--sbs -", args.sbs == "-"),
            ("--beast -", args.beast == "-"),
            ("--interactive", args.interactive),
        )
        if uses
    ]
    if len(stdout_users) > 1:
        print(
            f"adsb run: {' and '.join(stdout_users)} can't share standard output", file=sys.stderr
        )
        return 2
    if args.wall_clock and args.ifile and not args.realtime:
        print("adsb run: --wall-clock needs --realtime", file=sys.stderr)
        return 2
    watchlist: Watchlist | None = None
    if args.watch:
        try:
            watchlist = Watchlist.load(args.watch)
        except (OSError, WatchlistError) as error:
            print(f"adsb run: watchlist {args.watch}: {error}", file=sys.stderr)
            return 2
    log: IO[str] | None = None
    if args.log:
        try:  # appended to, so one log can span many runs
            log = args.log.open("a", encoding="utf-8")
        except OSError as error:
            print(f"adsb run: cannot write {args.log}: {error}", file=sys.stderr)
            return 1
    sbs = _Feed.open("SBS", args.sbs, args.sbs_port, args.sbs_host)
    if sbs is None:
        return 1
    beast = _Feed.open("Beast", args.beast, args.beast_port, args.beast_host)
    if beast is None:
        sbs.close()
        return 1
    source = _input(args, "run")  # last, so nothing can fail with the dongle left open
    if source is None:
        sbs.close()
        beast.close()
        return 1
    try:
        config = load_config()
    except FileNotFoundError:
        config = None  # not run from the repository: built-in defaults
    receiver = args.receiver or (config.receiver if config else None)
    tracker = Tracker(
        receiver=receiver,
        max_range_nm=config.max_range_nm if config else 300.0,
        expiry_s=config.aircraft_expiry_s if config else 60.0,
        declination=_declination(),
        database=_aircraft_database(args.aircraft_db or (config and config.aircraft_db), "run"),
    )
    interval_s = config.json_interval_s if config else 1.0
    countries = AddressBlocks.load()
    if args.json:
        args.json.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.json / "receiver.json", receiver_json(receiver, interval_s))
        # The address blocks, for the map to name each aircraft's country (countries.py).
        write_text_atomic(args.json / "countries.json", json.dumps(countries.to_json()) + "\n")
    if args.interactive:
        _enable_ansi()
    pacer = Pacer() if args.realtime else None
    history = History()  # history_N.json, as dump1090-fa keeps them
    started_s = time.time()  # with --realtime, file time 0 is pinned to this moment
    # Live, stream time is pinned to the wall clock: aircraft.json gets Unix time,
    # and a monitor reports each minute and warns if decoding falls behind.
    wall = WallClock() if source.live else None
    monitor: LiveMonitor | None = None
    last_s = 0.0

    def epoch_s() -> float:
        """Wall-clock time of sample 0 for live input, or with --wall-clock for a
        replay; otherwise 0, so a file's times are file time, the same every run."""
        if wall is None:
            return started_s if args.wall_clock else 0.0
        return wall.epoch_s if wall.epoch_s is not None else time.time()  # no data yet

    # The range outline (coverage.py): the farthest position heard in each direction.
    outline = _range_outline(args.json, receiver) if args.json else None
    if outline is not None:
        tracker.on_fix = lambda a, fix: outline.add(
            fix.lat_deg, fix.lon_deg, a.alt_baro_ft, epoch_s() + fix.t_s
        )

    # The sightings log: each aircraft's visit, as it is forgotten (output.sighting_json).
    if log is not None:

        def log_sighting(a: Aircraft) -> None:
            log.write(json.dumps(sighting_json(a, epoch_s(), countries)) + "\n")
            log.flush()

        tracker.on_expire = log_sighting

    # The watchlist (watch.py): an alert line on stderr as each rule first matches.
    watcher = Watcher(watchlist, countries) if watchlist else None

    def alert(now_s: float) -> None:
        assert watcher is not None
        for a, rule in watcher.check(tracker.aircraft.values()):
            clock = wall is not None or args.wall_clock
            when = (
                datetime.fromtimestamp(epoch_s() + now_s).strftime("%H:%M:%S")
                if clock
                else f"{now_s:.1f} s"
            )
            text = alert_text(a, rule, when=when, receiver=receiver, countries=countries)
            print(f"adsb run: watch: {text}", file=sys.stderr, flush=True)

    # Receiver statistics (stats.py): what the input, the demodulator and the
    # tracker count, gathered at each snapshot into stats.json's periods.
    samples, cpu, preambles = SampleMeter(), CpuMeter(), demod.PreambleCounts()

    def totals() -> Counter[str]:
        dropped = source.dropped_blocks() if source.dropped_blocks else 0
        return (
            tracker.stats
            + samples.totals()
            + cpu.totals()
            + Counter(
                preambles=preambles.preambles,
                bad=preambles.bad,
                unknown_icao=preambles.unknown_icao,
                samples_dropped=dropped * rtlsdr.BLOCK_BYTES // 2,
            )
        )

    stats = ReceiverStats(totals, gain_db=source.gain_db) if args.json else None

    # SBS-1 lines (sbs.py) are stamped as received at the wall-clock time live, or
    # for a file at the run's start plus the message's time in the file. Beast frames
    # (beast.py) carry the sample counter instead.
    def on_message(d: demod.Demodulated, payload: Payload | None, fix: Fix | None) -> None:
        if stats is not None:
            stats.message(d)
        live = wall is not None  # live, each line or frame as it comes
        if sbs.wanted:
            received_s = (epoch_s() if wall else started_s) + d.t_s
            line = sbs_line(d, payload, fix, received_s, time.time())
            if line is not None:
                sbs.write(line.encode("ascii"), flush=live)
        if beast.wanted:
            beast.write(beast_frame(d), flush=live)

    def on_snapshot(now_s: float) -> None:
        nonlocal monitor, last_s
        last_s = now_s
        if pacer:
            pacer.wait_until(now_s)
        sbs.flush()
        beast.flush()
        if args.json:
            aircraft = aircraft_json(tracker, now_s, epoch_s())
            write_json_atomic(args.json / "aircraft.json", aircraft)
            written = history.count
            index = history.snapshot(now_s)
            if index is not None:
                write_json_atomic(args.json / f"history_{index}.json", aircraft)
                if history.count != written:  # one more: say so, as dump1090-fa does
                    receiver_data = receiver_json(receiver, interval_s, history.count)
                    write_json_atomic(args.json / "receiver.json", receiver_data)
            write_text_atomic(args.json / "data.json", legacy_data_json(tracker))  # antirez's
        if stats is not None:
            stats.update(now_s)
            write_json_atomic(args.json / "stats.json", stats.to_json(epoch_s()))
        if outline is not None:
            write_json_atomic(args.json / "range.json", outline.to_json())
        if args.interactive:
            print(CLEAR_SCREEN + render_table(tracker, now_s, countries), flush=True)
        if watcher is not None:
            alert(now_s)
        if wall:
            monitor = monitor or LiveMonitor(epoch_s(), dropped_blocks=source.dropped_blocks)
            for line in monitor.lines(tracker, now_s):
                print(line, file=sys.stderr, flush=True)

    end_s = args.ifile.stat().st_size / 2 / SAMPLE_RATE_HZ if args.ifile else None
    chunks = wall.watch(source.chunks) if wall else source.chunks
    chunks = samples.watch(cpu.reading(chunks))
    events = _demodulator(args, "run")(chunks, KnownAddresses(), progress=True, counts=preambles)
    try:
        replay(
            cpu.demodulating(events),
            tracker,
            interval_s=interval_s,
            end_s=end_s,
            on_snapshot=on_snapshot,
            on_message=on_message if sbs.wanted or beast.wanted or stats else None,
        )
    except KeyboardInterrupt:
        pass  # Ctrl+C ends a live run; the last snapshot is at most a second old
    finally:
        sbs.close()
        beast.close()
        source.close()
    with_position = sum(a.position is not None for a in tracker.aircraft.values())
    print(
        f"adsb run: {tracker.messages} messages, {len(tracker.aircraft)} aircraft"
        f" ({with_position} with a position) at the end of {last_s:.1f} s",
        file=sys.stderr,
    )
    if log is not None:
        tracker.forget_all()  # those still here at the end go in the log too
        log.close()
    return 0


class _Feed:
    """Where `run` sends one kind of feed, SBS-1 lines or Beast frames: a file or
    standard output (--sbs, --beast), the clients of a TCP port (--sbs-port,
    --beast-port), both or neither."""

    def __init__(self, stream: IO[bytes] | None, server: Broadcaster | None) -> None:
        self.stream, self.server = stream, server

    @classmethod
    def open(cls, name: str, file: str | None, port: int | None, host: str) -> "_Feed | None":
        """The outputs asked for, or None (having said why) if one can't be opened."""
        server = None
        if port is not None:
            try:
                server = Broadcaster(host, port)
            except OSError as error:  # the port is taken, say
                print(f"adsb run: cannot listen on {host}:{port}: {error}", file=sys.stderr)
                return None
            bound_host, bound_port = server.address
            print(
                f"adsb run: {name} output on {bound_host}:{bound_port}", file=sys.stderr, flush=True
            )
        stream = None
        if file == "-":
            stream = sys.stdout.buffer  # bytes: Windows changes neither CR LF nor binary
        elif file:
            try:
                stream = Path(file).open("wb")
            except OSError as error:
                print(f"adsb run: cannot write {file}: {error}", file=sys.stderr)
                if server:
                    server.close()
                return None
        return cls(stream, server)

    @property
    def wanted(self) -> bool:
        return self.stream is not None or self.server is not None

    def write(self, data: bytes, *, flush: bool) -> None:
        if self.stream:
            self.stream.write(data)
            if flush:
                self.stream.flush()
        if self.server:
            self.server.send(data)

    def flush(self) -> None:
        if self.stream:
            self.stream.flush()

    def close(self) -> None:
        if self.server:
            self.server.close()
        if self.stream is sys.stdout.buffer:
            self.stream.flush()
        elif self.stream:
            self.stream.close()


def _range_outline(json_dir: Path, receiver: tuple[float, float] | None) -> RangeOutline | None:
    """The outline to build on: the saved range.json if it was made for this receiver,
    otherwise a fresh one. None, with a note, if the receiver's location isn't known."""
    if receiver is None:
        print(
            "adsb run: no receiver location (--receiver or config.local.toml), so no range.json",
            file=sys.stderr,
        )
        return None
    path = json_dir / "range.json"
    if path.is_file():
        try:
            saved = RangeOutline.from_json(json.loads(path.read_text(encoding="utf-8")), receiver)
        except json.JSONDecodeError:
            saved = None
        if saved is not None:
            return saved
    return RangeOutline(receiver)


def _declination() -> Declination:
    """The magnetic declination, from the World Magnetic Model, for Comm-B winds.

    It is worked out for today's date (a file has no date of its own, and the
    field drifts by at most a few tenths of a degree a year) and 10 km up (the
    height changes it by far less than the heading's resolution).
    """
    model = WorldMagneticModel.load()
    year = decimal_year(datetime.now(UTC))

    def declination(lat_deg: float, lon_deg: float) -> float:
        return model.declination_deg(lat_deg, lon_deg, height_km=10.0, year=year)

    return declination


def _add_run(sub: argparse._SubParsersAction) -> None:
    text = "Track aircraft from an IQ file (or standard input) and write aircraft.json."
    p = sub.add_parser("run", help=text, description=text)
    _add_input(p)
    p.add_argument(
        "--json", type=Path, metavar="DIR", help="write DIR/aircraft.json every second of signal"
    )
    p.add_argument("--interactive", action="store_true", help="show a table of aircraft")
    p.add_argument(
        "--aircraft-db",
        type=Path,
        metavar="FILE",
        help="aircraft.csv.gz for registrations and types (default: config.toml's aircraft_db)",
    )
    p.add_argument(
        "--watch",
        type=Path,
        metavar="FILE",
        help="a watchlist: alert on stderr when a matching aircraft is heard (adsb/watch.py)",
    )
    p.add_argument(
        "--log",
        type=Path,
        metavar="FILE",
        help="add a line to FILE for each aircraft as it leaves: the sightings log (JSON Lines)",
    )
    p.add_argument(
        "--receiver",
        type=_lat_lon,
        metavar="LAT,LON",
        help="receiver location for the range check (default: config.local.toml)",
    )
    p.add_argument(
        "--realtime",
        action="store_true",
        help="replay at the speed it was recorded, for watching on the web map",
    )
    p.add_argument(
        "--wall-clock",
        action="store_true",
        help="with --realtime, stamp a replay with the time of day, as if live, for "
        'programs that compare aircraft.json\'s "now" with their own clock',
    )
    p.add_argument(
        "--sbs",
        metavar="FILE",
        help="write SBS-1 (BaseStation) lines to FILE, or with - to standard output",
    )
    p.add_argument(
        "--sbs-port",
        type=int,
        metavar="PORT",
        help="send SBS-1 lines to every TCP client of PORT (by custom 30003)",
    )
    p.add_argument(
        "--sbs-host",
        default=DEFAULT_HOST,
        help=f"address for --sbs-port to listen on (default: {DEFAULT_HOST}, this machine only)",
    )
    p.add_argument(
        "--beast",
        metavar="FILE",
        help="write Beast binary frames to FILE, or with - to standard output",
    )
    p.add_argument(
        "--beast-port",
        type=int,
        metavar="PORT",
        help="send Beast frames to every TCP client of PORT (by custom 30005)",
    )
    p.add_argument(
        "--beast-host",
        default=DEFAULT_HOST,
        help=f"address for --beast-port to listen on (default: {DEFAULT_HOST}, this machine only)",
    )
    _add_reference_flag(p)
    p.set_defaults(handler=_run)


# --- check ----------------------------------------------------------------------


def _check(args: argparse.Namespace) -> int:
    """A receiver health report (adsb/health.py): the raw samples' noise floor and
    clipping, and what was decoded from them."""
    source = _input(args, "check")
    if source is None:
        return 1
    seconds = args.seconds if args.seconds is not None else (30.0 if source.live else None)
    try:
        config = load_config()
    except FileNotFoundError:
        config = None
    receiver = args.receiver or (config.receiver if config else None)
    tracker = Tracker(receiver=receiver)
    stats = SampleStats()
    by_df: Counter[int] = Counter()
    rssi: list[float] = []
    heard: set[int] = set()
    placed: set[int] = set()
    corrected = 0
    farthest: tuple[float, float] | None = None

    def on_message(d: demod.Demodulated, payload: Payload | None, fix: Fix | None) -> None:
        nonlocal corrected, farthest
        by_df[d.message.df] += 1
        rssi.append(d.rssi_dbfs)
        heard.add(d.message.icao)
        corrected += d.message.corrected_bit is not None
        if fix is not None:
            placed.add(d.message.icao)
            if receiver is not None:
                nm = great_circle_m(*receiver, fix.lat_deg, fix.lon_deg) / METERS_PER_NM
                if farthest is None or nm > farthest[0]:
                    farthest = (nm, bearing_deg(*receiver, fix.lat_deg, fix.lon_deg))

    chunks = stats.watch(_first_seconds(source.chunks, seconds))
    events = _demodulator(args, "check")(chunks, KnownAddresses(), progress=True)
    try:
        replay(events, tracker, interval_s=1.0, on_snapshot=lambda now: None, on_message=on_message)
    except KeyboardInterrupt:
        pass  # report what was measured so far
    finally:
        source.close()
    health = Health(
        seconds=stats.samples / SAMPLE_RATE_HZ,
        noise_floor_dbfs=stats.noise_floor_dbfs,
        clipped_fraction=stats.clipped_fraction,
        messages=sum(by_df.values()),
        corrected=corrected,
        by_df=dict(by_df),
        rssi_dbfs=rssi,
        aircraft=len(heard),
        placed=len(placed),
        farthest=farthest,
    )
    if args.json:
        print(json.dumps(health.to_json()))
    else:
        print(format_health(health, _describe_source(args)))
    return 0


def _first_seconds(chunks: Iterable[Chunk], seconds: float | None) -> Iterator[Chunk]:
    """The chunks whose own samples start within the first `seconds` (all if None)."""
    limit = None if seconds is None else round(seconds * SAMPLE_RATE_HZ)
    for chunk in chunks:
        if limit is not None and chunk.start + chunk.first_owned >= limit:
            return
        yield chunk


def _describe_source(args: argparse.Namespace) -> str:
    if args.rtlsdr:
        return f"the RTL-SDR (gain {args.gain}, {args.ppm} ppm)"
    return "standard input" if args.stdin else str(args.ifile)


def _add_check(sub: argparse._SubParsersAction) -> None:
    text = "Report on a receiver's health: noise floor, clipping, messages and aircraft."
    p = sub.add_parser("check", help=text, description=text)
    _add_input(p)
    p.add_argument(
        "--seconds",
        type=float,
        help="how much signal to measure (default: 30 s live, a whole file)",
    )
    p.add_argument(
        "--receiver",
        type=_lat_lon,
        metavar="LAT,LON",
        help="receiver location, for the farthest range (default: config.local.toml)",
    )
    p.add_argument("--json", action="store_true", help="print the numbers as JSON")
    _add_reference_flag(p)
    p.set_defaults(handler=_check)


# --- record ---------------------------------------------------------------------


def _record(args: argparse.Namespace) -> int:
    """The dongle's raw bytes, exactly as received, to a file (and its settings to
    FILE.json), for replaying and debugging offline with --ifile."""
    if args.out.exists():
        print(f"adsb record: {args.out} exists; not overwriting a recording", file=sys.stderr)
        return 1
    receiver = _open_receiver(args, "record")
    if receiver is None:
        return 1
    wanted = 2 * round(args.seconds * SAMPLE_RATE_HZ)  # bytes: one I and one Q per sample
    written = 0
    started = datetime.now(UTC)
    print(f"adsb record: {args.seconds:g} s to {args.out} (Ctrl+C to stop early)", file=sys.stderr)
    receiver.start()
    try:
        with args.out.open("wb") as f:
            while written < wanted and (block := receiver.read(wanted - written)):
                f.write(block)
                written += len(block)
    except KeyboardInterrupt:
        pass
    finally:
        receiver.stop()
    seconds = written / 2 / SAMPLE_RATE_HZ
    sidecar = {
        "center_freq_hz": rtlsdr.FREQUENCY_HZ,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "gain": args.gain,
        "ppm": args.ppm,
        "device_index": args.device_index,
        "started": started.isoformat(timespec="seconds"),
        "seconds": seconds,
        "dropped_blocks": receiver.dropped_blocks,
    }
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(f"adsb record: {seconds:.1f} s ({written / 1e6:.1f} MB) written", file=sys.stderr)
    if receiver.dropped_blocks:
        print(
            f"adsb record: warning: {receiver.dropped_blocks} blocks were dropped, so the"
            " recording has gaps; the disk may be too slow",
            file=sys.stderr,
        )
    return 0


def _add_record(sub: argparse._SubParsersAction) -> None:
    text = "Record the dongle's raw samples to a file, to replay later with --ifile."
    p = sub.add_parser("record", help=text, description=text)
    p.add_argument("--seconds", type=float, default=60.0, help="how long (default 60)")
    p.add_argument("--out", type=Path, required=True, help="file to write (2 MS/s: 4 MB a second)")
    _add_dongle_options(p, "RTL-SDR")
    p.set_defaults(handler=_record)


# --- synth --------------------------------------------------------------------


def _lat_lon(text: str) -> tuple[float, float]:
    """argparse type for "LAT,LON"."""
    try:
        lat, lon = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LAT,LON in degrees, got {text!r}") from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise argparse.ArgumentTypeError(f"({lat}, {lon}) is not on Earth")
    return lat, lon


def _configured_receiver() -> tuple[float, float] | None:
    try:
        return load_config().receiver
    except FileNotFoundError:
        return None


def _read_messages(path: Path) -> list[tuple[int, int]]:
    """Hex messages, one per line; AVR's *...; wrapping, blank lines and # comments allowed."""
    messages = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        try:
            messages.append(from_hex(text.removeprefix("*").removesuffix(";")))
        except ValueError as e:
            raise ValueError(f"{path} line {lineno}: {e}") from None
    return messages


def _synth(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    amplitude = amplitude_for_snr(args.snr, args.noise_rms)
    max_offset_hz = args.max_freq_offset_khz * 1e3

    if args.scenario:
        receiver = args.receiver or _configured_receiver()
        if receiver is None:
            print(
                "adsb synth: no receiver location. Pass --receiver LAT,LON or set [receiver]"
                " in config.local.toml (see config.local.example.toml).",
                file=sys.stderr,
            )
            return 1
        duration_s = args.minutes * 60
        fleet = random_aircraft(
            args.aircraft, receiver, duration_s, rng=rng, max_freq_offset_hz=max_offset_hz
        )
        plan = schedule(fleet, duration_s, amplitude=amplitude, rng=rng)
        source = f"from {len(fleet)} aircraft"
    else:
        try:
            messages = _read_messages(args.messages)
        except (OSError, ValueError) as e:
            print(f"adsb synth: {e}", file=sys.stderr)
            return 1
        gap_s = args.gap_us * 1e-6
        plan = from_messages(
            messages,
            gap_s=gap_s,
            overlap=args.overlap,
            amplitude=amplitude,
            max_freq_offset_hz=max_offset_hz,
            rng=rng,
        )
        duration_s = (plan[-1][0].start_hi / HI_RATE_HZ if plan else 0.0) + gap_s
        source = f"from {args.messages}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    clipped = 0

    def counting_clips(chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        # A byte holds floor(x) + 128, so only -128 <= x < 128 fits; the rest is clipped.
        nonlocal clipped
        for chunk in chunks:
            re, im = chunk.real, chunk.imag
            outside = (re < -128) | (re >= 128) | (im < -128) | (im >= 128)
            clipped += int(np.count_nonzero(outside))
            yield chunk

    chunks = render(
        [tx for tx, _ in plan],
        round(duration_s * SAMPLE_RATE_HZ),
        noise_rms=args.noise_rms,
        rng=rng,
    )
    written = write_iq_file(args.out, counting_clips(chunks))
    truth_path = args.out.with_suffix(".truth.jsonl")
    write_truth(truth_path, [truth for _, truth in plan])
    print(
        f"wrote {args.out}: {written:,} samples ({written / SAMPLE_RATE_HZ:.1f} s),"
        f" {len(plan):,} messages {source}; truth in {truth_path}"
    )
    if clipped:
        print(
            f"adsb synth: warning: {clipped:,} samples clipped at the 8-bit full scale"
            f" (pulses of {amplitude:.0f} counts against 127.5). For a higher SNR without"
            " clipping, lower --noise-rms instead of raising --snr.",
            file=sys.stderr,
        )
    return 0


def _add_synth(sub: argparse._SubParsersAction) -> None:
    text = "Write a synthetic IQ file plus its ground truth (files only; never transmits)."
    p = sub.add_parser("synth", help=text, description=text)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scenario", action="store_true", help="simulate aircraft near the receiver")
    mode.add_argument(
        "--messages", type=Path, metavar="FILE", help="one hex (or AVR *hex;) message per line"
    )
    p.add_argument("--aircraft", type=int, default=20, help="scenario: aircraft (default 20)")
    p.add_argument("--minutes", type=float, default=5.0, help="scenario: length (default 5)")
    p.add_argument(
        "--snr",
        type=float,
        default=15.0,
        help="dB: pulse amplitude before the receiver filter over noise (default 15)",
    )
    p.add_argument(
        "--noise-rms", type=float, default=5.0, help="complex noise RMS in ADC counts (default 5)"
    )
    p.add_argument(
        "--max-freq-offset-khz",
        type=float,
        default=100.0,
        help="largest carrier offset (default 100)",
    )
    p.add_argument(
        "--gap-us", type=float, default=1000.0, help="messages: spacing in us (default 1000)"
    )
    p.add_argument(
        "--overlap",
        type=float,
        default=0.0,
        help="messages: fraction that overlap the previous one (default 0)",
    )
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    p.add_argument(
        "--receiver",
        type=_lat_lon,
        metavar="LAT,LON",
        help="scenario: receiver location (default: config.local.toml)",
    )
    p.add_argument("--out", type=Path, required=True, help="IQ file to write; truth goes beside it")
    p.set_defaults(handler=_synth)


# --- serve --------------------------------------------------------------------


def _serve(args: argparse.Namespace) -> int:
    if not (args.dir / "index.html").is_file():
        print(f"adsb serve: no index.html in {args.dir}", file=sys.stderr)
        return 1
    try:
        server = make_server(args.dir, args.host, args.port)
    except OSError as error:  # the port is taken, say
        print(f"adsb serve: cannot listen on {args.host}:{args.port}: {error}", file=sys.stderr)
        return 1
    host, port = server.server_address[:2]
    print(f"adsb serve: the map is at http://{host}:{port}/ (Ctrl+C to stop)", file=sys.stderr)
    print(f"adsb serve: dump1090 displays can poll {display_url(host, port)}", file=sys.stderr)
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _add_serve(sub: argparse._SubParsersAction) -> None:
    text = "Serve the web map (public/index.html) and the JSON that `run --json` writes."
    p = sub.add_parser("serve", help=text, description=text)
    p.add_argument(
        "--dir", type=Path, default=Path("public"), help="directory to serve (default: public)"
    )
    p.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"address to listen on (default: {DEFAULT_HOST}, this machine only)",
    )
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})")
    p.set_defaults(handler=_serve)


# --- sightings ----------------------------------------------------------------


def _sightings(args: argparse.Namespace) -> int:
    if not args.log.is_file():
        print(
            f"adsb sightings: no log at {args.log} (`adsb run --log FILE` writes one)",
            file=sys.stderr,
        )
        return 1
    visits, skipped = read_log(args.log)
    print(format_summary(summarize(visits, top=args.top), args.log), end="")
    if skipped:
        print(f"adsb sightings: skipped {skipped:,} lines that aren't sightings", file=sys.stderr)
    return 0


def _add_sightings(sub: argparse._SubParsersAction) -> None:
    text = "Summarize a sightings log (`run --log`): days, types, airlines, farthest, highest."
    p = sub.add_parser("sightings", help=text, description=text)
    p.add_argument(
        "log",
        type=Path,
        nargs="?",
        default=Path("data/sightings.jsonl"),
        help="the log (default: data/sightings.jsonl)",
    )
    p.add_argument("--top", type=int, default=10, help="lines in each list (default: 10)")
    p.set_defaults(handler=_sightings)


# --- Parser -------------------------------------------------------------------


def build_parser(prog: str = "python -m adsb") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="A from-scratch 1090 MHz ADS-B / Mode S decoder.",
    )
    parser.add_argument("--version", action="version", version=f"adsb {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    _add_decode(sub)
    _add_run(sub)
    _add_check(sub)
    _add_record(sub)
    _add_synth(sub)
    _add_serve(sub)
    _add_sightings(sub)

    return parser


def main(argv: Sequence[str] | None = None, prog: str = "python -m adsb") -> int:
    args = build_parser(prog).parse_args(argv)
    return args.handler(args)


def console(argv: Sequence[str] | None = None) -> int:
    """The `adsb` command pip installs ([project.scripts]): main, naming itself adsb."""
    return main(argv, prog="adsb")


if __name__ == "__main__":
    sys.exit(main())
