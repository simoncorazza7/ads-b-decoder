"""The CLI entry point: `python -m adsb` and its subcommands."""

import json
import re
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import adsb
from adsb import rtlsdr
from adsb.__main__ import console, main
from adsb.encode import encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.encode.velocity import ground_velocity_me
from adsb.io import read_iq_file
from adsb.rtlsdr import Settings
from adsb.scenario import read_truth
from tests.test_rtlsdr import FakeRtlSdr
from tests.vectors import ALL_VECTORS, DF11_ACQ, DF11_IID, IDENT_KLM1023, POS_EVEN

SUBCOMMANDS = ["decode", "run", "check", "record", "synth", "serve", "sightings"]
RECEIVER = "52.0,4.5"  # a public test location


def run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "adsb", *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=cwd,
    )


def test_help_exits_zero_and_lists_subcommands() -> None:
    result = run_cli("--help")
    assert result.returncode == 0, result.stderr
    for name in SUBCOMMANDS:
        assert name in result.stdout


def test_version_prints_the_package_version() -> None:
    result = run_cli("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"adsb {adsb.__version__}"
    assert re.fullmatch(r"\d+\.\d+\.\d+", adsb.__version__)


def test_pyproject_installs_an_adsb_command_with_that_version() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert config["project"]["scripts"] == {"adsb": "adsb.__main__:console"}
    assert config["project"]["dynamic"] == ["version"]
    assert config["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "adsb.__version__"}


def test_the_adsb_command_calls_itself_adsb(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        console(["--help"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("usage: adsb ")


def test_python_m_adsb_calls_itself_that() -> None:
    assert run_cli("--help").stdout.startswith("usage: python -m adsb ")


def test_no_arguments_prints_usage_and_fails() -> None:
    result = run_cli()
    assert result.returncode != 0
    assert "usage" in (result.stdout + result.stderr).lower()


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_subcommand_help_exits_zero(name: str) -> None:
    result = run_cli(name, "--help")
    assert result.returncode == 0, result.stderr


# --- synth ------------------------------------------------------------------


def test_synth_help_lists_its_options() -> None:
    out = run_cli("synth", "--help").stdout
    for flag in [
        "--scenario",
        "--messages",
        "--aircraft",
        "--minutes",
        "--snr",
        "--noise-rms",
        "--max-freq-offset-khz",
        "--gap-us",
        "--overlap",
        "--seed",
        "--receiver",
        "--out",
    ]:
        assert flag in out


@pytest.mark.parametrize(
    "args",
    [[], ["--scenario"], ["--out", "x.bin"], ["--scenario", "--messages", "m", "--out", "x"]],
)
def test_synth_needs_one_mode_and_an_output(args: list[str]) -> None:
    assert run_cli("synth", *args).returncode == 2


def scenario_args(out: Path, seed: int = 3) -> list[str]:
    return [
        "synth",
        "--scenario",
        "--aircraft",
        "2",
        "--minutes",
        "0.02",
        "--snr",
        "20",
        "--seed",
        str(seed),
        "--receiver",
        RECEIVER,
        "--out",
        str(out),
    ]


def test_scenario_file_loads_in_our_reader(tmp_path: Path) -> None:
    # M3 criterion 1.
    out = tmp_path / "scenario.bin"
    result = run_cli(*scenario_args(out))
    assert result.returncode == 0, result.stderr
    samples = read_iq_file(out)
    assert len(samples) == round(0.02 * 60 * 2_000_000)
    truth = read_truth(tmp_path / "scenario.truth.jsonl")
    assert len(truth) > 10
    # The bursts are where the truth says: preamble samples stand out of the noise.
    noise_rms = 5.0
    preamble = np.array([np.abs(samples[t.sample : t.sample + 10]).max() for t in truth])
    assert np.median(preamble) > 4 * noise_rms
    assert "2 aircraft" in result.stdout


def test_same_seed_same_file(tmp_path: Path) -> None:
    a, b, c = tmp_path / "a.bin", tmp_path / "b.bin", tmp_path / "c.bin"
    for out, seed in ((a, 3), (b, 3), (c, 4)):
        assert run_cli(*scenario_args(out, seed)).returncode == 0
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()


def test_messages_mode_reads_hex_and_avr_lines(tmp_path: Path) -> None:
    messages = tmp_path / "msgs.txt"
    lines = [
        "# test messages",
        IDENT_KLM1023.msg_hex,
        "",
        f"*{POS_EVEN.msg_hex};",  # AVR form
        DF11_ACQ.msg_hex.lower(),
    ]
    messages.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "msgs.bin"
    result = run_cli("synth", "--messages", str(messages), "--snr", "25", "--out", str(out))
    assert result.returncode == 0, result.stderr
    truth = read_truth(tmp_path / "msgs.truth.jsonl")
    assert [t.hex for t in truth] == [IDENT_KLM1023.msg_hex, POS_EVEN.msg_hex, DF11_ACQ.msg_hex]
    assert len(read_iq_file(out)) > truth[-1].sample


def test_synth_warns_when_pulses_clip_at_full_scale(tmp_path: Path) -> None:
    # 35 dB over the default noise puts pulses beyond the 8-bit range (127.5 counts).
    messages = tmp_path / "msgs.txt"
    messages.write_text(IDENT_KLM1023.msg_hex + "\n", encoding="utf-8")
    base = ["synth", "--messages", str(messages), "--seed", "1", "--out"]
    loud = run_cli(*base, str(tmp_path / "loud.bin"), "--snr", "35")
    assert loud.returncode == 0, loud.stderr
    assert "clipped" in loud.stderr and "--noise-rms" in loud.stderr
    quiet = run_cli(*base, str(tmp_path / "quiet.bin"), "--snr", "35", "--noise-rms", "1")
    assert quiet.returncode == 0, quiet.stderr
    assert "clipped" not in quiet.stderr


def test_messages_mode_rejects_a_bad_line(tmp_path: Path) -> None:
    messages = tmp_path / "msgs.txt"
    messages.write_text("8D4840D6\n", encoding="utf-8")
    result = run_cli("synth", "--messages", str(messages), "--out", str(tmp_path / "x.bin"))
    assert result.returncode != 0
    assert "line 1" in result.stderr


def test_scenario_without_a_receiver_explains_what_to_do(tmp_path: Path) -> None:
    args = ["synth", "--scenario", "--minutes", "0.01", "--out", str(tmp_path / "x.bin")]
    result = run_cli(*args, cwd=tmp_path)
    assert result.returncode != 0
    assert "config.local.toml" in result.stderr and "--receiver" in result.stderr


@pytest.mark.parametrize("receiver", ["95,0", "52.0", "north,south"])
def test_bad_receiver_is_refused(tmp_path: Path, receiver: str) -> None:
    args = [
        "synth",
        "--scenario",
        "--minutes",
        "0.01",
        "--receiver",
        receiver,
        "--out",
        str(tmp_path / "x.bin"),
    ]
    assert run_cli(*args).returncode != 0


# --- decode -----------------------------------------------------------------


DECODE_MESSAGES = [v.msg_hex for v in ALL_VECTORS] + [DF11_ACQ.msg_hex, DF11_IID.msg_hex]


def synthetic_file(tmp_path: Path) -> Path:
    """The vectors (plus a DF11 squitter, then a DF11 with an IID) at 25 dB."""
    messages = tmp_path / "msgs.txt"
    messages.write_text("\n".join(DECODE_MESSAGES) + "\n", encoding="utf-8")
    out = tmp_path / "msgs.bin"
    args = ["synth", "--messages", str(messages), "--snr", "25", "--seed", "1", "--out", str(out)]
    assert run_cli(*args).returncode == 0
    return out


def test_decode_help_lists_its_options() -> None:
    out = run_cli("decode", "--help").stdout
    assert "--ifile" in out and "--stdin" in out and "--raw" in out and "--reference" in out


def test_decode_needs_an_input_file() -> None:
    assert run_cli("decode").returncode == 2


def test_decode_raw_prints_every_message_as_avr(tmp_path: Path) -> None:
    result = run_cli("decode", "--ifile", str(synthetic_file(tmp_path)), "--raw")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"*{h};" for h in DECODE_MESSAGES]
    assert "7 messages (0 with a corrected bit): DF11 2, DF17 5" in result.stderr


def test_decode_adds_a_summary_line_per_message(tmp_path: Path) -> None:
    result = run_cli("decode", "--ifile", str(synthetic_file(tmp_path)))
    lines = result.stdout.splitlines()
    assert lines[0::2] == [f"*{h};" for h in DECODE_MESSAGES]
    assert "ident KLM1023" in lines[1]
    assert all(line.startswith("  t=") for line in lines[1::2])


def test_decode_with_the_reference_demodulator_prints_the_same(tmp_path: Path) -> None:
    path = str(synthetic_file(tmp_path))
    fast = run_cli("decode", "--ifile", path)
    reference = run_cli("decode", "--ifile", path, "--reference")
    assert reference.returncode == 0, reference.stderr
    assert reference.stdout == fast.stdout
    assert reference.stderr == fast.stderr


def test_decode_reports_a_missing_file(tmp_path: Path) -> None:
    result = run_cli("decode", "--ifile", str(tmp_path / "nope.bin"))
    assert result.returncode == 1
    assert "nope.bin" in result.stderr


# --- run ----------------------------------------------------------------------


def one_aircraft_file(tmp_path: Path) -> Path:
    """Identification, velocity and a position pair from 4840D6, at 25 dB."""
    icao = 0x4840D6
    messages = [
        encode_extended_squitter(icao, identification_me("KLM1023", tc=4, category=3)),
        encode_extended_squitter(
            icao, ground_velocity_me(-8, -159, vrate_fpm=-832, vrate_source="BARO")
        ),
        encode_extended_squitter(icao, airborne_position_me(52.3, 4.8, 38000, odd=False)),
        encode_extended_squitter(icao, airborne_position_me(52.3, 4.8, 38000, odd=True)),
    ]
    listing = tmp_path / "one.txt"
    listing.write_text("".join(f"{m:028X}\n" for m in messages), encoding="utf-8")
    out = tmp_path / "one.bin"
    args = ["synth", "--messages", str(listing), "--snr", "25", "--seed", "2", "--out", str(out)]
    assert run_cli(*args).returncode == 0
    return out


def test_run_help_lists_its_options() -> None:
    out = run_cli("run", "--help").stdout
    flags = ("--ifile", "--stdin", "--json", "--interactive", "--receiver", "--realtime")
    for flag in (*flags, "--reference"):
        assert flag in out


def test_run_needs_an_input_file() -> None:
    assert run_cli("run").returncode == 2


def test_run_writes_aircraft_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "public" / "data"
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp_path)), "--json", str(out_dir))
    assert result.returncode == 0, result.stderr
    data = json.loads((out_dir / "aircraft.json").read_text(encoding="utf-8"))
    assert data["messages"] == 4
    (a,) = data["aircraft"]
    assert (a["hex"], a["flight"], a["alt_baro"], a["category"]) == (
        "4840d6",
        "KLM1023 ",
        38000,
        "A3",
    )
    assert abs(a["lat"] - 52.3) < 1e-3 and abs(a["lon"] - 4.8) < 1e-3
    assert "1 aircraft" in result.stderr


def test_run_interactive_prints_the_table(tmp_path: Path) -> None:
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp_path)), "--interactive")
    assert result.returncode == 0, result.stderr
    assert "HEX" in result.stdout and "4840D6" in result.stdout and "KLM1023" in result.stdout


def test_run_accepts_a_receiver(tmp_path: Path) -> None:
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--receiver", RECEIVER]
    assert run_cli(*args).returncode == 0


def test_run_with_the_reference_demodulator_writes_the_same_json(tmp_path: Path) -> None:
    path = str(one_aircraft_file(tmp_path))
    outputs = []
    for extra in ([], ["--reference"]):
        out_dir = tmp_path / f"json{len(outputs)}"
        result = run_cli("run", "--ifile", path, "--json", str(out_dir), *extra)
        assert result.returncode == 0, result.stderr
        outputs.append((out_dir / "aircraft.json").read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]


def test_run_reports_a_missing_file(tmp_path: Path) -> None:
    result = run_cli("run", "--ifile", str(tmp_path / "nope.bin"))
    assert result.returncode == 1 and "nope.bin" in result.stderr


def test_run_writes_receiver_json_beside_aircraft_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--json", str(out_dir)]
    assert run_cli(*args, "--receiver", RECEIVER).returncode == 0
    receiver = json.loads((out_dir / "receiver.json").read_text(encoding="utf-8"))
    version = receiver["version"]
    # One snapshot (the file is shorter than a second), so one history file.
    assert receiver == {"version": version, "refresh": 1000, "history": 1, "lat": 52.0, "lon": 4.5}
    history = (out_dir / "history_0.json").read_text(encoding="utf-8")
    assert history == (out_dir / "aircraft.json").read_text(encoding="utf-8")
    assert not (out_dir / "history_1.json").exists()


def test_run_without_a_receiver_writes_no_location(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    path = one_aircraft_file(tmp_path)
    work = tmp_path / "elsewhere"  # no config.toml or config.local.toml here
    work.mkdir()
    result = run_cli("run", "--ifile", str(path), "--json", str(out_dir), cwd=work)
    assert result.returncode == 0, result.stderr
    receiver = json.loads((out_dir / "receiver.json").read_text(encoding="utf-8"))
    assert receiver == {"version": receiver["version"], "refresh": 1000, "history": 1}


def test_run_realtime_writes_the_same_json(tmp_path: Path) -> None:
    path = str(one_aircraft_file(tmp_path))
    outputs = []
    for extra in ([], ["--realtime"]):
        out_dir = tmp_path / f"json{len(outputs)}"
        result = run_cli("run", "--ifile", path, "--json", str(out_dir), *extra)
        assert result.returncode == 0, result.stderr
        outputs.append((out_dir / "aircraft.json").read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]


# --- live input: --stdin (M8) ------------------------------------------------------


def run_cli_piped(path: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    """Run the CLI with the file's bytes on standard input, as from rtl_sdr."""
    return subprocess.run(
        [sys.executable, "-m", "adsb", *args],
        input=path.read_bytes(),
        capture_output=True,
        timeout=120,
    )


def test_decode_from_stdin_prints_the_same(tmp_path: Path) -> None:
    path = synthetic_file(tmp_path)
    from_file = run_cli("decode", "--ifile", str(path), "--raw")
    piped = run_cli_piped(path, "decode", "--stdin", "--raw")
    assert piped.returncode == 0, piped.stderr
    assert piped.stdout.decode().splitlines() == from_file.stdout.splitlines()


def test_run_from_stdin_tracks_the_same_with_wall_clock_time(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    file_dir, live_dir = tmp_path / "file", tmp_path / "live"
    assert run_cli("run", "--ifile", str(path), "--json", str(file_dir)).returncode == 0
    started = time.time()
    piped = run_cli_piped(path, "run", "--stdin", "--json", str(live_dir))
    assert piped.returncode == 0, piped.stderr
    from_file = json.loads((file_dir / "aircraft.json").read_text(encoding="utf-8"))
    live = json.loads((live_dir / "aircraft.json").read_text(encoding="utf-8"))
    assert live["aircraft"] == from_file["aircraft"]
    assert live["messages"] == from_file["messages"]
    assert started - 60 < live["now"] < time.time() + 60  # Unix time, not stream time


@pytest.mark.parametrize("command", ["decode", "run"])
def test_one_input_exactly(tmp_path: Path, command: str) -> None:
    path = str(one_aircraft_file(tmp_path))
    assert run_cli(command).returncode == 2
    assert run_cli(command, "--ifile", path, "--stdin").returncode == 2


# --- serve --------------------------------------------------------------------


def test_serve_help_lists_its_options() -> None:
    out = run_cli("serve", "--help").stdout
    for flag in ("--dir", "--host", "--port"):
        assert flag in out


def test_serve_serves_the_map(tmp_path: Path) -> None:
    site = tmp_path / "public"
    site.mkdir()
    (site / "index.html").write_text("<!doctype html><title>map</title>", encoding="utf-8")
    command = [sys.executable, "-m", "adsb", "serve", "--dir", str(site), "--port", "0"]
    process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
    try:
        line = process.stderr.readline()  # "adsb serve: the map is at http://127.0.0.1:PORT/ ..."
        match = re.search(r"http://127\.0\.0\.1:(\d+)/", line)
        assert match, line
        with urllib.request.urlopen(match.group(0), timeout=10) as response:
            assert b"<title>map</title>" in response.read()
        # Then where a display written for dump1090 should poll (stretch goal 7).
        line = process.stderr.readline()
        assert f"{match.group(0)}skyaware/data/aircraft.json" in line, line
    finally:
        process.terminate()
        process.wait(timeout=10)
        process.stderr.close()


def test_serve_needs_a_page_to_serve(tmp_path: Path) -> None:
    result = run_cli("serve", "--dir", str(tmp_path / "nope"))
    assert result.returncode == 1
    assert "index.html" in result.stderr


# --- wind from Comm-B, with the World Magnetic Model (stretch goal 4) --------------


def test_run_works_out_the_wind(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from adsb.decode.commb import HeadingAndSpeed, TrackAndTurn
    from adsb.encode.commb import heading_and_speed_mb, track_and_turn_mb
    from adsb.encode.surveillance import encode_ac13, encode_id13, encode_reply
    from adsb.geomag import WorldMagneticModel, decimal_year
    from tests.test_tracker import EAST, GS, MACH, NORTH, TAS, TRACK, TRUE_HEADING

    # tests/test_tracker.py's aircraft (heading 085 true, TAS 460 kt, 50 kt of wind
    # from 270), over the test location; its compass reads true minus declination.
    icao, lat, lon = 0x4840D6, 52.3, 4.8
    year = decimal_year(datetime.now(UTC))
    declination = WorldMagneticModel.load().declination_deg(lat, lon, height_km=10.0, year=year)
    track_turn = TrackAndTurn(0.0, TRACK, round(GS), 0.0, TAS)
    heading_speed = HeadingAndSpeed(TRUE_HEADING - declination, 280, MACH, 0, 0)
    messages = [
        encode_extended_squitter(icao, airborne_position_me(lat, lon, 35_000, odd=False)),
        encode_extended_squitter(icao, airborne_position_me(lat, lon, 35_000, odd=True)),
        encode_extended_squitter(icao, ground_velocity_me(round(EAST), round(NORTH), vrate_fpm=0)),
        encode_reply(20, icao, encode_ac13(35_000), mb=track_and_turn_mb(track_turn)),
        encode_reply(21, icao, encode_id13("1000"), mb=heading_and_speed_mb(heading_speed)),
    ]
    listing = tmp_path / "wind.txt"
    listing.write_text("".join(f"{m:028X}\n" for m in messages), encoding="utf-8")
    iq = tmp_path / "wind.bin"
    args = ["synth", "--messages", str(listing), "--snr", "25", "--seed", "3", "--out", str(iq)]
    assert run_cli(*args).returncode == 0
    out_dir = tmp_path / "data"
    result = run_cli("run", "--ifile", str(iq), "--json", str(out_dir), "--receiver", RECEIVER)
    assert result.returncode == 0, result.stderr
    (a,) = json.loads((out_dir / "aircraft.json").read_text(encoding="utf-8"))["aircraft"]
    assert abs(a["ws"] - 50) <= 4 and abs(a["wd"] - 270) <= 5
    assert abs(a["true_heading"] - TRUE_HEADING) <= 0.2
    assert abs(a["oat"] - -50) <= 3


# --- the range outline (stretch goal 5) ----------------------------------------------


def saved_outline(receiver: list[float], far_bearing: int) -> dict:
    """A range.json with one far point, 250 NM out in the sector at far_bearing."""
    return {
        "receiver": receiver,
        "sector_deg": 5,
        "sectors": [
            {"bearing": far_bearing, "range_nm": 250.0, "lat": 48.0, "lon": 4.0, "time": 1.0}
        ],
    }


def test_run_writes_the_range_outline(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--json", str(out_dir)]
    assert run_cli(*args, "--receiver", RECEIVER).returncode == 0
    outline = json.loads((out_dir / "range.json").read_text(encoding="utf-8"))
    assert outline["receiver"] == [52.0, 4.5]
    (sector,) = outline["sectors"]  # the aircraft, at 52.3 N 4.8 E
    assert sector["bearing"] == 30 and 20 < sector["range_nm"] < 22
    assert sector["alt_baro"] == 38_000


def test_run_without_a_receiver_writes_no_outline(tmp_path: Path) -> None:
    out_dir, work = tmp_path / "data", tmp_path / "elsewhere"
    work.mkdir()
    path = one_aircraft_file(tmp_path)
    result = run_cli("run", "--ifile", str(path), "--json", str(out_dir), cwd=work)
    assert result.returncode == 0, result.stderr
    assert not (out_dir / "range.json").exists()
    assert "range" in result.stderr


@pytest.mark.parametrize(("receiver", "kept"), [([52.0, 4.5], True), ([40.0, -3.0], False)])
def test_run_builds_on_a_saved_outline(tmp_path: Path, receiver: list[float], kept: bool) -> None:
    out_dir = tmp_path / "data"
    out_dir.mkdir()
    saved = saved_outline(receiver, 180)
    (out_dir / "range.json").write_text(json.dumps(saved), encoding="utf-8")
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--json", str(out_dir)]
    assert run_cli(*args, "--receiver", RECEIVER).returncode == 0
    outline = json.loads((out_dir / "range.json").read_text(encoding="utf-8"))
    bearings = [s["bearing"] for s in outline["sectors"]]
    assert bearings == ([30, 180] if kept else [30])  # another receiver's outline: afresh


# --- SBS-1 output (stretch goal 6) ---------------------------------------------------


def sbs_records(data: bytes) -> list[list[str]]:
    """The fields of each SBS line, checking that every line ends in CR LF."""
    assert data.endswith(b"\r\n")
    return [line.split(",") for line in data.decode("ascii").split("\r\n")[:-1]]


def received_s(f: list[str]) -> float:
    return datetime.strptime(f"{f[6]} {f[7]}", "%Y/%m/%d %H:%M:%S.%f").timestamp()


def test_run_help_lists_the_sbs_options() -> None:
    out = run_cli("run", "--help").stdout
    for flag in ("--sbs", "--sbs-port", "--sbs-host"):
        assert flag in out


def test_run_writes_sbs_lines_to_a_file(tmp_path: Path) -> None:
    out = tmp_path / "one.sbs"
    started = time.time()
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp_path)), "--sbs", str(out))
    assert result.returncode == 0, result.stderr
    ident, velocity, even, odd = sbs_records(out.read_bytes())
    for f in (ident, velocity, even, odd):
        assert len(f) == 22 and (f[0], *f[2:6]) == ("MSG", "1", "1", "4840D6", "1")
    assert [f[1] for f in (ident, velocity, even, odd)] == ["1", "4", "3", "3"]
    assert (ident[10], velocity[12], velocity[13], velocity[16]) == (
        "KLM1023",
        "159",
        "183",
        "-832",
    )
    assert (even[11], even[14], even[15]) == ("38000", "", "")  # half a pair: no position yet
    assert (
        odd[11] == "38000"
        and abs(float(odd[14]) - 52.3) < 1e-3
        and abs(float(odd[15]) - 4.8) < 1e-3
    )
    # A file's messages are stamped with the run's start time plus their time in the file.
    times = [received_s(f) for f in (ident, velocity, even, odd)]
    assert times == sorted(times) and started - 1 < times[0] and times[-1] < time.time() + 60


def test_run_writes_sbs_lines_to_standard_output(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    assert run_cli("run", "--ifile", str(path), "--sbs", str(tmp_path / "one.sbs")).returncode == 0
    command = [sys.executable, "-m", "adsb", "run", "--ifile", str(path), "--sbs", "-"]
    result = subprocess.run(command, capture_output=True, timeout=120)  # bytes: keep the CR LF
    assert result.returncode == 0, result.stderr

    def untimed(data: bytes) -> list[list[str]]:
        return [f[:6] + f[10:] for f in sbs_records(data)]

    assert untimed(result.stdout) == untimed((tmp_path / "one.sbs").read_bytes())


def test_run_wont_mix_sbs_lines_and_the_table_on_standard_output(tmp_path: Path) -> None:
    path = str(one_aircraft_file(tmp_path))
    result = run_cli("run", "--ifile", path, "--sbs", "-", "--interactive")
    assert result.returncode == 2
    assert "--interactive" in result.stderr


def test_run_serves_sbs_lines_on_a_port(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    command = [sys.executable, "-m", "adsb", "run", "--stdin", "--sbs-port", "0"]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        # "adsb run: SBS output on 127.0.0.1:PORT", before any input is read
        match = None
        while match is None:
            line = process.stderr.readline().decode()
            assert line, "no SBS port announced"
            match = re.search(r"SBS output on 127\.0\.0\.1:(\d+)", line)
        started = time.time()
        with socket.create_connection(("127.0.0.1", int(match.group(1))), timeout=30) as client:
            process.stdin.write(path.read_bytes())
            process.stdin.close()
            data = b""
            while chunk := client.recv(4096):  # until the run ends and closes the connection
                data += chunk
        assert process.wait(timeout=60) == 0
    finally:
        process.kill()
        process.stderr.close()
    records = sbs_records(data)
    assert [f[1] for f in records] == ["1", "4", "3", "3"]
    # Live, messages are stamped with the wall clock.
    assert all(started - 1 < received_s(f) < time.time() + 1 for f in records)


def test_run_reports_an_sbs_port_in_use(tmp_path: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = str(taken.getsockname()[1])
        path = str(one_aircraft_file(tmp_path))
        result = run_cli("run", "--ifile", path, "--sbs-port", port)
    assert result.returncode == 1
    assert "cannot listen" in result.stderr


# --- Feeds for programs written for dump1090 (stretch goal 7) -----------------------


def test_run_writes_antirez_data_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--json", str(out_dir)]
    assert run_cli(*args).returncode == 0
    (a,) = json.loads((out_dir / "data.json").read_text(encoding="utf-8"))
    assert (a["hex"], a["flight"], a["altitude"], a["track"], a["speed"]) == (
        "4840d6",
        "KLM1023 ",
        38000,
        183,
        159,
    )


def test_run_wall_clock_stamps_a_replay_with_unix_time(tmp_path: Path) -> None:
    assert "--wall-clock" in run_cli("run", "--help").stdout
    path = str(one_aircraft_file(tmp_path))
    plain, stamped = tmp_path / "plain", tmp_path / "stamped"
    assert run_cli("run", "--ifile", path, "--json", str(plain)).returncode == 0
    started = time.time()
    args = ["--json", str(stamped), "--realtime", "--wall-clock"]
    result = run_cli("run", "--ifile", path, *args)
    assert result.returncode == 0, result.stderr
    a = json.loads((plain / "aircraft.json").read_text(encoding="utf-8"))
    b = json.loads((stamped / "aircraft.json").read_text(encoding="utf-8"))
    assert b["aircraft"] == a["aircraft"]  # seen and seen_pos are differences: the same
    # "now" is the replay's start on the wall clock plus file time.
    assert started < b["now"] - a["now"] < time.time()


def test_run_wall_clock_needs_realtime(tmp_path: Path) -> None:
    # At full speed, file time runs far ahead of the clock it would be stamped with.
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp_path)), "--wall-clock")
    assert result.returncode == 2
    assert "--realtime" in result.stderr


# --- Straight from an RTL-SDR (M8, optional), with a fake dongle ---------------------
# These run `main` in this process with adsb.rtlsdr.open_device replaced, so no test
# ever opens a real dongle, even with one plugged in.


def test_run_help_lists_the_rtlsdr_options() -> None:
    out = run_cli("run", "--help").stdout
    for flag in ("--rtlsdr", "--gain", "--ppm", "--device-index"):
        assert flag in out


def test_a_gain_is_decibels_max_or_auto() -> None:
    # Refused while parsing, before anything is opened.
    assert run_cli("run", "--rtlsdr", "--gain", "loud").returncode == 2


def test_decode_from_the_dongle_prints_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = synthetic_file(tmp_path)
    monkeypatch.setattr(rtlsdr, "open_device", lambda settings: FakeRtlSdr(data=path.read_bytes()))
    assert main(["decode", "--ifile", str(path), "--raw"]) == 0
    from_file = capsys.readouterr().out
    assert main(["decode", "--rtlsdr", "--raw"]) == 0
    assert capsys.readouterr().out == from_file


def test_run_from_the_dongle_tracks_the_same_with_wall_clock_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = one_aircraft_file(tmp_path)
    opened: list[Settings] = []

    def open_device(settings: Settings) -> FakeRtlSdr:
        opened.append(settings)
        return FakeRtlSdr(settings.device_index, data=path.read_bytes())

    monkeypatch.setattr(rtlsdr, "open_device", open_device)
    file_dir, live_dir = tmp_path / "file", tmp_path / "live"
    common = ["--receiver", RECEIVER]
    assert main(["run", "--ifile", str(path), "--json", str(file_dir), *common]) == 0
    started = time.time()
    dongle = ["--rtlsdr", "--gain", "40.2", "--ppm", "-3", "--device-index", "1"]
    assert main(["run", *dongle, "--json", str(live_dir), *common]) == 0
    assert opened == [Settings(device_index=1, gain=40.2, ppm=-3)]
    from_file = json.loads((file_dir / "aircraft.json").read_text(encoding="utf-8"))
    live = json.loads((live_dir / "aircraft.json").read_text(encoding="utf-8"))
    assert live["aircraft"] == from_file["aircraft"]
    assert started - 60 < live["now"] < time.time() + 60  # Unix time, not stream time


def test_run_says_what_to_install_without_pyrtlsdr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "rtlsdr", None)  # as if not installed
    assert main(["run", "--rtlsdr"]) == 1
    assert "pip install -e .[sdr]" in capsys.readouterr().err


# --- Beast binary output (port 30005) -----------------------------------------------


def beast_hexes(data: bytes) -> list[str]:
    """The messages in a Beast stream, read by pyModeS's own Beast reader."""
    from pyModeS.cli._source import _parse_beast_buffer

    frames, remainder = _parse_beast_buffer(data)
    assert remainder == b""
    return [h.upper() for _, h in frames]


def one_aircraft_hexes(path: Path) -> list[str]:
    from adsb.demod_fast import demodulate_chunks
    from adsb.io import read_chunks
    from adsb.message import KnownAddresses, to_hex

    found = demodulate_chunks(read_chunks(path), KnownAddresses())
    return [to_hex(d.message.raw, d.message.nbits) for d in found]


def test_run_help_lists_the_beast_options() -> None:
    out = run_cli("run", "--help").stdout
    for flag in ("--beast", "--beast-port", "--beast-host"):
        assert flag in out


def test_run_writes_beast_frames_to_a_file(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    out = tmp_path / "one.beast"
    result = run_cli("run", "--ifile", str(path), "--beast", str(out))
    assert result.returncode == 0, result.stderr
    assert beast_hexes(out.read_bytes()) == one_aircraft_hexes(path)
    assert len(one_aircraft_hexes(path)) == 4


def test_run_writes_beast_frames_to_standard_output(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    assert (
        run_cli("run", "--ifile", str(path), "--beast", str(tmp_path / "one.beast")).returncode == 0
    )
    command = [sys.executable, "-m", "adsb", "run", "--ifile", str(path), "--beast", "-"]
    result = subprocess.run(command, capture_output=True, timeout=120)  # bytes, as sent
    assert result.returncode == 0, result.stderr
    assert result.stdout == (tmp_path / "one.beast").read_bytes()


@pytest.mark.parametrize(
    "outputs",
    [["--sbs", "-", "--beast", "-"], ["--beast", "-", "--interactive"]],
    ids=["sbs-and-beast", "beast-and-table"],
)
def test_only_one_output_may_use_standard_output(tmp_path: Path, outputs: list[str]) -> None:
    result = run_cli("run", "--ifile", str(one_aircraft_file(tmp_path)), *outputs)
    assert result.returncode == 2
    assert "standard output" in result.stderr


def test_run_serves_beast_frames_on_a_port(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    command = [sys.executable, "-m", "adsb", "run", "--stdin", "--beast-port", "0"]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        match = None
        while match is None:
            line = process.stderr.readline().decode()
            assert line, "no Beast port announced"
            match = re.search(r"Beast output on 127\.0\.0\.1:(\d+)", line)
        with socket.create_connection(("127.0.0.1", int(match.group(1))), timeout=30) as client:
            process.stdin.write(path.read_bytes())
            process.stdin.close()
            data = b""
            while chunk := client.recv(4096):
                data += chunk
        assert process.wait(timeout=60) == 0
    finally:
        process.kill()
        process.stderr.close()
    assert beast_hexes(data) == one_aircraft_hexes(path)


def test_run_reports_a_beast_port_in_use(tmp_path: Path) -> None:
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = str(taken.getsockname()[1])
        path = str(one_aircraft_file(tmp_path))
        result = run_cli("run", "--ifile", path, "--beast-port", port)
    assert result.returncode == 1
    assert "cannot listen" in result.stderr


def test_run_writes_the_country_table_for_the_map(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--json", str(out_dir)]
    assert run_cli(*args).returncode == 0
    table = json.loads((out_dir / "countries.json").read_text(encoding="utf-8"))
    assert len(table) == 207 and table[0] == [0x004000, 0x0047FF, "Zimbabwe", "zw"]
