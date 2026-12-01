"""Receiver health, `python -m adsb check` (docs/hardware/README.md): the numbers
measured from the raw samples, the hints, and the command on synthetic files."""

import math
from pathlib import Path

import numpy as np
import pytest

from adsb.__main__ import main
from adsb.health import Health, SampleStats, hints
from adsb.io import Chunk, read_chunks, to_uint8_iq, write_iq_file
from tests.test_cli import one_aircraft_file

FULL_SCALE_POWER = 127.5**2


def noise(n: int, power: float, seed: int = 0) -> np.ndarray:
    """Complex Gaussian noise with the given mean power (counts squared)."""
    rng = np.random.default_rng(seed)
    sigma = math.sqrt(power / 2)
    return (rng.normal(0, sigma, n) + 1j * rng.normal(0, sigma, n)).astype(np.complex64)


def test_the_noise_floor_is_the_mean_noise_power_in_dbfs() -> None:
    stats = SampleStats()
    samples = noise(200_000, power=50.0)
    stats.add(Chunk(0, samples, 0, samples.size))
    assert stats.noise_floor_dbfs == pytest.approx(10 * math.log10(50 / FULL_SCALE_POWER), abs=0.1)


def test_messages_hardly_move_the_noise_floor() -> None:
    # A few percent of loud samples (the messages) leave the median, and so the floor, alone.
    samples = noise(200_000, power=50.0)
    samples[::40] = 120  # 2.5% of samples near full scale
    stats = SampleStats()
    stats.add(Chunk(0, samples, 0, samples.size))
    assert stats.noise_floor_dbfs == pytest.approx(10 * math.log10(50 / FULL_SCALE_POWER), abs=0.3)


def test_clipped_samples_are_counted_once_in_the_owned_range() -> None:
    samples = np.zeros(100, dtype=np.complex64)
    samples[[5, 50, 51, 95]] = [127.5 + 0j, -127.5 + 0j, 3 + 127.5j, 127.5]  # byte 255 or 0
    stats = SampleStats()
    stats.add(Chunk(0, samples, 10, 90))  # samples 10-89 are this chunk's own
    assert (stats.samples, stats.clipped) == (80, 2)


def test_a_file_read_in_chunks_is_counted_exactly_once(tmp_path: Path) -> None:
    samples = noise(3 * (1 << 20) + 12_345, power=50.0)
    path = tmp_path / "noise.bin"
    write_iq_file(path, [samples])
    stats = SampleStats()
    for chunk in read_chunks(path):
        stats.add(chunk)
    raw = to_uint8_iq(samples)
    assert stats.samples == samples.size
    assert stats.clipped == int(np.count_nonzero((raw[0::2] % 255 == 0) | (raw[1::2] % 255 == 0)))


def healthy(**changes) -> Health:
    values = dict(
        seconds=30.0,
        noise_floor_dbfs=-28.0,
        clipped_fraction=0.0,
        messages=2_400,
        corrected=100,
        by_df={17: 1_500, 11: 900},
        rssi_dbfs=[-30.0, -20.0, -10.0],
        aircraft=25,
        placed=20,
        farthest=None,
    )
    values.update(changes)
    return Health(**values)


def test_a_healthy_receiver_gets_no_hints() -> None:
    assert hints(healthy()) == []


@pytest.mark.parametrize(
    ("changes", "hint"),
    [
        (
            {"messages": 0, "corrected": 0, "by_df": {}, "rssi_dbfs": [], "aircraft": 0},
            "No messages",
        ),
        ({"clipped_fraction": 0.004}, "clip"),
        ({"rssi_dbfs": [-1.0] * 10 + [-20.0] * 90}, "strong"),
        ({"noise_floor_dbfs": -45.0}, "very quiet"),
    ],
    ids=["silent", "clipping", "too-strong", "too-quiet"],
)
def test_what_each_hint_is_for(changes: dict, hint: str) -> None:
    (only,) = hints(healthy(**changes))
    assert hint in only


# --- The command, on synthetic files -----------------------------------------------


def check(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    assert main(["check", *args]) == 0
    return capsys.readouterr().out


def test_check_reports_a_good_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = check(capsys, "--ifile", str(one_aircraft_file(tmp_path)), "--receiver", "52.0,4.5")
    assert "4 messages" in out and "DF17 4" in out
    assert "1 aircraft, 1 with a position, the farthest 21 NM" in out
    assert "0.000% of samples clipped" in out
    assert "No problems seen" in out


def test_check_flags_an_overloaded_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    messages = tmp_path / "msgs.txt"
    messages.write_text("8D4840D6202CC371C32CE0576098\n" * 200, encoding="utf-8")
    loud = tmp_path / "loud.bin"
    main(["synth", "--messages", str(messages), "--snr", "45", "--out", str(loud)])
    capsys.readouterr()
    out = check(capsys, "--ifile", str(loud))
    assert "clip" in out and "--gain" in out


def test_check_flags_silence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    quiet = tmp_path / "noise.bin"
    write_iq_file(quiet, [noise(2_000_000, power=50.0)])
    out = check(capsys, "--ifile", str(quiet))
    assert "0 messages" in out and "No messages" in out


def test_check_stops_after_the_seconds_asked_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    long = tmp_path / "noise.bin"
    write_iq_file(long, [noise(6_000_000, power=50.0)])  # 3 s
    out = check(capsys, "--ifile", str(long), "--seconds", "1")
    assert "1.0 s of signal" in out


def test_check_can_report_as_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # For docs/gain_sweep.py, which runs `check` at each gain.
    import json

    path = str(one_aircraft_file(tmp_path))
    data = json.loads(check(capsys, "--ifile", path, "--json", "--receiver", "52.0,4.5"))
    assert data["messages"] == 4 and data["by_df"] == {"17": 4}
    assert data["clipped_fraction"] == 0.0 and data["strong_fraction"] == 0.0
    assert data["hints"] == [] and round(data["farthest_nm"]) == 21
    assert data["messages_per_minute"] == pytest.approx(60 * 4 / data["seconds"])
