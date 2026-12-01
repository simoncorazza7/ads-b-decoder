"""`python -m adsb record`: raw samples from the dongle to a file, for replaying
later (docs/hardware/README.md). Tested with the fake dongle, never a real one."""

import json
from pathlib import Path

import numpy as np
import pytest

from adsb import rtlsdr
from adsb.__main__ import main
from adsb.rtlsdr import BLOCK_BYTES, Settings
from tests.test_rtlsdr import FakeRtlSdr

DATA = np.random.default_rng(0).integers(0, 256, 3 * BLOCK_BYTES, dtype=np.uint8).tobytes()


@pytest.fixture
def dongle(monkeypatch: pytest.MonkeyPatch) -> list[Settings]:
    """Replace the dongle with a fake one serving DATA; returns the settings it got."""
    opened: list[Settings] = []

    def open_device(settings: Settings) -> FakeRtlSdr:
        opened.append(settings)
        return FakeRtlSdr(settings.device_index, data=DATA)

    monkeypatch.setattr(rtlsdr, "open_device", open_device)
    return opened


def test_it_records_the_bytes_exactly(tmp_path: Path, dongle: list[Settings]) -> None:
    out = tmp_path / "first.bin"
    args = ["record", "--seconds", "0.1", "--out", str(out), "--gain", "40.2", "--ppm", "2"]
    assert main(args) == 0
    assert out.read_bytes() == DATA[:400_000]  # 0.1 s: 200,000 I/Q pairs
    assert dongle == [Settings(device_index=0, gain=40.2, ppm=2)]


def test_it_writes_the_settings_beside_the_recording(tmp_path: Path, dongle: list) -> None:
    out = tmp_path / "first.bin"
    assert main(["record", "--seconds", "0.1", "--out", str(out)]) == 0
    sidecar = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["center_freq_hz"] == 1_090_000_000
    assert sidecar["sample_rate_hz"] == 2_000_000
    assert (sidecar["gain"], sidecar["ppm"], sidecar["seconds"]) == ("max", 0, 0.1)
    assert sidecar["dropped_blocks"] == 0 and "started" in sidecar


def test_a_short_stream_gives_a_short_recording(tmp_path: Path, dongle: list) -> None:
    out = tmp_path / "first.bin"
    assert main(["record", "--seconds", "60", "--out", str(out)]) == 0
    assert out.read_bytes() == DATA  # the fake ran out first


def test_it_never_overwrites_a_recording(
    tmp_path: Path, dongle: list, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "first.bin"
    out.write_bytes(b"precious")
    assert main(["record", "--seconds", "0.1", "--out", str(out)]) == 1
    assert out.read_bytes() == b"precious" and "exists" in capsys.readouterr().err
    assert dongle == []  # refused before the dongle was opened


def test_without_pyrtlsdr_it_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(__import__("sys").modules, "rtlsdr", None)
    assert main(["record", "--seconds", "1", "--out", str(tmp_path / "x.bin")]) == 1
    assert "pip install -e .[sdr]" in capsys.readouterr().err
