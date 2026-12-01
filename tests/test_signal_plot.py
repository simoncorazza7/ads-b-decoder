"""docs/signal_plot.py draws from a recording; checked on synthetic files so it
works on the first real one (docs/hardware/README.md)."""

import importlib.util
from pathlib import Path

import pytest

from adsb.demod_fast import demodulate_chunks
from adsb.io import read_chunks, write_iq_file
from adsb.message import KnownAddresses
from tests.test_cli import one_aircraft_file
from tests.test_health import noise

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("signal_plot", ROOT / "docs" / "signal_plot.py")
signal_plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(signal_plot)


def test_it_plots_the_strongest_and_weakest_messages(tmp_path: Path) -> None:
    path = one_aircraft_file(tmp_path)
    out = tmp_path / "plot.png"
    summary = signal_plot.plot(path, out, seconds=5)
    assert out.stat().st_size > 10_000
    found = [d for d in demodulate_chunks(read_chunks(path), KnownAddresses()) if not d.phase]
    assert summary["strongest_dbfs"] == max(d.rssi_dbfs for d in found)
    assert summary["weakest_dbfs"] == min(d.rssi_dbfs for d in found)
    assert summary["clipped_fraction"] == 0.0


def test_a_recording_without_messages_still_plots(tmp_path: Path) -> None:
    path = tmp_path / "noise.bin"
    write_iq_file(path, [noise(400_000, power=50.0)])
    out = tmp_path / "plot.png"
    summary = signal_plot.plot(path, out, seconds=5)
    assert out.is_file() and summary["strongest_dbfs"] is None


@pytest.mark.parametrize("seconds", [0.05, 0.1])
def test_it_reads_only_the_seconds_asked_for(tmp_path: Path, seconds: float) -> None:
    path = tmp_path / "noise.bin"
    write_iq_file(path, [noise(1_000_000, power=50.0)])  # 0.5 s
    assert signal_plot.load(path, seconds).size == 2 * round(seconds * 2_000_000)
