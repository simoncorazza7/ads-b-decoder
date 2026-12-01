"""docs/gain_sweep.py's pick, checked before there is a dongle to sweep: it must
read `check --json`, add up its passes, and choose as its docstring says."""

import importlib.util
import json
from pathlib import Path

import pytest

from adsb.__main__ import main
from tests.test_cli import one_aircraft_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gain_sweep", ROOT / "docs" / "gain_sweep.py")
gain_sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gain_sweep)


def step(gain: float, messages: int, clipped: float = 0.0, strong: float = 0.0) -> dict:
    run = {
        "seconds": 20.0,
        "messages": messages,
        "aircraft": 10,
        "noise_floor_dbfs": -28.0,
        "clipped_fraction": clipped,
        "strong_fraction": strong,
    }
    return gain_sweep.combine(gain, [run])


def test_it_reads_what_check_prints(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--ifile", str(one_aircraft_file(tmp_path)), "--json"]) == 0
    run = json.loads(capsys.readouterr().out)
    combined = gain_sweep.combine(40.2, [run, run])
    assert combined["messages"] == 8 and combined["seconds"] == pytest.approx(2 * run["seconds"])


def test_passes_add_up() -> None:
    a = {**step(40.2, 100), "strong_fraction": 0.1}
    b = {**step(40.2, 300), "strong_fraction": 0.0}
    combined = gain_sweep.combine(40.2, [a, b])
    assert (combined["messages"], combined["seconds"]) == (400, 40.0)
    assert combined["messages_per_minute"] == 600
    assert combined["strong_fraction"] == pytest.approx(10 / 400)  # weighted by messages


def test_the_pick_is_the_most_messages_without_overload() -> None:
    steps = [
        step(49.6, 900, clipped=0.01),  # most messages, but clipping
        step(44.5, 800, strong=0.2),  # too many strong messages
        step(40.2, 700),
        step(36.4, 650),
    ]
    assert gain_sweep.recommend(steps)[0] == 40.2


def test_a_tie_goes_to_the_lower_gain() -> None:
    assert gain_sweep.recommend([step(44.5, 700), step(40.2, 700)])[0] == 40.2


def test_if_every_gain_overloads_the_pick_clips_least() -> None:
    steps = [step(49.6, 900, clipped=0.05), step(29.7, 300, clipped=0.002)]
    gain, why = gain_sweep.recommend(steps)
    assert gain == 29.7 and "filter" in why


def test_the_report_marks_overload() -> None:
    steps = [step(49.6, 900, clipped=0.01), step(40.2, 700)]
    text = gain_sweep.report(steps, gain_sweep.recommend(steps), settings="test")
    assert "**Use `--gain 40.2`:**" in text
    rows = [line for line in text.splitlines() if line.startswith("| 49.6")]
    assert rows and rows[0].endswith("| yes |")
