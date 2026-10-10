"""docs/m8_live.py's verdict on M8's live hour, checked before there is a dongle to
run it with: it must read `run`'s own status lines, and judge them as agreed."""

import importlib.util
from pathlib import Path

import pytest

from adsb.output import LiveMonitor
from adsb.tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m8_live", ROOT / "docs" / "m8_live.py")
m8_live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8_live)


def minute(messages: int) -> "m8_live.Minute":
    return m8_live.Minute("12:00:00", messages, 20, 18, 0.3, 150, 0)


def test_it_reads_the_status_line_run_prints() -> None:
    clock = iter([1060.4])
    monitor = LiveMonitor(
        epoch_s=1000.0,
        clock=lambda: next(clock),
        memory_mb=lambda: 151.2,
        dropped_blocks=lambda: 2,
    )
    (line,) = monitor.lines(Tracker(), 60.0)
    parsed = m8_live.parse_status(line)
    assert parsed is not None
    assert (parsed.messages, parsed.aircraft, parsed.placed) == (0, 0, 0)
    assert (parsed.behind_s, parsed.memory_mb, parsed.dropped_blocks) == (0.4, 151, 2)


def test_a_status_line_without_memory_or_drops_still_reads() -> None:
    line = (
        "adsb run: 12:01:00 812 messages in the last 60 s, 9 aircraft (7 with a position),"
        " 0.2 s behind"
    )
    parsed = m8_live.parse_status(line)
    assert parsed is not None and parsed.messages == 812
    assert (parsed.memory_mb, parsed.dropped_blocks) == (None, None)


def test_a_steady_hour_passes() -> None:
    # Traffic thins out over the hour, but never falls off a cliff.
    hour = [minute(1500 - 15 * i) for i in range(60)]
    assert m8_live.verdict(hour, wanted=60, survived=True) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda hour: hour, "stopped before the time was up"),  # survived=False below
        (lambda hour: hour[:-1], "only 59 of 60 minutes"),
        (lambda hour: hour[:30] + [minute(0)] + hour[31:], "no messages in minute 31"),
        (lambda hour: hour[:30] + [minute(300)] + hour[31:], "minute 31 below a quarter"),
    ],
    ids=["crash", "missing-minute", "silent-minute", "cliff"],
)
def test_what_fails_the_hour(change, problem: str) -> None:
    hour = change([minute(1500) for _ in range(60)])
    survived = problem != "stopped before the time was up"
    problems = m8_live.verdict(hour, wanted=60, survived=survived)
    assert len(problems) == 1 and problem in problems[0]
