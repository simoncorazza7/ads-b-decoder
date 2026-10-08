"""The CLI entry point: `python -m adsb` and its subcommand stubs."""

import subprocess
import sys

import pytest

SUBCOMMANDS = {"decode": "M4", "run": "M5", "synth": "M3", "serve": "M7"}


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "adsb", *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_help_exits_zero_and_lists_subcommands() -> None:
    result = run_cli("--help")
    assert result.returncode == 0, result.stderr
    for name in SUBCOMMANDS:
        assert name in result.stdout


def test_no_arguments_prints_usage_and_fails() -> None:
    result = run_cli()
    assert result.returncode != 0
    assert "usage" in (result.stdout + result.stderr).lower()


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_subcommand_help_exits_zero(name: str) -> None:
    result = run_cli(name, "--help")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("name", "milestone"), SUBCOMMANDS.items())
def test_stub_says_which_milestone_builds_it(name: str, milestone: str) -> None:
    result = run_cli(name)
    assert result.returncode == 1
    assert "not implemented" in result.stderr
    assert milestone in result.stderr
