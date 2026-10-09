"""Compare our AVR output with a reference decoder's (the M4 golden list)."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

AVR = re.compile(r"^\*([0-9A-Fa-f]{14}|[0-9A-Fa-f]{28});$")


def parse_avr(lines: list[str]) -> list[str]:
    """The uppercase hex of every AVR line (*hex;), ignoring anything else."""
    return [m.group(1).upper() for line in lines if (m := AVR.match(line.strip()))]


def read_avr(path: Path) -> list[str]:
    return parse_avr(path.read_text(encoding="utf-8", errors="replace").splitlines())


@dataclass(frozen=True)
class Comparison:
    total: int  # messages in the golden list
    recovered: int  # of those, how many we also output (counting repeats)
    missed: list[str]  # golden messages we didn't output, with repeats
    extra: list[str]  # messages we output that the golden list doesn't have

    @property
    def recovered_fraction(self) -> float:
        return self.recovered / self.total if self.total else 1.0


def compare(golden: list[str], ours: list[str]) -> Comparison:
    """Multiset comparison: identical messages recur, so each copy counts."""
    g, o = Counter(golden), Counter(ours)
    both = g & o
    return Comparison(
        total=sum(g.values()),
        recovered=sum(both.values()),
        missed=sorted((g - o).elements()),
        extra=sorted((o - g).elements()),
    )
