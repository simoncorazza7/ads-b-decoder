"""The golden-list comparison helpers, on made-up data."""

from tests.golden_compare import compare, parse_avr


def test_parse_avr_accepts_both_lengths_and_either_case() -> None:
    lines = [
        "*8d4840d6202cc371c32ce0576098;",
        "  *5D484FDEA248E3;  ",
        "noise",
        "*8D4840D6;",  # wrong length
        "8D4840D6202CC371C32CE0576098",  # no AVR wrapping
    ]
    assert parse_avr(lines) == ["8D4840D6202CC371C32CE0576098", "5D484FDEA248E3"]


def test_compare_counts_repeats() -> None:
    golden = ["A", "A", "B", "C"]
    ours = ["A", "B", "B", "D"]
    result = compare(golden, ours)
    assert (result.total, result.recovered) == (4, 2)
    assert result.missed == ["A", "C"]
    assert result.extra == ["B", "D"]
    assert result.recovered_fraction == 0.5


def test_empty_golden_list_counts_as_fully_recovered() -> None:
    assert compare([], ["A"]).recovered_fraction == 1.0
