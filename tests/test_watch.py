"""The watchlist (`run --watch FILE`): say when an aircraft worth a look is heard,
by address, callsign, registration, type, operator, country, squawk or the
aircraft database's flags."""

from pathlib import Path

import pytest

from adsb.aircraftdb import AircraftInfo
from adsb.countries import AddressBlocks
from adsb.tracker import NON_ICAO, Aircraft, Fix
from adsb.watch import Watcher, Watchlist, WatchlistError, alert_text
from tests.test_cli import one_aircraft_file, run_cli

KLM = AircraftInfo("PH-BXA", "B738", 0, "BOEING 737-800", "1999", "KLM Royal Dutch Airlines")
NAVY = AircraftInfo("166693", "P8", 1, "BOEING P-8 Poseidon", "", "United States Navy")


def aircraft(key: int = 0x4840D6, info: AircraftInfo | None = KLM, **fields: object) -> Aircraft:
    a = Aircraft(key=key, last_seen_s=10.0, callsign="KLM1023", **fields)
    a.info = info
    return a


def matching(rules: str, a: Aircraft) -> list[str]:
    return [rule.text for rule in Watchlist.parse(rules).matches(a, AddressBlocks.load())]


@pytest.mark.parametrize(
    "rule",
    [
        "hex 4840d6",
        "hex 4840D*",
        "flight KLM*",
        "flight klm1023",  # case doesn't matter
        "reg PH-*",
        "type B73?",
        'desc "*737*"',
        'operator "KLM *"',
        "country Netherlands",
        "type B738 flight KLM*",  # every condition on a line must hold
    ],
)
def test_a_rule_matches_its_aircraft(rule: str) -> None:
    assert matching(rule, aircraft()) == [rule]


@pytest.mark.parametrize(
    "rule",
    [
        "hex 4840d7",
        "flight DLH*",
        "reg D-*",
        "type A388",
        "country Germany",
        "military",
        "type B738 flight DLH*",
        "squawk 7700",
    ],
)
def test_a_rule_passes_over_other_aircraft(rule: str) -> None:
    assert matching(rule, aircraft()) == []


def test_flags_squawks_and_what_the_database_doesnt_know() -> None:
    navy = aircraft(0xAE1234, NAVY, squawk="7700")
    assert matching("military\nsquawk 7[567]00\ninteresting", navy) == [
        "military",
        "squawk 7[567]00",
    ]
    unknown = aircraft(info=None)
    assert matching("type *\nreg *\nflight KLM*", unknown) == ["flight KLM*"]
    non_icao = aircraft(0x4840D6 | NON_ICAO, info=None)
    assert matching("hex 4840d6\ncountry Netherlands", non_icao) == ["hex 4840d6"]


def test_the_file_has_comments_quotes_and_blank_lines() -> None:
    rules = Watchlist.parse(
        '# what to look out for\n\ntype A388   # the big one\noperator "Air Canada"\n'
    )
    assert [r.text for r in rules.rules] == ["type A388", 'operator "Air Canada"']


@pytest.mark.parametrize(
    ("text", "complaint"),
    [
        ("type", "line 1: type needs a pattern"),
        ("# fine\nsize large", "line 2: unknown field 'size'"),
        ('operator "unclosed', "line 1:"),
        ("military yes", "line 1: unknown field 'yes'"),
    ],
)
def test_a_bad_line_is_reported_with_its_number(text: str, complaint: str) -> None:
    with pytest.raises(WatchlistError, match=complaint):
        Watchlist.parse(text)


def test_each_rule_alerts_once_per_visit() -> None:
    watcher = Watcher(Watchlist.parse("flight KLM*\nsquawk 7700"))
    a = aircraft()
    assert [r.text for _, r in watcher.check([a])] == ["flight KLM*"]
    assert watcher.check([a]) == []  # still here: once is enough
    a.squawk = "7700"
    assert [r.text for _, r in watcher.check([a])] == ["squawk 7700"]  # a new match
    assert watcher.check([]) == []  # gone, so forgotten
    assert [r.text for _, r in watcher.check([aircraft()])] == ["flight KLM*"]  # back again
    back = aircraft()  # heard again after expiry: a new visit, even without a gap
    assert [r.text for _, r in watcher.check([back])] == ["flight KLM*"]


def test_the_alert_says_who_where_and_why() -> None:
    a = aircraft(alt_baro_ft=37000, squawk="1000")
    a.position = Fix(52.5, 4.5, 10.0)
    rule = Watchlist.parse("type B738").rules[0]
    text = alert_text(a, rule, when="12:00:05", receiver=(52.0, 4.5))
    for part in (
        "12:00:05",
        "KLM1023",
        "PH-BXA",
        "BOEING 737-800 (B738)",
        "4840d6",
        "37,000 ft",
        "30.0 NM",
        "type B738",
    ):
        assert part in text, part


def test_run_alerts_on_stderr(tmp_path: Path) -> None:
    watchlist = tmp_path / "watch.txt"
    watchlist.write_text("flight KLM*\nhex 3c4acf\n", encoding="utf-8")
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--watch", str(watchlist)]
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    alerts = [line for line in result.stderr.splitlines() if "watch:" in line]
    assert len(alerts) == 1 and "KLM1023" in alerts[0] and "flight KLM*" in alerts[0]


def test_run_refuses_a_bad_watchlist(tmp_path: Path) -> None:
    watchlist = tmp_path / "watch.txt"
    watchlist.write_text("colour red\n", encoding="utf-8")
    args = ["run", "--ifile", str(one_aircraft_file(tmp_path)), "--watch", str(watchlist)]
    result = run_cli(*args)
    assert result.returncode == 2 and "line 1: unknown field 'colour'" in result.stderr


def test_the_example_watchlist_reads() -> None:
    example = Path(__file__).resolve().parents[1] / "watchlist.example.txt"
    assert len(Watchlist.load(example).rules) >= 5
