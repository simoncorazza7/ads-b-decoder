"""antirez's dump1090's /data.json, for programs written for the original
dump1090 (stretch goal 7).

Its layout is checked against antirez's own output for modes1.bin
(tests/golden/modes1_antirez_data.json). Two values differ there, and each is
traced to the message it came from: antirez's speed omits the "- 1 kt" of each
velocity field, and with both CPR frames stamped in the same millisecond it
reports the odd frame's position although the even one is newer.
"""

import json
import math
import re
from pathlib import Path

import pytest

from adsb.bits import me_bits
from adsb.decode import decode_message
from adsb.decode.position import cpr_global
from adsb.demod import Demodulated
from adsb.demod_fast import demodulate_chunks
from adsb.encode import encode_all_call, encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.encode.velocity import ground_velocity_me
from adsb.io import read_chunks
from adsb.message import KnownAddresses, check_message, from_hex
from adsb.output import legacy_data_json
from adsb.tracker import NON_ICAO, Tracker, replay

ROOT = Path(__file__).resolve().parents[1]
MODES1 = ROOT / "data" / "modes1.bin"
GOLDEN = ROOT / "tests" / "golden" / "modes1_antirez_data.json"
# modes1.bin's last airborne velocity and last CPR pair, from 4D2023. The even
# frame is the newer of the pair.
LAST_VELOCITY = "8D4D202399108CAB287014ABB53C"
LAST_ODD = "8D4D2023586B543CB98A1FAF2586"
LAST_EVEN = "8D4D2023586990A3359E5A546080"


def feed(tracker: Tracker, msg: int, t_s: float, nbits: int = 112) -> None:
    message = check_message(msg, nbits, frozenset())
    assert message is not None
    d = Demodulated(round(t_s * 2e6), 0.0, t_s, message, -20.0, 10.0)
    tracker.update(d, decode_message(message))


def fly(tracker: Tracker, icao: int, t_s: float, *, lat: float = 52.3, v_e_n=(-8, -159)) -> None:
    """Identification, velocity and a position pair from `icao`, starting at t_s."""
    feed(tracker, encode_extended_squitter(icao, identification_me("KLM1023", tc=4)), t_s)
    feed(
        tracker,
        encode_extended_squitter(icao, ground_velocity_me(*v_e_n, vrate_fpm=None)),
        t_s + 0.1,
    )
    for i, odd in enumerate((False, True)):
        me = airborne_position_me(lat, 4.8, 38_000, odd=odd)
        feed(tracker, encode_extended_squitter(icao, me), t_s + 0.2 + 0.1 * i)


def antirez_whole_degrees(v_e: float, v_n: float) -> int:
    """antirez's track from the velocity components: atan2 in degrees, cut to an
    int by C (toward zero), then 360 added if negative (decodeModesMessage)."""
    heading = int(math.atan2(v_e, v_n) * 360 / (2 * math.pi))
    return heading + 360 if heading < 0 else heading


def test_no_aircraft_with_a_position_is_an_empty_list() -> None:
    tracker = Tracker()
    feed(tracker, encode_all_call(0x4840D6), 1.0, nbits=56)  # heard, but no position
    assert legacy_data_json(tracker) == "[\n]\n"  # as antirez writes it


def test_an_aircraft_is_written_as_antirez_writes_it() -> None:
    tracker = Tracker()
    fly(tracker, 0x4840D6, 1.0)
    fix = tracker.aircraft[0x4840D6].position
    assert fix is not None
    assert legacy_data_json(tracker) == (
        f'[\n{{"hex":"4840d6", "flight":"KLM1023 ", "lat":{fix.lat_deg:f}, '
        f'"lon":{fix.lon_deg:f}, "altitude":38000, "track":183, "speed":159}}\n]\n'
    )


def test_newest_aircraft_first_and_only_those_with_a_position() -> None:
    tracker = Tracker()
    fly(tracker, 0x111111, 1.0)
    feed(tracker, encode_all_call(0x222222), 2.0, nbits=56)  # no position
    fly(tracker, 0x333333, 3.0, lat=52.4)
    # DF18 with CF 1: not an ICAO address, which antirez's six hex digits can't show
    for i, odd in enumerate((False, True)):
        me = airborne_position_me(52.5, 4.8, 9_000, odd=odd)
        feed(tracker, encode_extended_squitter(0x444444, me, df=18, ca=1), 4.0 + 0.1 * i)
    assert tracker.aircraft[NON_ICAO | 0x444444].position is not None
    data = json.loads(legacy_data_json(tracker))
    assert [a["hex"] for a in data] == ["333333", "111111"]


@pytest.mark.parametrize(
    ("v_e", "v_n"),
    [(0, 100), (100, 0), (0, -100), (-100, 0), (-8, -159), (8, -159), (-1, 500), (300, 1)],
)
def test_track_and_speed_are_cut_to_whole_numbers_as_c_does(v_e: int, v_n: int) -> None:
    # (-1, 500) is 359.89 degrees: C's cut gives 0, where rounding would give 360.
    tracker = Tracker()
    fly(tracker, 0x4840D6, 1.0, v_e_n=(v_e, v_n))
    (a,) = json.loads(legacy_data_json(tracker))
    assert a["track"] == antirez_whole_degrees(v_e, v_n)
    assert a["speed"] == int(math.hypot(v_e, v_n))


def test_an_aircraft_without_callsign_altitude_or_speed_has_antirez_defaults() -> None:
    tracker = Tracker()
    for i, odd in enumerate((False, True)):
        me = airborne_position_me(52.3, 4.8, None, odd=odd)
        feed(tracker, encode_extended_squitter(0x4840D6, me), 1.0 + 0.1 * i)
    (a,) = json.loads(legacy_data_json(tracker))
    assert (a["flight"], a["altitude"], a["track"], a["speed"]) == ("", 0, 0, 0)


# --- Against antirez's own /data.json for modes1.bin --------------------------------


@pytest.fixture(scope="module")
def ours() -> str:
    if not MODES1.is_file():
        pytest.fail("data/modes1.bin is missing; fetch it as data/README.md describes")
    tracker = Tracker()
    events = demodulate_chunks(read_chunks(MODES1), KnownAddresses(), progress=True)
    replay(events, tracker, interval_s=1.0, on_snapshot=lambda now: None)
    return legacy_data_json(tracker)


def test_modes1_is_laid_out_exactly_as_antirez_lays_it_out(ours: str) -> None:
    golden = GOLDEN.read_text(encoding="utf-8")

    def shape(text: str) -> str:
        return re.sub(r"-?\d+(\.\d+)?", "N", text)

    assert shape(ours) == shape(golden)


def test_modes1_agrees_with_antirez_but_for_its_speed_and_pair_order(ours: str) -> None:
    (a,) = json.loads(ours)
    (b,) = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for key in ("hex", "flight", "altitude", "track"):
        assert a[key] == b[key], key

    # Speed: antirez takes each velocity field as it is; the field is speed + 1 kt.
    v = int(LAST_VELOCITY, 16)
    raw_e, raw_n = me_bits(v, 15, 24), me_bits(v, 26, 35)
    assert b["speed"] == int(math.hypot(raw_e, raw_n))
    velocity = decode_message(check_message(*from_hex(LAST_VELOCITY), frozenset()))
    assert a["speed"] == int(velocity.gs_kt)
    assert (a["speed"], b["speed"]) == (371, 372)

    # Position: the same pair, but antirez's "even newer?" test sees two frames
    # stamped in the same millisecond, so the odd frame decides; ours, the newer.
    def cpr(h: str) -> tuple[int, int]:
        return me_bits(int(h, 16), 23, 39), me_bits(int(h, 16), 40, 56)

    odd_decides = cpr_global(cpr(LAST_EVEN), cpr(LAST_ODD), odd_newer=True)
    even_decides = cpr_global(cpr(LAST_EVEN), cpr(LAST_ODD), odd_newer=False)
    assert odd_decides is not None and even_decides is not None
    assert (f"{b['lat']:f}", f"{b['lon']:f}") == tuple(f"{x:f}" for x in odd_decides)
    assert (f"{a['lat']:f}", f"{a['lon']:f}") == tuple(f"{x:f}" for x in even_decides)


def test_an_aircraft_on_the_ground_is_at_altitude_0() -> None:
    # As antirez sets it for a surface position.
    from adsb.encode.surface import surface_position_me

    tracker = Tracker(receiver=(52.0, 4.5))
    fly(tracker, 0x4840D6, 1.0)  # 38,000 ft
    for i, odd in enumerate((False, True)):
        me = surface_position_me(52.3105, 4.7683, odd=odd, gs_kt=12.0, track_deg=90.0)
        feed(tracker, encode_extended_squitter(0x4840D6, me, ca=4), 30.0 + i)
    (a,) = json.loads(legacy_data_json(tracker))
    assert (a["altitude"], a["speed"], a["track"]) == (0, 12, 90)
