"""Receiver statistics: dump1090-fa's stats.json (net_io.c appendStatsJson and
README-json.md), from what the demodulator, the tracker and the run count."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from adsb.decode import decode_message
from adsb.demod import Demodulated
from adsb.encode import encode_all_call, encode_extended_squitter
from adsb.encode.ident import identification_me
from adsb.encode.position import airborne_position_me
from adsb.encode.surface import surface_position_me
from adsb.io import Chunk
from adsb.message import check_message
from adsb.stats import CpuMeter, Period, ReceiverStats, SampleMeter, period_json
from adsb.tracker import Tracker
from tests.test_cli import run_cli, synthetic_file

ICAO = 0x4840D6
HOME = (52.0, 4.5)  # a public test location
NEAR = (52.30, 4.80)  # about 21 NM from HOME
FAR = (52.30, 5.90)  # about 40 NM east of NEAR


def demodulated(msg: int, t_s: float, nbits: int = 112, rssi: float = -20.0) -> Demodulated:
    message = check_message(msg, nbits, frozenset({ICAO}))
    assert message is not None
    return Demodulated(round(t_s * 2e6), 0.0, t_s, message, rssi, 10.0)


def feed(tracker: Tracker, msg: int, t_s: float, nbits: int = 112) -> None:
    d = demodulated(msg, t_s, nbits)
    tracker.update(d, decode_message(d.message))


def position(lat: float, lon: float, *, odd: bool, icao: int = ICAO) -> int:
    return encode_extended_squitter(icao, airborne_position_me(lat, lon, 38000, odd=odd))


def cpr(tracker: Tracker) -> dict[str, int]:
    return {k: v for k, v in tracker.stats.items() if k.startswith("cpr_") and v}


# --- What the tracker counts: dump1090-fa's cpr and tracks -------------------------


def test_a_pair_gives_a_global_fix_after_a_frame_with_nothing_to_decode_against() -> None:
    tracker = Tracker()
    feed(tracker, position(*NEAR, odd=False), 1.0)  # no pair, no reference: local skipped
    feed(tracker, position(*NEAR, odd=True), 1.5)
    assert cpr(tracker) == {"cpr_airborne": 2, "cpr_local_skipped": 1, "cpr_global_ok": 1}


def test_a_lone_frame_decodes_against_the_last_fix_or_the_receiver() -> None:
    tracker = Tracker(receiver=HOME)
    feed(tracker, position(*NEAR, odd=False), 1.0)
    feed(tracker, position(*NEAR, odd=True), 1.5)
    feed(tracker, position(*NEAR, odd=False), 12.0)  # the odd frame is too old to pair
    feed(tracker, position(*NEAR, odd=True), 45.0)  # and now the last fix is too
    counts = cpr(tracker)
    assert counts["cpr_local_ok"] == 2
    assert counts["cpr_local_aircraft_relative"] == counts["cpr_local_receiver_relative"] == 1


def test_fixes_out_of_range_are_global_bad() -> None:
    tracker = Tracker(receiver=HOME, max_range_nm=10)
    feed(tracker, position(*NEAR, odd=False), 1.0)
    feed(tracker, position(*NEAR, odd=True), 1.5)
    assert cpr(tracker)["cpr_global_bad"] == cpr(tracker)["cpr_global_range"] == 1


def test_fixes_too_far_to_reach_fail_the_speed_check() -> None:
    tracker = Tracker()
    feed(tracker, position(*NEAR, odd=False), 1.0)
    feed(tracker, position(*NEAR, odd=True), 1.5)
    # 40 NM in under 20 s: the even frame decodes against the last fix, the odd
    # one pairs with it; both are refused.
    feed(tracker, position(*FAR, odd=False), 20.0)
    feed(tracker, position(*FAR, odd=True), 20.5)
    counts = cpr(tracker)
    assert (counts["cpr_local_speed"], counts["cpr_global_speed"]) == (1, 1)
    assert counts["cpr_global_bad"] == 1 and counts["cpr_local_skipped"] == 2


def test_a_surface_pair_with_no_reference_is_skipped() -> None:
    tracker = Tracker()  # no receiver, no last fix: nothing to choose among the answers
    feed(tracker, encode_extended_squitter(ICAO, surface_position_me(*NEAR, odd=False)), 1.0)
    feed(tracker, encode_extended_squitter(ICAO, surface_position_me(*NEAR, odd=True)), 1.5)
    assert cpr(tracker) == {"cpr_surface": 2, "cpr_global_skipped": 1, "cpr_local_skipped": 2}


def test_tracks_count_as_dump1090_fa_counts_them() -> None:
    # A track is reliable after 2 clean DF17s, 3 clean DF11s with IID 0, or any 5
    # messages; when it expires, it counts as single-message and as unreliable.
    tracker = Tracker()
    ident = identification_me("KLM1023", tc=4, category=3)
    feed(tracker, encode_extended_squitter(0x000001, ident), 1.0)  # one DF17
    for t in (1.0, 2.0):
        feed(tracker, encode_extended_squitter(0x000002, ident), t)  # two DF17s
    for t in (1.0, 2.0, 3.0):
        feed(tracker, encode_all_call(0x000003), t, nbits=56)  # three DF11s
    for t in (1.0, 2.0):
        feed(tracker, encode_all_call(0x000004), t, nbits=56)  # two DF11s
    assert tracker.stats["tracks_all"] == 4
    tracker.expire(100.0)
    assert not tracker.aircraft
    assert tracker.stats["tracks_single_message"] == 1
    assert tracker.stats["tracks_unreliable"] == 2  # 000001 and 000004


# --- Periods ------------------------------------------------------------------------


def test_a_period_in_dump1090_fas_order_and_formats() -> None:
    counts = Counter(
        samples_processed=2_000_000,
        preambles=50,
        bad=30,
        unknown_icao=10,
        accepted_0=9,
        accepted_1=1,
        signal_power_sum=0.1 + 0.01,
        signals=2,
        strong_signals=0,
        noise_power_sum=2 * 10**-3.25,
        noise_chunks=2,
        cpr_airborne=4,
        cpr_global_ok=1,
        cpu_demod_s=1.2345,
        cpu_reader_s=0.01,
        cpu_background_s=0.5,
        tracks_all=3,
        messages=10,
        df_17=8,
        df_11=2,
    )
    period = Period(10.0, 70.0, counts, peak_power=0.1)
    data = period_json(period, epoch_s=1_000.0, gain_db=49.6)
    assert list(data) == [
        "start",
        "end",
        "local",
        "cpr",
        "altitude_suppressed",
        "cpu",
        "tracks",
        "messages",
        "messages_by_df",
    ]
    assert (data["start"], data["end"]) == (1010.0, 1070.0)
    local = data["local"]
    assert list(local) == [
        "samples_processed",
        "samples_dropped",
        "modeac",
        "modes",
        "bad",
        "unknown_icao",
        "accepted",
        "signal",
        "noise",
        "peak_signal",
        "strong_signals",
        "gain_db",
    ]
    assert (local["samples_processed"], local["modeac"], local["modes"]) == (2_000_000, 0, 50)
    assert (local["bad"], local["unknown_icao"], local["accepted"]) == (30, 10, [9, 1])
    assert local["signal"] == round(10 * math.log10(0.055), 1) == -12.6  # the mean power
    assert (local["noise"], local["peak_signal"], local["gain_db"]) == (-32.5, -10.0, 49.6)
    assert list(data["cpr"]) == [
        "surface",
        "airborne",
        "global_ok",
        "global_bad",
        "global_range",
        "global_speed",
        "global_skipped",
        "local_ok",
        "local_aircraft_relative",
        "local_receiver_relative",
        "local_skipped",
        "local_range",
        "local_speed",
        "filtered",
    ]
    assert (data["cpr"]["airborne"], data["cpr"]["global_ok"], data["cpr"]["surface"]) == (4, 1, 0)
    assert data["cpu"] == {"demod": 1234, "reader": 10, "background": 500}  # whole ms
    assert data["tracks"] == {"all": 3, "single_message": 0, "unreliable": 0}
    assert data["messages"] == 10 and len(data["messages_by_df"]) == 32
    assert (data["messages_by_df"][17], data["messages_by_df"][11]) == (8, 2)


def test_an_empty_period_leaves_out_signal_noise_and_peak() -> None:
    data = period_json(Period(0.0, 0.0), epoch_s=0.0, gain_db=None)
    assert "signal" not in data["local"] and "noise" not in data["local"]
    assert "peak_signal" not in data["local"] and "gain_db" not in data["local"]
    assert data["local"]["accepted"] == [0, 0]


def test_minutes_roll_into_last1min_last5min_last15min_and_total() -> None:
    totals = Counter()
    stats = ReceiverStats(lambda: totals)
    for second in range(1, 7 * 60 + 31):
        totals["samples_processed"] += 2_000_000  # a cumulative count, taken at each snapshot
        stats.message(demodulated(encode_all_call(ICAO), second - 0.5, nbits=56, rssi=-10.0))
        stats.update(float(second))
    data = stats.to_json()
    assert list(data) == ["latest", "last1min", "last5min", "last15min", "total"]
    assert (data["latest"]["start"], data["latest"]["end"]) == (420.0, 450.0)
    assert data["latest"]["messages"] == 30
    assert (data["last1min"]["start"], data["last1min"]["end"]) == (360.0, 420.0)
    assert data["last1min"]["messages"] == 60
    assert data["last1min"]["local"]["samples_processed"] == 60 * 2_000_000
    assert (data["last5min"]["start"], data["last5min"]["messages"]) == (120.0, 300)
    assert (data["last15min"]["start"], data["last15min"]["messages"]) == (0.0, 420)
    assert (data["total"]["start"], data["total"]["end"]) == (0.0, 450.0)
    assert data["total"]["messages"] == 450
    assert data["total"]["local"]["accepted"] == [450, 0]
    assert data["total"]["local"]["strong_signals"] == 0  # -10 dBFS isn't above -3
    assert data["total"]["messages_by_df"][11] == 450


def test_before_the_first_minute_the_minute_periods_are_empty() -> None:
    stats = ReceiverStats(Counter, start_s=0.0)
    stats.update(30.0)
    data = stats.to_json(epoch_s=1_700_000_000.0)
    assert (data["last1min"]["start"], data["last1min"]["end"]) == (1_700_000_000.0,) * 2
    assert data["last1min"]["messages"] == 0
    assert data["total"]["end"] == 1_700_000_030.0


def test_strong_signals_are_above_minus_3_dbfs() -> None:
    stats = ReceiverStats(Counter)
    for rssi in (-2.0, -3.0, -20.0):
        stats.message(demodulated(encode_all_call(ICAO), 0.5, nbits=56, rssi=rssi))
    stats.update(1.0)
    local = stats.to_json()["latest"]["local"]
    assert (local["strong_signals"], local["peak_signal"]) == (1, -2.0)


# --- The meters -----------------------------------------------------------------------


def test_sample_meter_counts_each_owned_sample_once_and_the_noise() -> None:
    rng = np.random.default_rng(1)
    noise = (rng.normal(0, 10, 4000) + 1j * rng.normal(0, 10, 4000)).astype(np.complex64)
    meter = SampleMeter()
    chunks = [Chunk(0, noise[:2500], 0, 2000), Chunk(2000, noise[2000:], 0, 2000)]
    assert list(meter.watch(chunks)) == chunks
    totals = meter.totals()
    assert totals["samples_processed"] == 4000 and totals["noise_chunks"] == 2
    # Gaussian noise of 10 counts per component has a mean power of 200 counts^2:
    # relative to full scale (127.5 counts), -19.1 dB. The median estimate is close.
    mean_power = totals["noise_power_sum"] / totals["noise_chunks"]
    assert abs(10 * math.log10(mean_power) - 10 * math.log10(200 / 127.5**2)) < 0.5


def test_cpu_meter_splits_reading_demodulating_and_the_rest() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    def chunks():
        for _ in range(3):
            now[0] += 1.0  # reading takes 1 s each
            yield None

    def demodulate(items):
        for item in items:
            now[0] += 2.0  # demodulating 2 s each
            yield item

    meter = CpuMeter(clock)
    for _ in meter.demodulating(demodulate(meter.reading(chunks()))):
        now[0] += 0.5  # the rest: tracking, writing
    totals = meter.totals()
    assert (totals["cpu_reader_s"], totals["cpu_demod_s"], totals["cpu_background_s"]) == (
        3.0,
        6.0,
        1.5,
    )


# --- run --json -----------------------------------------------------------------------


def test_run_writes_stats_json(tmp_path: Path) -> None:
    ifile = synthetic_file(tmp_path)
    out = tmp_path / "public"
    assert run_cli("run", "--ifile", str(ifile), "--json", str(out)).returncode == 0
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    aircraft = json.loads((out / "aircraft.json").read_text(encoding="utf-8"))
    total = stats["total"]
    assert total["messages"] == aircraft["messages"] > 0
    assert total["local"]["samples_processed"] == ifile.stat().st_size // 2
    assert sum(total["local"]["accepted"]) == total["messages"]
    assert total["local"]["modes"] >= total["messages"]
    assert total["end"] == round(aircraft["now"], 1)  # stats.json has %.1f, as dump1090-fa
