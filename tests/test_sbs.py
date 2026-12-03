"""SBS-1 (BaseStation) output, as dump1090-fa writes it (stretch goal 6)."""

import socket
import time
from datetime import datetime

import pytest

from adsb.decode import decode_message
from adsb.decode.status import TargetState
from adsb.demod import Demodulated
from adsb.encode import encode_all_call, encode_extended_squitter
from adsb.encode.commb import identification_mb
from adsb.encode.status import target_state_me
from adsb.encode.surveillance import encode_ac13, encode_id13, encode_reply
from adsb.message import check_message, from_hex
from adsb.net import Broadcaster
from adsb.sbs import sbs_line
from adsb.tracker import Fix
from tests.vectors import IDENT_KLM1023, POS_EVEN, VEL_AIR, VEL_GROUND

ICAO = 0x4840D6
RECEIVED = datetime(2026, 10, 10, 12, 34, 56, 789000).timestamp()  # local time, as dump1090-fa's
LOGGED = RECEIVED + 0.25


def line(msg: int, nbits: int, fix: Fix | None = None, icao: int = ICAO) -> str | None:
    message = check_message(msg, nbits, frozenset({icao}))
    assert message is not None
    d = Demodulated(1000, 0.0, 1.0, message, -20.0, 10.0)
    return sbs_line(d, decode_message(message), fix, RECEIVED, LOGGED)


def fields(text: str | None) -> list[str]:
    assert text is not None and text.endswith("\r\n")
    return text[:-2].split(",")


def test_the_header_and_times() -> None:
    f = fields(line(*from_hex(IDENT_KLM1023.msg_hex)))
    assert len(f) == 22
    assert f[:6] == ["MSG", "1", "1", "1", "4840D6", "1"]
    assert f[6:10] == ["2026/10/10", "12:34:56.789", "2026/10/10", "12:34:57.039"]


@pytest.mark.parametrize(
    ("msg_hex", "fix", "kind", "rest"),
    [
        # callsign; nothing else, and CA 5 says airborne
        (
            IDENT_KLM1023.msg_hex,
            None,
            "1",
            ["KLM1023", "", "", "", "", "", "", "", "", "", "", "0"],
        ),
        # altitude, and the position this message completed
        (
            POS_EVEN.msg_hex,
            Fix(52.2572021, 3.9193726, 1.0),
            "3",
            ["", "38000", "", "", "52.25720", "3.91937", "", "", "", "", "", "0"],
        ),
        # a position frame that didn't complete a fix: no lat/lon
        (POS_EVEN.msg_hex, None, "3", ["", "38000", "", "", "", "", "", "", "", "", "", "0"]),
        # ground speed and track rounded to whole numbers, and the vertical rate
        (
            VEL_GROUND.msg_hex,
            None,
            "4",
            ["", "", "159", "183", "", "", "-832", "", "", "", "", "0"],
        ),
        # airspeed and magnetic heading aren't ground speed and track: only the rate
        (VEL_AIR.msg_hex, None, "4", ["", "", "", "", "", "", "-2304", "", "", "", "", "0"]),
    ],
    ids=["ident", "position", "frame", "ground-velocity", "air-velocity"],
)
def test_extended_squitter_lines(msg_hex: str, fix: Fix | None, kind: str, rest: list[str]) -> None:
    f = fields(line(*from_hex(msg_hex), fix=fix))
    assert (f[1], f[10:]) == (kind, rest)


def test_an_altitude_reply_with_alert_and_ident() -> None:
    # Flight status 4: alert and SPI, airborne or on the ground (so on-ground unknown).
    f = fields(line(encode_reply(4, ICAO, encode_ac13(23_400), fs=4), 56))
    assert (f[1], f[10:]) == ("5", ["", "23400", "", "", "", "", "", "", "-1", "", "-1", ""])


def test_an_identity_reply_squawking_7700_on_the_ground() -> None:
    # Flight status 1: no alert, no SPI, on the ground; 7700 is an emergency.
    f = fields(line(encode_reply(5, ICAO, encode_id13("7700"), fs=1), 56))
    assert (f[1], f[10:]) == ("6", ["", "", "", "", "", "", "", "7700", "0", "-1", "0", "-1"])


def test_comm_b_replies_give_their_altitude_or_squawk() -> None:
    mb = identification_mb("KLM1023")
    df20 = fields(line(encode_reply(20, ICAO, encode_ac13(35_000), mb=mb), 112))
    df21 = fields(line(encode_reply(21, ICAO, encode_id13("1000"), mb=mb), 112))
    assert (df20[1], df20[11]) == ("5", "35000")
    assert (df21[1], df21[17], df21[19]) == ("6", "1000", "0")


def test_air_to_air_and_all_call() -> None:
    # DF0's vertical status (bit 6) says on the ground; DF11's CA 5 says airborne.
    df0 = fields(line(encode_reply(0, ICAO, encode_ac13(1_200), fs=0b100), 56))
    df11 = fields(line(encode_all_call(ICAO), 56))
    assert (df0[1], df0[11], df0[21]) == ("7", "1200", "-1")
    assert (df11[1], df11[10:]) == ("8", [""] * 11 + ["0"])


def test_messages_sbs_has_no_type_for_give_no_line() -> None:
    state = TargetState(36_000, "MCP/FCU", None, None, 9, 1, 3, None, None, None, None, None, True)
    assert line(encode_extended_squitter(ICAO, target_state_me(state)), 112) is None


def test_non_icao_addresses_give_no_line() -> None:
    msg = encode_extended_squitter(ICAO, int(IDENT_KLM1023.msg_hex[8:22], 16), df=18, ca=1)
    assert line(msg, 112) is None


# --- The TCP server -------------------------------------------------------------------


def wait_for(condition, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def receive_line(client: socket.socket) -> bytes:
    data = b""
    while not data.endswith(b"\r\n"):
        chunk = client.recv(4096)
        assert chunk, "connection closed"
        data += chunk
    return data


LINE = "MSG,8,1,1,4840D6,1,,,,,,,,,,,,,,,,0\r\n"


def only_lines(data: bytes) -> bool:
    """Whether `data` is one or more whole copies of LINE."""
    return bool(data) and data == LINE.encode() * (len(data) // len(LINE))


def test_the_server_sends_every_line_to_every_client() -> None:
    server = Broadcaster("127.0.0.1", 0)  # adsb/net.py, which run --sbs-port uses
    try:
        first = socket.create_connection(server.address, timeout=5)
        second = socket.create_connection(server.address, timeout=5)
        wait_for(lambda: server.clients == 2)
        server.send(LINE.encode())
        assert receive_line(first) == receive_line(second) == LINE.encode()
        # A client that leaves is noticed at a later send, and dropped; the other stays.
        first.close()
        wait_for(lambda: (server.send(LINE.encode()), server.clients == 1)[1])
        assert only_lines(receive_line(second))  # one per send while waiting
    finally:
        server.close()
    # Closing the server ends the connection: whatever was still in flight, then EOF.
    rest = b""
    while chunk := second.recv(4096):
        rest += chunk
    assert rest == b"" or only_lines(rest)
    second.close()


def test_a_surface_position_line() -> None:
    # Type 2: ground speed and track from the movement and track fields, on the ground.
    f = fields(line(*from_hex("8C4841753A9A153237AEF0F275BE"), icao=0x484175,
                    fix=Fix(52.32056052, 4.73573521, 1.0)))  # fmt: skip
    assert (f[1], f[4]) == ("2", "484175")
    assert f[10:] == ["", "", "17", "93", "52.32056", "4.73574", "", "", "", "", "", "-1"]


def test_a_gnss_height_position_gives_no_line() -> None:
    # dump1090-fa's SBS output has a type for TC 9-18 positions only (MSG,3); for
    # TC 20-22 it writes nothing (modesSendSBSOutput returns).
    from adsb.encode.position import airborne_position_me

    msg = encode_extended_squitter(ICAO, airborne_position_me(52.3, 4.8, 38_300, odd=False, tc=20))
    message = check_message(msg, 112, frozenset({ICAO}))
    d = Demodulated(1000, 0.0, 1.0, message, -20.0, 10.0)
    assert sbs_line(d, decode_message(message), None, RECEIVED, LOGGED) is None
