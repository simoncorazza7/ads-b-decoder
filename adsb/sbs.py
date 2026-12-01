"""SBS-1 (BaseStation) output: one CSV line per message, as dump1090-fa writes it
(stretch goal 6).

Kinetic's SBS-1 receiver fed its BaseStation software over TCP port 30003, and
many tools still read that stream (Virtual Radar Server, PlanePlotter, ...).
This follows dump1090-fa's modesSendSBSOutput (net_io.c), which was "checked
against" the Barebones socket-data description; where the two differ, this
follows dump1090-fa.

A line has 22 fields and ends in CR LF:

    1 MSG   2 transmission type   3 session (1)   4 aircraft (1)   5 ICAO hex
    6 flight (1)   7-8 date and time received   9-10 date and time logged
    11 callsign   12 altitude (ft)   13 ground speed (kt)   14 track (deg)
    15 latitude   16 longitude   17 vertical rate (ft/min)   18 squawk
    19 alert (squawk changed)   20 emergency   21 SPI (ident)   22 on ground

Times are local, received as the message's own time and logged as when the line
is written. Flags are -1 for yes and 0 for no. Every field the message itself
doesn't carry is left empty: a line describes one message, not the aircraft.

The transmission types:

    1  ADS-B identification (TC 1-4)         5  altitude reply (DF4, DF20)
    2  ADS-B surface position (TC 5-8)       6  identity reply (DF5, DF21)
    3  ADS-B airborne position (TC 9-18)     7  air-to-air (DF0, DF16)
    4  ADS-B velocity (TC 19)                8  all-call (DF11)

Other messages (TC 20-22, 28, 29, 31) give no line, nor do DF18 messages whose
address isn't an ICAO address.

Latitude and longitude appear only on the message that completed a position
fix. Alert and SPI come from a reply's flight status (FS, bits 6-8): 2-4 alert,
4-5 SPI. On the ground comes from FS (1 and 3 ground, 0 and 2 airborne), DF0/16's
vertical status bit, DF11/17's capability (CA 4 ground, 5 airborne) or the
position type; otherwise it is empty. Emergency is -1 for squawks 7500, 7600
and 7700, whenever a squawk is sent.
"""

import socket
import threading
from datetime import datetime

from adsb.bits import bits, me_bits
from adsb.decode import Payload
from adsb.decode.commb import CommB
from adsb.decode.ident import INVALID_CHAR, Identification
from adsb.decode.position import AirbornePosition
from adsb.decode.surface import SurfacePosition
from adsb.decode.surveillance import Identity, ReplyAltitude
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.demod import Demodulated
from adsb.tracker import Fix

EMERGENCY_SQUAWKS = frozenset({"7500", "7600", "7700"})
REPLY_TYPES = {4: 5, 20: 5, 5: 6, 21: 6, 0: 7, 16: 7, 11: 8}


def _transmission_type(df: int, tc: int | None) -> int | None:
    if df in REPLY_TYPES:
        return REPLY_TYPES[df]
    if tc is None:
        return None
    if 1 <= tc <= 4:
        return 1
    if 5 <= tc <= 8:
        return 2
    if 9 <= tc <= 18:
        return 3
    if tc == 19:
        return 4
    return None


def _flag(value: bool | None) -> str:
    return "" if value is None else ("-1" if value else "0")


def _on_ground(df: int, raw: int, nbits: int, kind: int) -> bool | None:
    if kind == 2:
        return True  # a surface position
    if kind == 3:
        return False  # an airborne position
    if df in (4, 5, 20, 21):
        fs = bits(raw, nbits, 6, 8)
        return {0: False, 1: True, 2: False, 3: True}.get(fs)
    if df in (0, 16):
        return bits(raw, nbits, 6, 6) == 1  # vertical status
    if df in (11, 17):
        return {4: True, 5: False}.get(bits(raw, nbits, 6, 8))
    return None


def _time(unix_s: float) -> str:
    t = datetime.fromtimestamp(unix_s)
    return f"{t:%Y/%m/%d},{t:%H:%M:%S}.{t.microsecond // 1000:03d}"


def sbs_line(
    d: Demodulated, payload: Payload | None, fix: Fix | None, received_s: float, logged_s: float
) -> str | None:
    """The SBS line for one message (with what decode_message made of it, and the
    fix it completed, if any), or None if SBS has no line for it. Times are Unix
    seconds."""
    m = d.message
    if m.df == 18 and bits(m.raw, m.nbits, 6, 8) != 0:
        return None  # CF 1-7: not an ICAO address (or TIS-B/ADS-R)
    tc = me_bits(m.raw, 1, 5) if m.df in (17, 18) else None
    kind = _transmission_type(m.df, tc)
    if kind is None:
        return None
    if isinstance(payload, CommB):
        payload = payload.reply

    callsign = altitude = gs = track = lat = lon = rate = squawk = ""
    if isinstance(payload, Identification) and INVALID_CHAR not in payload.callsign:
        callsign = payload.callsign
    if isinstance(payload, AirbornePosition | ReplyAltitude) and payload.alt_baro_ft is not None:
        altitude = str(payload.alt_baro_ft)
    if isinstance(payload, GroundVelocity) and payload.gs_kt is not None:
        gs, track = f"{payload.gs_kt:.0f}", f"{payload.track_deg:.0f}"
    if isinstance(payload, SurfacePosition):  # movement and ground track, each if valid
        if payload.gs_kt is not None:
            gs = f"{payload.gs_kt:.0f}"
        if payload.track_deg is not None:
            track = f"{payload.track_deg:.0f}"
    if isinstance(payload, GroundVelocity | AirVelocity) and payload.vrate_fpm is not None:
        rate = str(payload.vrate_fpm)
    if fix is not None:
        lat, lon = f"{fix.lat_deg:.5f}", f"{fix.lon_deg:.5f}"
    alert = spi = emergency = None
    if m.df in (4, 5, 20, 21):
        fs = bits(m.raw, m.nbits, 6, 8)
        alert, spi = fs in (2, 3, 4), fs in (4, 5)
    if isinstance(payload, Identity):
        squawk = payload.squawk
        emergency = squawk in EMERGENCY_SQUAWKS

    return (
        ",".join(
            [
                f"MSG,{kind},1,1,{m.icao:06X},1",
                _time(received_s),
                _time(logged_s),
                callsign,
                altitude,
                gs,
                track,
                lat,
                lon,
                rate,
                squawk,
                _flag(alert),
                _flag(emergency),
                _flag(spi),
                _flag(_on_ground(m.df, m.raw, m.nbits, kind)),
            ]
        )
        + "\r\n"
    )


class SbsServer:
    """Sends each line to every client connected to a TCP port (30003 by custom).

    Lines are only ever sent, never received. A client that can't keep up, or has
    gone, is dropped at the next send rather than allowed to hold up decoding.
    """

    def __init__(self, host: str, port: int) -> None:
        self._listener = socket.create_server((host, port))
        self.address: tuple[str, int] = self._listener.getsockname()[:2]
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return  # the listener was closed
            client.setblocking(False)
            with self._lock:
                self._clients.append(client)

    def send(self, line: str) -> None:
        data = line.encode("ascii")
        with self._lock:
            for client in list(self._clients):
                try:
                    client.sendall(data)
                except OSError:  # gone, or its buffer is full: it is too slow
                    self._clients.remove(client)
                    client.close()

    def close(self) -> None:
        self._listener.close()
        with self._lock:
            for client in self._clients:
                client.close()
            self._clients.clear()
