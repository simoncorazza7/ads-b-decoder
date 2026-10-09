"""Output formats: AVR lines and one-line decoded summaries (M4); aircraft.json comes in M5.

AVR is the plain "*<hex>;" line dump1090 prints with --raw, one message per line,
in uppercase hex here (dump1090 prints lowercase).
"""

from adsb.bits import me_bits
from adsb.decode import EsPayload
from adsb.decode.ident import Identification
from adsb.decode.position import AirbornePosition
from adsb.decode.velocity import AirVelocity, GroundVelocity
from adsb.demod import Demodulated
from adsb.message import Message, to_hex

# With TC 1-4, the emitter category set is D, C, B or A (readsb's "A3" etc.).
CATEGORY_SET = {1: "D", 2: "C", 3: "B", 4: "A"}


def avr_line(message: Message) -> str:
    """The message as an AVR line: *HEX;"""
    return f"*{to_hex(message.raw, message.nbits)};"


def _value(value: float | None, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def _payload(message: Message, payload: EsPayload | None) -> str:
    if isinstance(payload, Identification):
        return f"ident {payload.callsign} {CATEGORY_SET[payload.tc]}{payload.category}"
    if isinstance(payload, AirbornePosition):
        frame = "odd" if payload.cpr_odd else "even"
        return (
            f"position {frame} {_value(payload.alt_baro_ft, 'd')} ft"
            f" cpr {payload.lat_cpr},{payload.lon_cpr}"
        )
    if isinstance(payload, GroundVelocity):
        gs, track = _value(payload.gs_kt, ".1f"), _value(payload.track_deg, ".1f")
        return (
            f"velocity gs {gs} kt track {track}"
            f" vrate {_value(payload.vrate_fpm, 'd')} ft/min {payload.vrate_source}"
        )
    if isinstance(payload, AirVelocity):
        return (
            f"velocity heading {_value(payload.heading_deg, '.1f')} {payload.airspeed_type}"
            f" {_value(payload.airspeed_kt, 'd')} kt vrate {_value(payload.vrate_fpm, 'd')}"
            f" ft/min {payload.vrate_source}"
        )
    if message.df == 11:
        return "all-call"
    if message.df in (17, 18):
        return f"TC {me_bits(message.raw, 1, 5)} (not decoded)"
    return "address/parity reply"


def describe(d: Demodulated, payload: EsPayload | None) -> str:
    """One line: time, signal level, DF, address and decoded fields."""
    m = d.message
    line = f"t={d.t_s:.6f} s  rssi {d.rssi_dbfs:.1f} dBFS  DF{m.df} {m.icao:06X}"
    line += f" {_payload(m, payload)}"
    if m.corrected_bit is not None:
        line += f" (fixed bit {m.corrected_bit})"
    return line
