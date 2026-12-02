"""Beast binary output (port 30005 by custom), as dump1090-fa writes it.

The Beast format comes from the Mode-S Beast receiver and is what most software
in the dump1090 world reads: readsb, tar1090, and the feeder programs of the
flight-tracking networks. This follows dump1090-fa's writeBeastMessage
(net_io.c) for its "cooked" output: every accepted message, after any
single-bit correction.

One frame per message:

    0x1A                    the escape byte: a frame starts
    '2' or '3'              a 56-bit (7-byte) or 112-bit (14-byte) message
    6 bytes                 timestamp, big-endian: a 12 MHz counter
    1 byte                  signal level
    7 or 14 bytes           the message

Escaping. 0x1A marks a frame's start, so a 0x1A byte anywhere after the type
(in the timestamp, the signal byte or the message) is sent twice. A reader
that sees 0x1A 0x1A takes one 0x1A byte; a lone 0x1A starts a new frame.

The timestamp. dump1090 counts a 12 MHz clock (from the sample counter: at
2.4 MS/s 5 ticks a sample, at our 2.0 MS/s 6) and stamps the first sample of a
message's preamble. Messages found on the half-sample stream (demod.py) are
half a sample, 3 ticks, later. The counter starts at 0 with the input and
wraps after 2**48 ticks (about 270 days).

The signal byte. dump1090-fa sends round(sqrt(level) x 255), where level is
the message's mean power relative to full scale: what our RSSI is in dB, so
level = 10**(rssi_dbfs / 10). A message with any signal at all gets at least 1,
and the byte is capped at 255.

Multilateration (MLAT) networks also need the timestamps to be accurate to a
fraction of a microsecond and stable over time. These are sample-exact, but no
part of this project has been checked against an MLAT server.
"""

import math

from adsb.demod import Demodulated
from adsb.io import SAMPLE_RATE_HZ

ESCAPE = 0x1A
CLOCK_HZ = 12_000_000
TICKS_PER_SAMPLE = CLOCK_HZ // SAMPLE_RATE_HZ  # 6
TIMESTAMP_MASK = (1 << 48) - 1
FRAME_TYPES = {56: b"2", 112: b"3"}


def beast_timestamp(sample: int, phase: float) -> int:
    """The 12 MHz counter at a preamble's first sample (phase 0 or 0.5)."""
    return round(TICKS_PER_SAMPLE * (sample + phase)) & TIMESTAMP_MASK


def signal_byte(rssi_dbfs: float) -> int:
    """dump1090-fa's signal byte, round(sqrt(level) x 255), for an RSSI in dBFS."""
    amplitude = 10 ** (rssi_dbfs / 20)  # sqrt(level)
    byte = math.floor(amplitude * 255 + 0.5)  # C's round: halves away from zero
    if amplitude > 0 and byte < 1:
        byte = 1
    return min(byte, 255)


def beast_frame(d: Demodulated) -> bytes:
    """One message as a Beast frame, with any 0x1A after the type byte doubled."""
    m = d.message
    body = (
        beast_timestamp(d.sample, d.phase).to_bytes(6, "big")
        + bytes([signal_byte(d.rssi_dbfs)])
        + m.raw.to_bytes(m.nbits // 8, "big")
    )
    return bytes([ESCAPE]) + FRAME_TYPES[m.nbits] + body.replace(b"\x1a", b"\x1a\x1a")
