"""Field decoders, one module per message type, and type-code dispatch.

`decode_extended_squitter` takes a Message that already passed the CRC policy
and hands its ME field to the decoder for its type code (ME bits 1-5):

    1-4     identification          decode/ident.py
    5-8     surface position        decode/surface.py
    9-18    airborne position       decode/position.py (barometric altitude)
    19      airborne velocity       decode/velocity.py
    20-22   airborne position       decode/position.py (GNSS height, undecoded)
    28      aircraft status         decode/status.py (subtype 1: emergency, squawk)
    29      target state, status    decode/status.py (subtype 1, DO-260B)
    31      operational status      decode/status.py

Everything else returns None for now: TC 0 (no position), TC 23-27 and 30,
and the subtypes decode/status.py leaves undecoded.

DF18 is decoded only for CF 0 and 1, the ADS-B devices that use the same ME
formats as DF17. TIS-B and ADS-R (CF 2-7) are not decoded yet.

`decode_message` is the one to call for any accepted message: extended
squitters as above, and the replies with address/parity, whose altitude or
identity code decode/surveillance.py reads. A DF20/21 also carries a Comm-B MB
field; which register that holds depends on the aircraft's state, so it comes
back undecoded in a CommB, for the tracker to resolve (decode/commb.py).
"""

from adsb.bits import bits, me_bits
from adsb.decode.commb import CommB
from adsb.decode.ident import Identification, decode_identification
from adsb.decode.position import BARO_TCS, GNSS_TCS, AirbornePosition, decode_airborne_position
from adsb.decode.status import (
    AircraftStatus,
    OperationalStatus,
    TargetState,
    decode_aircraft_status,
    decode_operational_status,
    decode_target_state,
)
from adsb.decode.surface import SURFACE_TCS, SurfacePosition, decode_surface_position
from adsb.decode.surveillance import Identity, ReplyAltitude, decode_reply
from adsb.decode.velocity import AirVelocity, GroundVelocity, decode_velocity
from adsb.message import Message

IDENT_TCS = range(1, 5)
VELOCITY_TC = 19
AIRCRAFT_STATUS_TC, TARGET_STATE_TC, OPERATIONAL_STATUS_TC = 28, 29, 31
DF18_ADSB_CFS = (0, 1)

EsPayload = (
    Identification
    | AirbornePosition
    | SurfacePosition
    | GroundVelocity
    | AirVelocity
    | AircraftStatus
    | TargetState
    | OperationalStatus
)
Payload = EsPayload | ReplyAltitude | Identity | CommB
COMM_B_DFS = (20, 21)


def decode_extended_squitter(msg: Message) -> EsPayload | None:
    """Decode the ME field of an accepted DF17/18 message, or return None if unsupported."""
    if msg.df == 18:
        if bits(msg.raw, msg.nbits, 6, 8) not in DF18_ADSB_CFS:
            return None
    elif msg.df != 17:
        return None

    tc = me_bits(msg.raw, 1, 5)
    if tc in IDENT_TCS:
        return decode_identification(msg.raw)
    if tc in SURFACE_TCS:
        return decode_surface_position(msg.raw)
    if tc in BARO_TCS or tc in GNSS_TCS:
        return decode_airborne_position(msg.raw)
    if tc == VELOCITY_TC:
        return decode_velocity(msg.raw)
    if tc == AIRCRAFT_STATUS_TC:
        return decode_aircraft_status(msg.raw)
    if tc == TARGET_STATE_TC:
        return decode_target_state(msg.raw)
    if tc == OPERATIONAL_STATUS_TC:
        return decode_operational_status(msg.raw)
    return None


def decode_message(msg: Message) -> Payload | None:
    """Decode what an accepted message carries, or return None if unsupported."""
    if msg.df in (17, 18):
        return decode_extended_squitter(msg)
    reply = decode_reply(msg)
    if msg.df in COMM_B_DFS and reply is not None:
        return CommB(reply, bits(msg.raw, msg.nbits, 33, 88))
    return reply
