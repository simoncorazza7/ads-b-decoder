"""Encoders for the same message types the decoders handle.

Each type module builds a 56-bit ME field from physical values, rounding them
to the protocol's step and raising ValueError for anything it cannot represent.
`encode_extended_squitter` wraps an ME into a complete DF17/18 message with parity.
"""

from adsb.bits import put_bits
from adsb.crc import parity

EXTENDED_SQUITTER_DFS = (17, 18)


def encode_extended_squitter(icao: int, me: int, *, df: int = 17, ca: int = 5) -> int:
    """Return a complete 112-bit DF17/18 message: DF, CA/CF, ICAO, ME and parity.

    CA 5 means "airborne", as in the published vectors. For DF18, `ca` is the CF field.
    """
    if df not in EXTENDED_SQUITTER_DFS:
        raise ValueError(f"DF must be 17 or 18, not {df}")
    body = (
        put_bits(df, 112, 1, 5)
        | put_bits(ca, 112, 6, 8)
        | put_bits(icao, 112, 9, 32)
        | put_bits(me, 112, 33, 88)
    )
    return body | parity(body, 112)


def encode_all_call(icao: int, *, ca: int = 5) -> int:
    """Return a 56-bit DF11 acquisition squitter: DF, CA, AA and plain parity (IID 0).

    Transponders send these about once a second unprompted. Real replies to an
    interrogator XOR its ID into the low parity bits; we only ever make IID 0.
    """
    body = put_bits(11, 56, 1, 5) | put_bits(ca, 56, 6, 8) | put_bits(icao, 56, 9, 32)
    return body | parity(body, 56)
