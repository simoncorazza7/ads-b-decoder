"""Encode replies with address/parity and their 13-bit codes. See
decode/surveillance.py for the layouts."""

from adsb.crc import PI_MASK, parity
from adsb.decode.surveillance import CODE_BITS, IDENTITY_POSITIONS, M_POSITION
from adsb.encode.altitude import encode_ac12
from adsb.message import message_length


def encode_ac13(alt_ft: float | None, *, gillham: bool = False) -> int:
    """The altitude code: encode_ac12's field with M = 0 inserted after its sixth bit."""
    field = encode_ac12(alt_ft, gillham=gillham)
    low = CODE_BITS - M_POSITION  # the six bits after M
    return ((field >> low) << (low + 1)) | (field & ((1 << low) - 1))


def encode_id13(squawk: str) -> int:
    """The identity code for a squawk of four octal digits, such as "7000"."""
    if len(squawk) != 4 or any(c not in "01234567" for c in squawk):
        raise ValueError(f"a squawk is four octal digits, not {squawk!r}")
    code = 0
    for letter, digit in zip("ABCD", squawk, strict=True):
        for weight in (1, 2, 4):
            if int(digit) & weight:
                code |= 1 << (CODE_BITS - IDENTITY_POSITIONS[f"{letter}{weight}"])
    return code


def encode_reply(df: int, icao: int, code: int, *, mb: int = 0, fs: int = 0) -> int:
    """A DF0, 4, 5, 16, 20 or 21 reply from `icao` carrying `code` in bits 20-32,
    and for a long reply the 56-bit payload `mb` in bits 33-88 (Comm-B's MB).

    `fs` goes in bits 6-8: the flight status of DF4/5/20/21, or for DF0/16 the
    vertical status (bit 6, 1 = on the ground) and two bits after it. The other
    header bits are left 0. The parity field is the CRC XOR the
    address, so the whole message's remainder is the address, as a transponder
    sends it.
    """
    if not 0 <= code < 1 << CODE_BITS:
        raise ValueError(f"code {code} does not fit in 13 bits")
    nbits = message_length(df)
    if not 0 <= mb < (1 << 56 if nbits == 112 else 1):
        raise ValueError(f"a DF{df} reply can't carry the payload {mb:#x}")
    if not 0 <= fs < 8:
        raise ValueError(f"bits 6-8 can't hold {fs}")
    msg = (df << (nbits - 5)) | (fs << (nbits - 8)) | (code << (nbits - 32)) | (mb << 24)
    return msg | (parity(msg, nbits) ^ (icao & PI_MASK))
