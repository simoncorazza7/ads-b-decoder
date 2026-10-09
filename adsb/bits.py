"""Bit-field helpers with 1-indexed, inclusive positions, numbered as the references do.

A message is a Python int holding `nbits` bits, where bit 1 is the most
significant (the first bit transmitted) and bit `nbits` is the least
significant. So `bits(msg, 112, 9, 32)` reads the ICAO address exactly as the
DF17 layout table numbers it, and `me_bits(msg, 23, 39)` reads LAT-CPR exactly
as the airborne-position table numbers it.
"""

MESSAGE_LENGTHS = (56, 112)

# The ME field of a DF17/18 message is bits 33-88, so ME bit k is message bit k + 32.
ME_OFFSET = 32
ME_LENGTH = 56


def require_message(msg: int, nbits: int) -> None:
    """Raise ValueError unless `msg` is a valid 56- or 112-bit message int."""
    if nbits not in MESSAGE_LENGTHS:
        raise ValueError(f"message length must be 56 or 112 bits, not {nbits}")
    if not 0 <= msg < 1 << nbits:
        raise ValueError(f"message does not fit in {nbits} bits")


def bits(msg: int, nbits: int, start: int, end: int) -> int:
    """Return bits `start`..`end` (1-indexed, inclusive) of an `nbits`-bit message."""
    require_message(msg, nbits)
    if not 1 <= start <= end <= nbits:
        raise ValueError(f"bit range {start}-{end} is outside 1-{nbits}")
    width = end - start + 1
    return (msg >> (nbits - end)) & ((1 << width) - 1)


def me_bits(msg: int, start: int, end: int) -> int:
    """Return ME bits `start`..`end` (1-indexed, inclusive) of a 112-bit DF17/18 message."""
    if not 1 <= start <= end <= ME_LENGTH:
        raise ValueError(f"ME bit range {start}-{end} is outside 1-{ME_LENGTH}")
    return bits(msg, 112, start + ME_OFFSET, end + ME_OFFSET)


def put_bits(value: int, nbits: int, start: int, end: int) -> int:
    """Return `value` placed in bits `start`..`end` of an otherwise-zero `nbits`-bit message.

    The inverse of `bits()`: OR several of these together to build a message.
    """
    if nbits not in MESSAGE_LENGTHS:
        raise ValueError(f"message length must be 56 or 112 bits, not {nbits}")
    if not 1 <= start <= end <= nbits:
        raise ValueError(f"bit range {start}-{end} is outside 1-{nbits}")
    width = end - start + 1
    if not 0 <= value < 1 << width:
        raise ValueError(f"{value} does not fit in {width} bits")
    return value << (nbits - end)


def put_me_bits(value: int, start: int, end: int) -> int:
    """Return `value` placed in ME bits `start`..`end` of an otherwise-zero 56-bit ME field.

    The inverse of `me_bits()`, for building the ME that encoders pass on.
    """
    if not 1 <= start <= end <= ME_LENGTH:
        raise ValueError(f"ME bit range {start}-{end} is outside 1-{ME_LENGTH}")
    return put_bits(value, 112, start + ME_OFFSET, end + ME_OFFSET) >> (112 - ME_OFFSET - ME_LENGTH)


def flip_bit(msg: int, nbits: int, pos: int) -> int:
    """Return the message with bit `pos` (1-indexed) inverted."""
    require_message(msg, nbits)
    if not 1 <= pos <= nbits:
        raise ValueError(f"bit {pos} is outside 1-{nbits}")
    return msg ^ (1 << (nbits - pos))
