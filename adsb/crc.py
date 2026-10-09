"""CRC-24: remainder, parity, the syndrome table and single-bit correction.

Reference: The 1090MHz Riddle, "Error control in ADS-B"
(https://mode-s.org/1090mhz/content/ads-b/8-error-control.html).

The idea
--------
Treat an n-bit message as a polynomial over GF(2): bit 1 (the first bit sent,
our MSB) is the coefficient of x^(n-1) and bit n is the coefficient of x^0.
Addition is XOR, so there are no carries. The transmitter chooses the last 24
bits (the parity field, PI) so that the whole message is an exact multiple of
the generator polynomial

    G(x) = 0x1FFF409    (degree 24, 16 terms)

Dividing what we receive by G therefore leaves a 24-bit remainder of 0 when
nothing was damaged. `remainder()` is plain long division: walk down from the
top bit and, wherever the leading bit is 1, XOR in G lined up underneath it.

Parity. Write the message as D + P, where D has the PI field zeroed and P is
the PI field. P is shorter than G, so remainder(D + P) = remainder(D) XOR P.
Choosing P = remainder(D) makes the total remainder zero, which is all that
`parity()` computes.

Syndromes
---------
Division is linear: remainder(A XOR B) = remainder(A) XOR remainder(B). A
received message is the sent message XOR an error pattern E, and the sent
message has remainder 0, so the received remainder equals remainder(E). It
depends only on which bits were flipped, never on the message content. That
remainder is the *syndrome*.

A single flipped bit at position p is E = x^(n-p). If all 112 single-bit
syndromes are distinct (they are; test_crc.py checks), a syndrome names the bit
to flip back. The syndrome depends only on the power n - p, so one table of
remainder(x^k) for k = 0..111 serves both message lengths: a 56-bit message's
syndromes are the last 56 entries.

Why a 2-bit error never passes for a 1-bit one
----------------------------------------------
G has an even number of terms, so G(1) = 0 and (x + 1) divides G. Every
multiple of G therefore has an even number of 1 bits. If a 2-bit error at bits
a and b had the same syndrome as a 1-bit error at bit c, then x^a + x^b + x^c
would be a multiple of G with three 1 bits, which is impossible. So the
single-bit corrector cannot miscorrect a 2-bit error; it can only reject it.

The margin is in fact wider. Within 112 bits, no multiple of G has 2 or 4
one-bits, but some have 6: the code's minimum distance is 6. So 2-, 3- and
4-bit errors are always rejected, and it takes at least 5 flipped bits to be
"corrected" into a wrong message. Within 56 bits the minimum distance is at
least 8. (Computed when this was written; test_crc.py checks the 4-bit case.)

Policy
------
- Bits 1-5 (the DF) are never corrected. The DF decides the message's length
  and meaning, so a one-bit "fix" there would turn one kind of message into
  another. dump1090-fa does correct them by default (its fix_df option); we
  deliberately don't.
- No 2-bit correction.
- Which DFs are checked, corrected or accepted is message.py's job.
"""

from types import MappingProxyType

from adsb.bits import MESSAGE_LENGTHS, flip_bit, require_message

GENERATOR = 0x1FFF409
PI_BITS = 24
PI_MASK = (1 << PI_BITS) - 1
DF_BITS = 5
MAX_BITS = max(MESSAGE_LENGTHS)


def remainder(msg: int, nbits: int) -> int:
    """Return the CRC-24 remainder of a whole message, parity included.

    Zero for an undamaged DF17/18. For other DFs the remainder carries other
    information (see message.py).
    """
    require_message(msg, nbits)
    # i counts bit positions from the least significant end, so i = nbits - 1 is
    # message bit 1. Each XOR clears bit i; we stop once only 24 bits remain.
    for i in range(nbits - 1, PI_BITS - 1, -1):
        if msg >> i & 1:
            msg ^= GENERATOR << (i - PI_BITS)
    return msg


def parity(msg: int, nbits: int) -> int:
    """Return the 24-bit PI field that gives `msg` a remainder of 0.

    The message's current PI bits are ignored.
    """
    return remainder(msg & ~PI_MASK, nbits)


def _syndromes_by_power() -> tuple[int, ...]:
    """remainder(x^k) for k = 0..111: the syndrome of each single-bit error."""
    return tuple(remainder(1 << k, MAX_BITS) for k in range(MAX_BITS))


_SYNDROME_BY_POWER = _syndromes_by_power()
_POWER_BY_SYNDROME = MappingProxyType({s: k for k, s in enumerate(_SYNDROME_BY_POWER)})
assert len(_POWER_BY_SYNDROME) == MAX_BITS, "single-bit syndromes must be distinct"


def syndrome(pos: int, nbits: int) -> int:
    """Return the syndrome of a single flipped bit at `pos` (1-indexed)."""
    if nbits not in MESSAGE_LENGTHS or not 1 <= pos <= nbits:
        raise ValueError(f"bit {pos} is not in a {nbits}-bit message")
    return _SYNDROME_BY_POWER[nbits - pos]


def locate_single_bit_error(syn: int, nbits: int) -> int | None:
    """Return the bit (1-indexed) whose flip explains syndrome `syn`, or None.

    None means no correctable single-bit error explains it: `syn` is 0, matches
    no single bit, or points at a DF bit (1-5), which we never correct.
    """
    power = _POWER_BY_SYNDROME.get(syn)
    if power is None or power >= nbits:
        return None
    pos = nbits - power
    if pos <= DF_BITS:
        return None
    return pos


def correct_single_bit(msg: int, nbits: int) -> tuple[int, int] | None:
    """Return (corrected message, corrected bit), or None if not correctable.

    A message that already has remainder 0 returns None: there is nothing to fix.
    """
    pos = locate_single_bit_error(remainder(msg, nbits), nbits)
    if pos is None:
        return None
    return flip_bit(msg, nbits, pos), pos


def _byte_table() -> tuple[int, ...]:
    """remainder(b x^24 shifted to the top of the register) for every byte value b."""
    table = []
    for b in range(256):
        register = b << (PI_BITS - 8)
        for _ in range(8):
            register <<= 1
            if register & (1 << PI_BITS):
                register ^= GENERATOR
        table.append(register)
    return tuple(table)


_BYTE_TABLE = _byte_table()


def remainder_by_table(msg: int, nbits: int) -> int:
    """remainder(), computed a byte at a time from a 256-entry table: same result,
    about three times faster. The bit-at-a-time remainder() above stays as the
    readable version and is what the tests compare this against.

    A message is data D followed by the 24-bit parity P, so its remainder is
    (D x^24 mod G) XOR P, and D x^24 mod G is the classic table-driven CRC of D's
    bytes: shift the 24-bit register left a byte at a time, folding each byte in
    through the table.
    """
    require_message(msg, nbits)
    data = msg >> PI_BITS
    register = 0
    for byte in data.to_bytes((nbits - PI_BITS) // 8, "big"):
        register = ((register << 8) & PI_MASK) ^ _BYTE_TABLE[(register >> (PI_BITS - 8)) ^ byte]
    return register ^ (msg & PI_MASK)
