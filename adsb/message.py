"""The Message dataclass: DF, length, ICAO, hex I/O and the CRC policy per DF.

What the CRC remainder means depends on the downlink format (DF), so whether a
message is trusted, corrected or thrown away is decided per DF. The policy below
mirrors dump1090-fa and readsb, which agree with each other:

- dump1090-fa: mode_s.c `correctMessage()` and `scoreModesMessage()`, with the
  accept threshold in mode_s.h `score_rank`; the known-address list is
  icao_filter.c, fed from mode_s.c `decodeModesMessage()`.
- readsb: mode_s.c `scoreModesMessage()` and `decodeModesMessage()`.

=====================  ==================================  ====================
DF                     Accepted when                       Confirms address?
=====================  ==================================  ====================
17                     remainder 0, or one bit corrected   only if uncorrected
18                     remainder 0, or one bit corrected   never
11                     see below                           uncorrected, IID 0
0, 4, 5, 16, 20, 21    remainder is a known address        never
anything else          never
=====================  ==================================  ====================

DF17/18 (extended squitter): the transmitter sets the whole PI field to plain
parity, so an undamaged message has remainder 0. A single-bit error is
corrected for any aircraft (crc.py explains why that is safe). DF18 comes from
non-transponder devices, so dump1090-fa keeps DF18 addresses separate and never
lets them vouch for other message types.

DF11 (all-call reply): the transponder XORs the interrogator's ID (IID) into
the low 7 bits of the parity, so the remainder is that IID rather than 0. We
can't see the interrogation, so only the top 17 bits of the remainder can be
checked:

- top 17 bits zero and IID 0: an acquisition squitter, accepted for anyone;
- top 17 bits zero and IID not 0: accepted only for a known address;
- otherwise, assume IID 0 and correct one bit, but only for a known address.
  Two-bit correction is never tried: with the IID unknown it is ambiguous.

Address/parity (DF0/4/5/16/20/21): the transponder XORs its own address into
the parity, so the remainder *is* the address, and any bit error just yields a
different address. These can't be checked or corrected, only matched against
addresses already confirmed. DF20/21 replies that use data parity (a BDS code
XORed into the top byte) won't match and are dropped.

Known addresses: `confirms_address` says whether a message should be added to
the caller's known set. Keeping that set, and expiring entries after 60 s as
dump1090-fa's icao_filter does, is the caller's job (M4/M5); this module holds
no state.

Unlike dump1090-fa, which by default also corrects the DF bits, we never
correct bits 1-5 (see crc.py).
"""

import string
from collections.abc import Container
from dataclasses import dataclass

from adsb.bits import MESSAGE_LENGTHS, bits, flip_bit, require_message
from adsb.crc import locate_single_bit_error, remainder_by_table

EXTENDED_SQUITTER_DFS = frozenset({17, 18})
ALL_CALL_DF = 11
ADDRESS_PARITY_DFS = frozenset({0, 4, 5, 16, 20, 21})
IID_MASK = 0x7F  # DF11: the interrogator ID occupies the low 7 bits of the remainder

_HEX_DIGITS = frozenset(string.hexdigits)


@dataclass(frozen=True)
class Message:
    """A message that passed the CRC policy."""

    raw: int  # the message bits after any correction; bit 1 is the MSB
    nbits: int  # 56 or 112
    df: int
    icao: int  # the AA field, or for address/parity DFs the address in the remainder
    corrected_bit: int | None  # 1-indexed position that was flipped back, if any
    confirms_address: bool  # whether this message adds `icao` to the known set


def message_length(df: int) -> int:
    """Return the message length in bits for a downlink format: 112 if DF >= 16, else 56."""
    if not 0 <= df <= 31:
        raise ValueError(f"DF must be 0-31, not {df}")
    return 112 if df >= 16 else 56


def from_hex(text: str) -> tuple[int, int]:
    """Parse a 14- or 28-digit hex message into (msg, nbits). Case-insensitive.

    Raises ValueError for anything else, including a length that disagrees with the DF.
    """
    nbits = 4 * len(text)
    if nbits not in MESSAGE_LENGTHS:
        raise ValueError(f"expected 14 or 28 hex digits, got {len(text)}")
    if not set(text) <= _HEX_DIGITS:
        raise ValueError(f"not a hex string: {text!r}")
    msg = int(text, 16)
    df = bits(msg, nbits, 1, 5)
    if message_length(df) != nbits:
        raise ValueError(f"DF{df} needs {message_length(df)} bits, but {text!r} has {nbits}")
    return msg, nbits


def to_hex(msg: int, nbits: int) -> str:
    """Format a message as uppercase hex, keeping leading zeros."""
    require_message(msg, nbits)
    return format(msg, f"0{nbits // 4}X")


def check_message(msg: int, nbits: int, known_icaos: Container[int]) -> Message | None:
    """Apply the per-DF CRC policy (see the module docstring).

    Returns the accepted, possibly corrected, message, or None if it is
    rejected. `known_icaos` holds addresses already confirmed by a clean DF17,
    or a clean DF11 with IID 0. Raises ValueError if `nbits` disagrees with the DF.
    """
    require_message(msg, nbits)
    df = bits(msg, nbits, 1, 5)
    if message_length(df) != nbits:
        raise ValueError(f"DF{df} needs {message_length(df)} bits, not {nbits}")
    if msg == 0:
        # A DF0 of all zeros has remainder 0, which would claim address 000000.
        return None

    rem = remainder_by_table(msg, nbits)  # identical to crc.remainder, and faster

    if df in EXTENDED_SQUITTER_DFS:
        return _check_extended_squitter(msg, nbits, df, rem)
    if df == ALL_CALL_DF:
        return _check_all_call(msg, nbits, rem, known_icaos)
    if df in ADDRESS_PARITY_DFS:
        if rem not in known_icaos:
            return None
        return Message(msg, nbits, df, icao=rem, corrected_bit=None, confirms_address=False)
    return None


def _aa(msg: int, nbits: int) -> int:
    """The address announced in bits 9-32 (DF11/17/18)."""
    return bits(msg, nbits, 9, 32)


def _check_extended_squitter(msg: int, nbits: int, df: int, rem: int) -> Message | None:
    corrected_bit = None
    if rem != 0:
        corrected_bit = locate_single_bit_error(rem, nbits)
        if corrected_bit is None:
            return None
        msg = flip_bit(msg, nbits, corrected_bit)
    return Message(
        msg,
        nbits,
        df,
        icao=_aa(msg, nbits),
        corrected_bit=corrected_bit,
        confirms_address=(df == 17 and corrected_bit is None),
    )


def _check_all_call(msg: int, nbits: int, rem: int, known_icaos: Container[int]) -> Message | None:
    if rem & ~IID_MASK == 0:
        icao = _aa(msg, nbits)
        iid = rem & IID_MASK
        if iid != 0 and icao not in known_icaos:
            return None
        return Message(
            msg, nbits, ALL_CALL_DF, icao=icao, corrected_bit=None, confirms_address=(iid == 0)
        )

    # The top 17 bits are wrong. Assume IID 0, so the whole remainder is the syndrome.
    corrected_bit = locate_single_bit_error(rem, nbits)
    if corrected_bit is None:
        return None
    fixed = flip_bit(msg, nbits, corrected_bit)
    icao = _aa(fixed, nbits)
    if icao not in known_icaos:
        return None
    return Message(
        fixed, nbits, ALL_CALL_DF, icao=icao, corrected_bit=corrected_bit, confirms_address=False
    )


KNOWN_ADDRESS_TTL_S = 60.0


class KnownAddresses:
    """Addresses confirmed by a clean DF17 or a clean DF11 with IID 0.

    Each stays known for 60 s after its latest confirmation, like dump1090's
    ICAO filter. Times are message times (sample index / 2 MS/s for files), so
    a replay always gives the same result.
    """

    def __init__(self, ttl_s: float = KNOWN_ADDRESS_TTL_S) -> None:
        self.ttl_s = ttl_s
        self._last_confirmed: dict[int, float] = {}

    def __len__(self) -> int:
        return len(self._last_confirmed)

    def confirm(self, icao: int, t_s: float) -> None:
        self._last_confirmed[icao] = t_s

    def at(self, t_s: float) -> Container[int]:
        """The addresses known at time `t_s`, in the form check_message takes."""
        return _KnownAt(self, t_s)

    def is_known(self, icao: int, t_s: float) -> bool:
        last = self._last_confirmed.get(icao)
        return last is not None and t_s - last <= self.ttl_s

    def prune(self, t_s: float) -> None:
        """Forget addresses that have expired by `t_s`."""
        self._last_confirmed = {
            icao: last for icao, last in self._last_confirmed.items() if t_s - last <= self.ttl_s
        }


@dataclass(frozen=True)
class _KnownAt:
    known: KnownAddresses
    t_s: float

    def __contains__(self, icao: object) -> bool:
        return isinstance(icao, int) and self.known.is_known(icao, self.t_s)


def check_and_learn(msg: int, nbits: int, known: KnownAddresses, t_s: float) -> Message | None:
    """check_message against the addresses known at `t_s`, then learn from the result."""
    accepted = check_message(msg, nbits, known.at(t_s))
    if accepted is not None and accepted.confirms_address:
        known.confirm(accepted.icao, t_s)
    return accepted
