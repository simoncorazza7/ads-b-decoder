"""CRC-24, the syndrome table and single-bit correction (M1 acceptance criteria 1-3)."""

from itertools import combinations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pyModeS.util import crc as referee_crc

from adsb.bits import flip_bit
from adsb.crc import GENERATOR, correct_single_bit, parity, remainder, syndrome
from tests.vectors import ALL_VECTORS, Vector

PI_MASK = 0xFFFFFF

messages = st.sampled_from([56, 112]).flatmap(
    lambda n: st.tuples(st.integers(0, (1 << n) - 1), st.just(n))
)


def to_hex(msg: int, nbits: int) -> str:
    return format(msg, f"0{nbits // 4}X")


def vector_ints() -> list[int]:
    return [int(v.msg_hex, 16) for v in ALL_VECTORS]


# --- The generator --------------------------------------------------------


def test_generator_has_degree_24() -> None:
    assert GENERATOR.bit_length() == 25


def test_generator_has_an_even_number_of_terms() -> None:
    # This is why a 2-bit error can never pass for a 1-bit one: see the crc.py docstring.
    assert bin(GENERATOR).count("1") % 2 == 0


# --- Criterion 1: every vector has remainder 0 -----------------------------


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_every_vector_has_remainder_zero(vec: Vector) -> None:
    assert remainder(int(vec.msg_hex, 16), 112) == 0


# --- Agreement with the referee ------------------------------------------


@given(messages)
def test_remainder_matches_pymodes(case: tuple[int, int]) -> None:
    msg, nbits = case
    assert remainder(msg, nbits) == referee_crc(to_hex(msg, nbits))


@given(messages)
def test_parity_makes_remainder_zero(case: tuple[int, int]) -> None:
    msg, nbits = case
    with_pi = (msg & ~PI_MASK) | parity(msg, nbits)
    assert remainder(with_pi, nbits) == 0
    assert referee_crc(to_hex(with_pi, nbits)) == 0


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_parity_reproduces_each_vectors_pi_field(vec: Vector) -> None:
    msg = int(vec.msg_hex, 16)
    assert parity(msg, 112) == msg & PI_MASK


# --- The syndrome table ---------------------------------------------------


def test_single_bit_syndromes_are_nonzero_and_distinct() -> None:
    syndromes = [syndrome(pos, 112) for pos in range(1, 113)]
    assert 0 not in syndromes
    assert len(set(syndromes)) == 112


def test_short_message_syndromes_are_the_last_56_long_ones() -> None:
    # Bit p of a 56-bit message and bit p + 56 of a 112-bit one are both x^(56 - p).
    for pos in range(1, 57):
        assert syndrome(pos, 56) == syndrome(pos + 56, 112)


@pytest.mark.parametrize("pos", [1, 56, 112])
def test_syndrome_is_the_remainder_of_a_single_set_bit(pos: int) -> None:
    assert syndrome(pos, 112) == remainder(flip_bit(0, 112, pos), 112)


# --- Criterion 2: single-bit errors outside the DF are corrected exactly ---


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_every_single_bit_error_outside_df_is_corrected(vec: Vector) -> None:
    msg = int(vec.msg_hex, 16)
    for pos in range(6, 113):
        assert correct_single_bit(flip_bit(msg, 112, pos), 112) == (msg, pos)


@pytest.mark.parametrize("pos", range(1, 6))
def test_df_bits_are_never_corrected(pos: int) -> None:
    for msg in vector_ints():
        assert correct_single_bit(flip_bit(msg, 112, pos), 112) is None


def test_clean_message_needs_no_correction() -> None:
    for msg in vector_ints():
        assert correct_single_bit(msg, 112) is None


# --- Criterion 3: no 2-bit error is miscorrected ---------------------------


def test_no_two_bit_error_is_miscorrected() -> None:
    patterns = list(combinations(range(1, 113), 2))
    assert len(patterns) == 6216
    for msg in vector_ints():
        for a, b in patterns:
            damaged = flip_bit(flip_bit(msg, 112, a), 112, b)
            assert correct_single_bit(damaged, 112) is None, (a, b)


def test_no_two_bit_syndrome_equals_any_single_bit_syndrome() -> None:
    # Stronger than the criterion: this holds for bits 1-5 too, so the DF rule is
    # never what saves us. It covers 56-bit messages as well, whose syndromes are
    # the last 56 of these.
    singles = {syndrome(pos, 112) for pos in range(1, 113)}
    for a, b in combinations(range(1, 113), 2):
        double = syndrome(a, 112) ^ syndrome(b, 112)
        assert double != 0
        assert double not in singles


def test_no_four_bit_error_has_remainder_zero() -> None:
    # Two different 2-bit patterns sharing a syndrome would make a 4-bit multiple
    # of G. None exists, so 3- and 4-bit errors are never miscorrected either.
    doubles = [syndrome(a, 112) ^ syndrome(b, 112) for a, b in combinations(range(1, 113), 2)]
    assert len(set(doubles)) == len(doubles)
