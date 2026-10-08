"""Sanity checks on the test-vector table itself, independent of any decoder."""

import math
import string

import pytest

from tests.vectors import ALL_VECTORS, ANGLE_TOL_DEG, GS_TOL_KT, VEL_GROUND, Vector

UPPER_HEX = set(string.digits + "ABCDEF")


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_message_is_112_bits_of_uppercase_hex(vec: Vector) -> None:
    assert len(vec.msg_hex) == 28
    assert set(vec.msg_hex) <= UPPER_HEX


@pytest.mark.parametrize("vec", ALL_VECTORS, ids=lambda v: v.msg_hex)
def test_icao_matches_hex_digits_3_to_8(vec: Vector) -> None:
    # Bits 9-32 are hex digits 3-8 (1-indexed), so this needs no bit helpers.
    assert vec.icao == vec.msg_hex[2:8]


def test_ground_velocity_components_agree_with_speed_and_track() -> None:
    v = VEL_GROUND
    assert math.hypot(v.v_e_kt, v.v_n_kt) == pytest.approx(v.gs_kt, abs=GS_TOL_KT)
    track = math.degrees(math.atan2(v.v_e_kt, v.v_n_kt)) % 360
    assert track == pytest.approx(v.track_deg, abs=ANGLE_TOL_DEG)
