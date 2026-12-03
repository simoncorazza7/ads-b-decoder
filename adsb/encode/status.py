"""Encode status messages: aircraft status (TC 28 subtype 1), target state and status
(TC 29 subtype 1) and operational status (TC 31). See decode/status.py for the
layouts; each encoder takes the decoder's dataclass (or its fields) and is its
inverse. Reserved bits are left 0.
"""

from adsb.bits import put_me_bits
from adsb.decode.status import (
    HEADING_STEP_DEG,
    QNH_BASE_HPA,
    QNH_STEP_HPA,
    SELECTED_ALT_STEP_FT,
    OperationalStatus,
    TargetState,
)
from adsb.encode.surveillance import encode_id13


def _bit(flag: bool | None) -> int:
    return 1 if flag else 0


def aircraft_status_me(emergency_state: int, squawk: str) -> int:
    """TC 28 subtype 1: an emergency state (0-7, see EMERGENCY_NAMES) and the squawk."""
    if not 0 <= emergency_state <= 7:
        raise ValueError(f"emergency state must be 0-7, not {emergency_state}")
    return (
        put_me_bits(28, 1, 5)
        | put_me_bits(1, 6, 8)
        | put_me_bits(emergency_state, 9, 11)
        | put_me_bits(encode_id13(squawk), 12, 24)
    )


def target_state_me(state: TargetState) -> int:
    """TC 29 subtype 1. Values are rounded to the message's steps; the five mode
    flags are sent (with the mode status bit) only if autopilot isn't None."""
    me = put_me_bits(29, 1, 5) | put_me_bits(1, 6, 7)
    if state.selected_alt_ft is not None:
        raw = round(state.selected_alt_ft / SELECTED_ALT_STEP_FT) + 1
        if not 1 <= raw <= 2047:
            raise ValueError(f"selected altitude {state.selected_alt_ft} ft is out of range")
        me |= put_me_bits(int(state.selected_alt_source == "FMS"), 9, 9)
        me |= put_me_bits(raw, 10, 20)
    if state.qnh_hpa is not None:
        raw = round((state.qnh_hpa - QNH_BASE_HPA) / QNH_STEP_HPA) + 1
        if not 1 <= raw <= 511:
            raise ValueError(f"QNH {state.qnh_hpa} hPa is out of range")
        me |= put_me_bits(raw, 21, 29)
    if state.selected_heading_deg is not None:
        raw = round((state.selected_heading_deg % 360) / HEADING_STEP_DEG) % 512
        me |= put_me_bits(1, 30, 30) | put_me_bits(raw, 31, 39)
    me |= put_me_bits(state.nac_p, 40, 43) | put_me_bits(state.nic_baro, 44, 44)
    me |= put_me_bits(state.sil, 45, 46)
    if state.autopilot is not None:
        me |= put_me_bits(1, 47, 47) | put_me_bits(_bit(state.autopilot), 48, 48)
        me |= put_me_bits(_bit(state.vnav), 49, 49) | put_me_bits(_bit(state.alt_hold), 50, 50)
        me |= put_me_bits(_bit(state.approach), 52, 52) | put_me_bits(_bit(state.lnav), 54, 54)
    return me | put_me_bits(_bit(state.tcas_operational), 53, 53)


def operational_status_me(status: OperationalStatus) -> int:
    """TC 31. nic_baro, sil_supplement and gva are sent only where the subtype
    and version define them (see decode/status.py); SDA, NIC-C and a surface
    NACv are part of the capability class and operational mode codes."""
    if status.subtype not in (0, 1):
        raise ValueError(f"operational status subtype must be 0 or 1, not {status.subtype}")
    return (
        put_me_bits(31, 1, 5)
        | put_me_bits(status.subtype, 6, 8)
        | put_me_bits(status.capability_class, 9, 24)
        | put_me_bits(status.operational_mode, 25, 40)
        | put_me_bits(status.version, 41, 43)
        | put_me_bits(status.nic_supplement_a, 44, 44)
        | put_me_bits(status.nac_p, 45, 48)
        | put_me_bits(status.gva or 0, 49, 50)
        | put_me_bits(status.sil, 51, 52)
        | put_me_bits(status.nic_baro or 0, 53, 53)
        | put_me_bits(status.hrd, 54, 54)
        | put_me_bits(status.sil_supplement or 0, 55, 55)
    )
