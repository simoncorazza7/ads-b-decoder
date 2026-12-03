"""Accuracy and integrity: how far to trust a position, and NIC and Rc from a
position message's type code.

References: The 1090MHz Riddle, "ADS-B uncertainty and integrity"
(https://mode-s.org/1090mhz/content/ads-b/7-uncertainty.html); RTCA DO-260B,
sections 2.2.3.2.7.2 (Tables 2-14 and 2-16 for NIC); readsb's track.c
(compute_nic, compute_rc, compute_v0_nacp, compute_v0_sil), the referee here.

What each number says
---------------------
A position report is only as useful as the confidence that comes with it, and
ADS-B splits that confidence into accuracy (how close the reported position
usually is) and integrity (how far off it could be before the avionics would
notice and say so). Bigger numbers are better for all of them except Rc.

- NACp, navigation accuracy for position (0-11): a 95% bound on the position
  error, from 10 NM or worse (1) to 3 m (11); 0 means unknown. TC 29 and 31.
- NACv, for velocity (0-4): the 95% bound on the horizontal velocity error,
  below 10, 3, 1 or 0.3 m/s; 0 unknown. TC 19 (ME 11-13, called NUCr in
  version 0) and a version 2 surface TC 31.
- NIC, navigation integrity category (0-11), and Rc, its radius of
  containment: the aircraft is within Rc of the reported position unless
  the navigation system has failed without warning. NIC isn't sent as a
  number. It follows from the position message's type code (the encoder picks
  the code by its integrity, which is why there are so many position type
  codes) and, from version 1, from supplement bits sent elsewhere:
    NIC-A   TC 31, ME 44 (versions 1 and 2)
    NIC-B   airborne position, ME 8 (version 2; before, a single-antenna flag)
    NIC-C   version 2 surface TC 31, ME 20
  So the same type code can mean different radii: TC 11 is 75 m with NIC-A
  (and in version 2 NIC-B) set, 0.1 NM without.
- SIL, source integrity level (0-3): how likely the position is to lie outside
  Rc unnoticed: 1e-3, 1e-5 or 1e-7, per flight hour or per sample. Version 2's
  SIL supplement (TC 31, ME 55) says which; readsb's sil_type is "perhour" or
  "persample" from it, and "unknown" for version 1 and for TC 29.
- NIC-baro (0 or 1): whether the barometric altitude is cross-checked.
- GVA, geometric vertical accuracy (version 2, airborne TC 31, ME 49-50): a 95%
  bound on the GNSS height error: 0 unknown or over 150 m, 1 within 150 m, 2
  within 45 m (3 is reserved).
- SDA, system design assurance (version 2, TC 31, ME 31-32): how unlikely a
  fault in the avionics is to produce misleading data: 0 unknown, 1-3 for
  failure probabilities of 1e-3, 1e-5 and 1e-7 per flight hour.

Version 0 sent none of these; its type code was a NUCp, a navigation
uncertainty category, that combined them. readsb (following ED-102A Tables N-7
and N-8) gives a version 0 aircraft the NACp and SIL its position type code
implies: V0_NAC_P and V0_SIL below.

Why readsb is the referee here
------------------------------
aircraft.json's nic and rc are readsb's fields, so this follows readsb's
compute_nic and compute_rc, case for case, and Rc is in whole metres rounded
up as readsb gives it (0.1 NM is 186 m), with 0 (RC_UNKNOWN) for unknown.
pyModeS 3.6 reports the supplement bits but not NIC or Rc: its _uncertainty.py
still has version 1 and 2 NIC tables, but nothing uses them, and they differ
from readsb in places (TC 7 version 1 without NIC-A: NIC 9 there, 8 here; TC
16 version 1 with NIC-A but not NIC-B: 3 there, 2 here; and some radii).

readsb's TC 16 NIC asks for NIC-A and NIC-B in every version, although only
version 2 defines NIC-B; its Rc for the same message follows the version. So a
version 1 TC 16 with NIC-A gets NIC 2 but Rc 7,408 m (4 NM, which is NIC 3's
radius). That is kept, as readsb has it.
"""

RC_UNKNOWN = 0  # readsb's value for an unknown radius of containment

# ED-102A Table N-7 (readsb's compute_v0_nacp): version 0's type codes as NACp.
V0_NAC_P = {
    0: 0,
    5: 11,
    6: 10,
    7: 8,
    8: 0,
    9: 11,
    10: 10,
    11: 8,
    12: 7,
    13: 6,
    14: 5,
    15: 4,
    16: 1,
    17: 1,
    18: 0,
    20: 11,
    21: 10,
    22: 0,
}
# ED-102A Table N-8 (readsb's compute_v0_sil): 2 for any type code with a
# position, 0 for those without one (TC 0, 18 and 22).
V0_SIL = {tc: 0 if tc in (0, 18, 22) else 2 for tc in V0_NAC_P}


def nic_rc(tc: int, version: int, nic_a: int, nic_b: int, nic_c: int) -> tuple[int, int]:
    """NIC and Rc (metres; RC_UNKNOWN if unknown) of a position message with type
    code `tc`, from an aircraft of this ADS-B version with these supplements
    (0 or 1; 0 when not known). Versions other than 1 and 2 read as version 0,
    as in readsb. See the module docstring."""
    a, b, c = bool(nic_a), bool(nic_b), bool(nic_c)
    match tc:
        case 5 | 9 | 20:
            return 11, 8  # 7.5 m
        case 6 | 10 | 21:
            return 10, 25
        case 7:  # surface
            if (version == 2 and a and not c) or (version == 1 and a):
                return 9, 75
            return 8, 186  # 0.1 NM
        case 8:  # surface: only version 2 defines it
            if version != 2 or not (a or c):
                return 0, RC_UNKNOWN
            if a and c:
                return 7, 371  # 0.2 NM
            return (6, 556) if a else (6, 926)  # 0.3 NM, 0.5 NM
        case 11:
            if (version == 2 and a and b) or (version == 1 and a):
                return 9, 75
            return 8, 186  # 0.1 NM
        case 12:
            return 7, 371  # 0.2 NM
        case 13:
            if version == 2:
                rc = {(0, 1): 556, (0, 0): 926, (1, 1): 1112}.get((a, b), RC_UNKNOWN)
            elif version == 1:
                rc = 1112 if a else 926  # 0.6 NM, 0.5 NM
            else:
                rc = 926
            return 6, rc
        case 14:
            return 5, 1852  # 1 NM
        case 15:
            return 4, 3704  # 2 NM
        case 16:
            nic = 3 if a and b else 2  # in every version, as readsb has it
            if version == 2:
                return nic, 7408 if a and b else 14816  # 4 NM, 8 NM
            if version == 1:
                return nic, 7408 if a else 14816
            return nic, 18520  # 10 NM
        case 17:
            return 1, 37040  # 20 NM
        case _:
            return 0, RC_UNKNOWN
