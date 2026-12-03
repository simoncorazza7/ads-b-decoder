"""Status messages: aircraft status (TC 28), target state and status (TC 29) and
operational status (TC 31).

Reference: The 1090MHz Riddle (https://mode-s.org/1090mhz/), its chapters on
these messages; RTCA DO-260B, which defines them; and pyModeS's bds61.py,
bds62.py and bds65.py (the referee). ME bits are numbered 1-56.

Why the ADS-B version matters
-----------------------------
ADS-B has been revised: version 0 (DO-260), 1 (DO-260A) and 2 (DO-260B). An
aircraft announces its version in TC 31, and some fields mean different things,
or exist at all, only in some versions. Target state and status is the extreme
case: version 1's (subtype 0) has a different layout altogether, with target
altitude and vertical and horizontal mode indicators. pyModeS reads it with
version 2's layout, which gives nonsense; dump1090-fa and readsb decode it with
its own. Version 1 is rare now, so it is left undecoded here (decided
2026-10-10), and only version 2's (subtype 1) is read.

Aircraft status (TC 28), subtype 1: emergency or priority status
-----------------------------------------------------------------
    6-8    subtype 1
    9-11   emergency state: 0 none, 1 general, 2 lifeguard (medical),
           3 minimum fuel, 4 no communications, 5 unlawful interference,
           6 downed aircraft, 7 reserved
    12-24  the squawk, as the same 13-bit identity code as DF5/21 replies
           (decode/surveillance.py)

Subtype 2 broadcasts an ACAS resolution advisory, the same payload as Comm-B's
BDS 3,0; it isn't decoded (that belongs with stretch goal 4). 0 and 3-7 carry
nothing defined.

Target state and status (TC 29), subtype 1 (DO-260B): what the crew has set
-------------------------------------------------------------------------------
    6-7    subtype 1
    9      selected altitude source: 0 the MCP/FCU (the autopilot panel), 1 the FMS
    10-20  selected altitude: (value - 1) x 32 ft; 0 = unavailable
    21-29  barometric pressure setting (QNH): 800 + (value - 1) x 0.8 hPa; 0 = unavailable
    30     selected heading available
    31-39  selected heading: value x 360/512 degrees
    40-43  NACp, navigation accuracy (position)
    44     NIC-baro: whether the barometric altitude is cross-checked
    45-46  SIL, source integrity level
    47     mode status: whether bits 48-50, 52 and 54 are valid
    48     autopilot engaged     49  VNAV     50  altitude hold
    52     approach mode         53  TCAS operational (always valid)
    54     LNAV

Operational status (TC 31): capabilities, version and integrity
----------------------------------------------------------------
    6-8    subtype: 0 airborne, 1 surface (2-7 reserved: not decoded)
    9-24   capability class codes (kept as a raw 16-bit number: their breakdown
           depends on subtype and version)
    25-40  operational mode codes (raw, likewise)
    41-43  ADS-B version: 0, 1 or 2
    44     NIC supplement A
    45-48  NACp
    49-50  GVA, geometric vertical accuracy (airborne, version 2)
    51-52  SIL
    53     NIC-baro, for airborne messages from version 1 on (for surface ones
           this bit means something else)
    54     heading reference: 0 true north, 1 magnetic north
    55     SIL supplement, version 2 only

Three more fields sit inside the raw codes, in version 2 only, and only when
the codes' first two bits (their format) are 0; they are properties of
OperationalStatus, read where readsb reads them:

    31-32  SDA, system design assurance (in the operational mode codes)
    17-19  NACv, for a surface aircraft (in its capability class codes)
    20     NIC supplement C, likewise

decode/integrity.py says what NACp, GVA, SDA and the NIC supplements mean.
pyModeS decodes none of GVA, SDA, NIC-C or the surface NACv; tests check the
last three against its raw codes.
"""

from dataclasses import dataclass

from adsb.bits import me_bits
from adsb.decode.surveillance import decode_id13

# readsb's names for the emergency states (aircraft.json's "emergency").
EMERGENCY_NAMES = (
    "none",
    "general",
    "lifeguard",
    "minfuel",
    "nordo",
    "unlawful",
    "downed",
    "reserved",
)
SELECTED_ALT_STEP_FT = 32
QNH_BASE_HPA, QNH_STEP_HPA = 800, 0.8
HEADING_STEP_DEG = 360 / 512


@dataclass(frozen=True)
class AircraftStatus:
    """TC 28 subtype 1."""

    emergency_state: int  # an index into EMERGENCY_NAMES
    squawk: str


@dataclass(frozen=True)
class TargetState:
    """TC 29 subtype 1 (DO-260B)."""

    selected_alt_ft: int | None
    selected_alt_source: str | None  # "MCP/FCU" or "FMS"; None with no selected altitude
    qnh_hpa: float | None
    selected_heading_deg: float | None
    nac_p: int
    nic_baro: int
    sil: int
    autopilot: bool | None  # these five are None when the mode status bit is clear
    vnav: bool | None
    alt_hold: bool | None
    approach: bool | None
    lnav: bool | None
    tcas_operational: bool


@dataclass(frozen=True)
class OperationalStatus:
    """TC 31, subtypes 0 (airborne) and 1 (surface)."""

    subtype: int
    version: int
    nic_supplement_a: int
    nac_p: int
    sil: int
    hrd: int  # heading reference: 0 true north, 1 magnetic north
    nic_baro: int | None  # airborne, version 1 or 2 only
    sil_supplement: int | None  # version 2 only
    capability_class: int
    operational_mode: int
    gva: int | None = None  # airborne, version 2 only

    @property
    def sda(self) -> int | None:
        """ME 31-32: version 2, operational mode format (ME 25-26) 0."""
        if self.version != 2 or self.operational_mode >> 14:
            return None
        return (self.operational_mode >> 8) & 0b11

    def _surface_capability(self, shift: int, mask: int) -> int | None:
        """A field of a version 2 surface aircraft's capability class codes, whose
        format (ME 9-10) is 0. ME bit n is bit 24 - n of the 16-bit codes."""
        if self.version != 2 or self.subtype != 1 or self.capability_class >> 14:
            return None
        return (self.capability_class >> shift) & mask

    @property
    def nac_v(self) -> int | None:
        """ME 17-19 of a version 2 surface status."""
        return self._surface_capability(5, 0b111)

    @property
    def nic_supplement_c(self) -> int | None:
        """ME 20 of a version 2 surface status."""
        return self._surface_capability(4, 1)


def decode_aircraft_status(msg: int) -> AircraftStatus | None:
    """TC 28 from a 112-bit DF17/18 message; None unless subtype 1."""
    if me_bits(msg, 6, 8) != 1:
        return None
    return AircraftStatus(me_bits(msg, 9, 11), decode_id13(me_bits(msg, 12, 24)))


def decode_target_state(msg: int) -> TargetState | None:
    """TC 29 from a 112-bit DF17/18 message; None unless subtype 1 (DO-260B)."""
    if me_bits(msg, 6, 7) != 1:
        return None
    alt = me_bits(msg, 10, 20)
    qnh = me_bits(msg, 21, 29)
    modes_valid = me_bits(msg, 47, 47) == 1

    def mode(bit: int) -> bool | None:
        return me_bits(msg, bit, bit) == 1 if modes_valid else None

    return TargetState(
        selected_alt_ft=(alt - 1) * SELECTED_ALT_STEP_FT if alt else None,
        selected_alt_source=("FMS" if me_bits(msg, 9, 9) else "MCP/FCU") if alt else None,
        qnh_hpa=QNH_BASE_HPA + (qnh - 1) * QNH_STEP_HPA if qnh else None,
        selected_heading_deg=(
            me_bits(msg, 31, 39) * HEADING_STEP_DEG if me_bits(msg, 30, 30) else None
        ),
        nac_p=me_bits(msg, 40, 43),
        nic_baro=me_bits(msg, 44, 44),
        sil=me_bits(msg, 45, 46),
        autopilot=mode(48),
        vnav=mode(49),
        alt_hold=mode(50),
        approach=mode(52),
        lnav=mode(54),
        tcas_operational=me_bits(msg, 53, 53) == 1,
    )


def decode_operational_status(msg: int) -> OperationalStatus | None:
    """TC 31 from a 112-bit DF17/18 message; None for the reserved subtypes 2-7."""
    subtype = me_bits(msg, 6, 8)
    if subtype not in (0, 1):
        return None
    version = me_bits(msg, 41, 43)
    return OperationalStatus(
        subtype=subtype,
        version=version,
        nic_supplement_a=me_bits(msg, 44, 44),
        nac_p=me_bits(msg, 45, 48),
        sil=me_bits(msg, 51, 52),
        hrd=me_bits(msg, 54, 54),
        nic_baro=me_bits(msg, 53, 53) if subtype == 0 and version >= 1 else None,
        sil_supplement=me_bits(msg, 55, 55) if version == 2 else None,
        capability_class=me_bits(msg, 9, 24),
        operational_mode=me_bits(msg, 25, 40),
        gva=me_bits(msg, 49, 50) if subtype == 0 and version == 2 else None,
    )
