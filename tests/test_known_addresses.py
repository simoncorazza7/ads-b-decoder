"""Known addresses: confirmations, expiry, and check_and_learn."""

from adsb.bits import flip_bit
from adsb.message import KnownAddresses, check_and_learn, from_hex
from tests.vectors import DF0_AP, DF11_ACQ, DF11_IID, DF18_KLM, IDENT_KLM1023

KLM_ICAO = 0x4840D6
DF11_ICAO = 0x484FDE  # DF11_IID and DF11_ACQ


def test_confirmed_address_is_known_for_60_s() -> None:
    known = KnownAddresses()
    known.confirm(KLM_ICAO, 10.0)
    assert KLM_ICAO in known.at(10.0)
    assert KLM_ICAO in known.at(70.0)
    assert KLM_ICAO not in known.at(70.001)
    assert 0x123456 not in known.at(10.0)


def test_reconfirming_extends_the_lifetime() -> None:
    known = KnownAddresses()
    known.confirm(KLM_ICAO, 0.0)
    known.confirm(KLM_ICAO, 50.0)
    assert KLM_ICAO in known.at(109.0)


def test_prune_forgets_expired_addresses() -> None:
    known = KnownAddresses()
    known.confirm(KLM_ICAO, 0.0)
    known.confirm(DF11_ICAO, 30.0)
    known.prune(65.0)
    assert len(known) == 1 and DF11_ICAO in known.at(65.0)


def test_df11_with_iid_is_accepted_only_after_a_confirmation() -> None:
    known = KnownAddresses()
    iid = from_hex(DF11_IID.msg_hex)
    assert check_and_learn(*iid, known, 1.0) is None
    accepted = check_and_learn(*from_hex(DF11_ACQ.msg_hex), known, 2.0)  # IID 0 confirms
    assert accepted is not None and accepted.confirms_address
    assert check_and_learn(*iid, known, 3.0) is not None
    assert check_and_learn(*iid, known, 62.5) is None  # expired


def test_clean_df17_confirms_its_address() -> None:
    known = KnownAddresses()
    assert check_and_learn(*from_hex(IDENT_KLM1023.msg_hex), known, 5.0) is not None
    assert KLM_ICAO in known.at(5.0)


def test_corrected_df17_and_df18_do_not_confirm() -> None:
    known = KnownAddresses()
    msg, nbits = from_hex(IDENT_KLM1023.msg_hex)
    assert check_and_learn(flip_bit(msg, nbits, 60), nbits, known, 1.0) is not None
    assert check_and_learn(*from_hex(DF18_KLM.msg_hex), known, 2.0) is not None
    assert KLM_ICAO not in known.at(2.0)


def test_address_parity_needs_a_confirmed_address() -> None:
    known = KnownAddresses()
    ap = from_hex(DF0_AP.msg_hex)
    assert check_and_learn(*ap, known, 1.0) is None
    known.confirm(0x4B18FE, 1.5)
    accepted = check_and_learn(*ap, known, 2.0)
    assert accepted is not None and accepted.icao == 0x4B18FE
