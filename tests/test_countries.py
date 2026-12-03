"""The country an ICAO address belongs to (adsb/countries.py), from the address
blocks in tar1090's flags.js (adsb/data/README.md)."""

import pytest

from adsb.countries import AddressBlocks
from adsb.tracker import NON_ICAO


@pytest.fixture(scope="module")
def blocks() -> AddressBlocks:
    return AddressBlocks.load()


@pytest.mark.parametrize(
    ("address", "country", "code"),
    [
        (0x4840D6, "Netherlands", "nl"),  # the KLM test vector
        (0x4D2023, "Malta", "mt"),  # modes1.bin's aircraft, flying near Malta
        (0x40621D, "United Kingdom", "gb"),  # the CPR test vectors
        (0x3C6444, "Germany", "de"),
        (0xA00001, "United States", "us"),
        (0xC03A51, "Canada", "ca"),
        (0x7C1234, "Australia", "au"),
        (0x004000, "Zimbabwe", "zw"),  # the table's first block, at its first address
        (0xF097FF, "ICAO (special use)", None),  # its last, at its last address: no code
    ],
)
def test_addresses_and_their_countries(blocks, address: int, country: str, code) -> None:
    block = blocks.country(address)
    assert block is not None and (block.country, block.code) == (country, code)


@pytest.mark.parametrize(
    ("address", "country"),
    [
        (0x400010, "Bermuda"),  # listed before the United Kingdom's whole block
        (0x406000, "United Kingdom"),
        (0x43EB00, "Guernsey"),
        (0x789123, "Hong Kong"),  # listed before China's whole block
        (0x780000, "China"),
        (0x78A000, "China"),
    ],
)
def test_the_first_block_that_holds_an_address_wins(blocks, address: int, country: str) -> None:
    # As tar1090's findICAORange: a territory listed first takes its addresses.
    assert blocks.country(address).country == country


def test_the_cook_islands_have_their_own_code(blocks) -> None:
    # flags.js gives them "sk", which ISO 3166 gives Slovakia: corrected (adsb/data/README.md).
    assert (blocks.country(0x901000).code, blocks.country(0x505800).code) == ("ck", "sk")


@pytest.mark.parametrize(
    "address", [0x000000, 0x003FFF, 0x0047FF + 1, 0xFFFFFF, 0x4840D6 | NON_ICAO]
)
def test_an_address_in_no_block_has_no_country(blocks, address: int) -> None:
    assert blocks.country(address) is None


def test_all_207_blocks_are_there_in_order(blocks) -> None:
    assert len(blocks.blocks) == 207
    names = [b.country for b in blocks.blocks]
    assert names.index("Hong Kong") < names.index("China")
    assert names.index("Bermuda") < names.index("United Kingdom")
    assert all(b.start <= b.end for b in blocks.blocks)


def test_names_keep_their_accents(blocks) -> None:
    assert blocks.country(0x09E000).country == "São Tomé and Príncipe"


def test_the_table_as_json_for_the_map(blocks) -> None:
    data = blocks.to_json()
    assert data[0] == [0x004000, 0x0047FF, "Zimbabwe", "zw"]
    assert len(data) == 207 and data[-1][3] is None
