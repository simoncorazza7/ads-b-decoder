# adsb/data

## WMM.COF: World Magnetic Model 2025 coefficients

The Gauss coefficients of the World Magnetic Model 2025 (WMM2025), valid from
2025.0 to 2030.0. `adsb/geomag.py` reads them to find the magnetic declination,
which turns a magnetic heading (Comm-B BDS 6,0) into a true one for winds.

- Source: NOAA National Centers for Environmental Information (NCEI),
  <https://www.ncei.noaa.gov/products/world-magnetic-model>, the "WMM2025
  Coefficient File": `WMM2025COF.zip`, downloaded 2026-10-10 from
  <https://www.ncei.noaa.gov/sites/default/files/2024-12/WMM2025COF.zip>
  (42,887 bytes, SHA-256
  `2e76569370d081f2cd7919490218bd094ca9afde347b198eff5621e0af460d03`).
- This file is that archive's `WMM2025COF/WMM.COF`, unchanged (4,554 bytes,
  SHA-256 `dfa8597825af4e0b87ff4198a5b4fb661b3c49f4cd090cd0164e0259b075582f`).
  Its header line reads `2025.0  WMM-2025  11/13/2024`, as NOAA's README says
  it should.
- The archive's test values are in `tests/golden/WMM2025_TestValues.txt`, also
  unchanged (SHA-256
  `e6975b093dddeb6153e0b23cc418425c438167e7c5b1dd795da379cb654f5819`).

Citation: NOAA NCEI Geomagnetic Modeling Team; British Geological Survey. 2024:
World Magnetic Model 2025. NOAA National Centers for Environmental Information.
<https://doi.org/10.25921/aqfd-sd83>.

Notice (17 U.S.C. 403): the World Magnetic Model is material produced by the
U.S. Government (NOAA NCEI, with the British Geological Survey, for the U.S.
National Geospatial-Intelligence Agency and the U.K. Defence Geographic Centre).
NCEI states that it is in the public domain and not subject to copyright.

## icao_ranges.csv: ICAO address blocks by country

The blocks of 24-bit aircraft addresses ICAO allocates to each state, from the
appendix to Chapter 9 of Annex 10, Volume III. `adsb/countries.py` reads them to
name the country an aircraft is registered in: in the terminal table, and on
the web map through `data/countries.json`, which `run --json` writes.

- Source: tar1090's `html/flags.js`, <https://github.com/wiedehopf/tar1090>, at
  commit `28d21edcf86182eb066b569af916feb4085656ac` (2025-11-10), the last to
  change it; downloaded 2026-12-03 from
  <https://raw.githubusercontent.com/wiedehopf/tar1090/28d21edcf86182eb066b569af916feb4085656ac/html/flags.js>
  (17,417 bytes, SHA-256
  `60fc11da3bec083bf1f12d863d23ad89de223a14ce9543a8bb6d77e66fb1937f`). Its
  comment says the table was "mostly generated from the assignment table in the
  appendix to Chapter 9 of Annex 10 Vol III, Second Edition, July 2007 (with
  amendments through 88-A, 14/11/2013)".
- Made with `python -I docs/make_icao_ranges.py flags.js adsb/data/icao_ranges.csv`:
  its 207 blocks, in its order, as hex start and end, country and code. Order
  matters: an address belongs to the first block that holds it, so a territory
  (Bermuda, the Cayman Islands, ...) is listed before the United Kingdom's whole
  block, and Hong Kong before China's.
- One correction: flags.js gives the Cook Islands (901000-9017FF) the code `sk`,
  which ISO 3166 gives Slovakia; here it is `ck`. `tests/test_countries.py`
  checks both.

Licence: tar1090 is licensed under the GNU General Public License, version 2
or later (its `LICENSE` file). What this file takes from it is the list of
address blocks and the states they are allocated to, which is ICAO's
allocation; the table and its source are recorded here so either can be
checked or replaced.
