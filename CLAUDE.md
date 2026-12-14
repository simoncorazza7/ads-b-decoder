# CLAUDE.md: ADS-B / Mode S decoder

A from-scratch 1090 MHz decoder. Raw RTL-SDR IQ samples go in; a live aircraft table, an `aircraft.json` feed and a web map come out. It is built without hardware, against a recorded sample file and synthetic signals. Live RTL-SDR input comes last.

- **Owner:** Simon, a mechatronics student who is comfortable with Python, C++, signals and controls but new to Mode S. This project is for learning the protocol, so clarity beats cleverness.
- **Timebox:** milestones M0–M7 done by 2026-10-22. M8 waits for hardware.

## Working rules

1. **Plan, then build.** Start each milestone by proposing a short plan (files, functions, tests), and wait for approval before writing code. Work through the milestones in order.
2. **Write tests first** for anything that touches bits. Every decoder and encoder function gets unit tests.
3. **Treat the referees as ground truth.** pyModeS (for field decoding) and dump1090 (for demodulation) define correct behaviour.
   - When we disagree with a referee, fix our code.
   - Never edit expected values, loosen tolerances or skip tests to get a pass.
   - If you think a referee or test vector is wrong, stop and explain why instead.
   - Documented exceptions, each decided with Simon: GNSS height in TC 20–22 follows dump1090-fa
     and readsb, not pyModeS (see **Altitude** below; decided 2026-12-03).
   - NIC and Rc follow readsb's compute_nic and compute_rc, not pyModeS 3.6: it reports the
     supplement bits but not NIC or Rc, and its unused tables differ from readsb in places
     (TC 7 version 1 without NIC-A: 9 there, readsb 8; TC 16 version 1 with NIC-A but not NIC-B:
     3 there, readsb 2; some radii). `adsb/decode/integrity.py` explains; decided 2026-12-14.
4. **Make small, green commits.** Run `pytest` and `ruff check` before every commit. Commit after each passing step, with a message saying what changed and why.
5. **Explain the tricky parts.** CPR, CRC syndromes, Gillham altitude and the demodulator heuristics each get a docstring that explains the idea and points to the relevant reference section.
6. **Ask before adding dependencies** beyond the ones listed below.
7. **Receive only.** Nothing in this repo transmits or drives a transmitter. Synthetic signals are only ever written to files.
8. **Stay cross-platform.** The main machine runs Windows, so:
   - use `pathlib`
   - write no bash-only scripts
   - use commands that work in any shell
9. **Keep the status checklist at the bottom current.** Tick a milestone only when every one of its acceptance criteria passes.

## Stack and commands

- **Runtime:** Python ≥ 3.11 and NumPy. Later, optionally: Numba (M6) and pyrtlsdr (M8).
- **Dev only:** pytest, hypothesis, ruff, matplotlib, pyModeS ≥ 3.6.
- **Web map:** a single static `public/index.html` that loads Leaflet from a CDN, with no build step.

**pyModeS is a test-only referee; never import it from `adsb/`.** It is version 3, which replaced the v2 per-field functions (`pms.adsb.callsign()` and friends) with a single call. Most tutorials online still show v2. The calls to use:

- `pyModeS.decode(hex)` returns a dict with keys such as `crc_valid`, `typecode`, `callsign`, `altitude`, `cpr_format`, `cpr_lat`, `cpr_lon`, `groundspeed`, `track`, `vertical_rate`, `heading` and `airspeed`.
- `pyModeS.decode(list_of_hex, timestamps=[...])` decodes a batch and pairs even/odd CPR frames into positions. It returns one dict per message, and once a pair resolves it puts the position on *both* frames of the pair, so read the newer frame's entry.
- `pyModeS.decode(hex, reference=(lat, lon))` does single-message local position decoding.
- `from pyModeS import util`: `util.crc(hex)`, `util.icao(hex)` and `util.df(hex)` give any message's CRC remainder, address and DF. For address/parity DFs, `icao` is the remainder.
- `groundspeed` is reported as an integer, so compare our value within 1 kt.

Planned CLI (keep this list in sync as commands are built):

```
py -3.14 -m venv .venv                              # macOS/Linux: python3 -m venv .venv
.venv\Scripts\activate                              # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,fast]"                        # fast = Numba, for the M6 fast path
pip install -e ".[sdr]"                             # sdr = pyrtlsdr, for --rtlsdr (M8); also needs librtlsdr
python data/fetch_modes1.py                         # the test recording, checked by SHA-256 (data/README.md)
python data/fetch_aircraft_db.py                    # registrations and types by address (optional; data/README.md)
adsb --version                                      # `adsb` is pip's command for `python -m adsb`
pytest -q
pytest -q --hypothesis-profile=thorough             # 5,000 examples per test (~10 min); before ticking a milestone
ruff check --no-cache .                             # no cache: a test written before its module
                                                    # can keep a stale import order (CI has none)
ruff format .
python -m adsb decode --ifile data/modes1.bin       # AVR lines + decoded fields
python -m adsb decode --ifile data/modes1.bin --reference   # the same, via the readable (slow) demod.py
python -m adsb run --ifile data/modes1.bin --json public/data
python -m adsb run --ifile data/bench60.bin --json public/data --realtime --receiver 52.0,4.5   # replay for the map
python -m adsb run --ifile data/bench60.bin --json public/data --realtime --wall-clock   # replay stamped as if live
python -m adsb run --ifile data/modes1.bin --sbs -          # SBS-1 (BaseStation) lines; --sbs FILE to a file
python -m adsb run --stdin --sbs-port 30003                # SBS-1 to TCP clients (127.0.0.1; --sbs-host to share)
python -m adsb run --stdin --beast-port 30005              # Beast binary frames, likewise (--beast FILE|-, --beast-host)
python -m adsb synth --scenario --aircraft 20 --minutes 5 --snr 15 --out data/scenario.bin
python -m adsb synth --messages msgs.txt --snr 20 --out data/msgs.bin   # hex or AVR lines
python -m adsb serve                                # the web map at http://127.0.0.1:8080/ (run alongside `run --json`)
python -m adsb serve --host 0.0.0.0                 # the same to the network, e.g. an LED display (docs/led_display.md)
rtl_sdr -f 1090000000 -s 2000000 - | python -m adsb run --stdin --json public/data   # live (M8); pipe in cmd or WSL
python -m adsb run --rtlsdr --json public/data     # live, straight from the dongle (--gain, --ppm, --device-index)
python -m adsb run --ifile data/bench60.bin --log data/sightings.jsonl   # a line per aircraft as it leaves
python -m adsb sightings data/sightings.jsonl       # the log summed up: days, types, airlines, farthest
python -m adsb run --stdin --watch watchlist.txt    # alert when a watched aircraft is heard (watchlist.example.txt)
python -m adsb check --rtlsdr                       # receiver health: noise floor, clipping, messages, hints (or --ifile)
python -m adsb record --seconds 60 --out data/first.bin   # the dongle's raw samples, to replay with --ifile
python docs/m4_synthetic.py                         # M4 evidence: 20 dB criterion and SNR plot (~6 min)
python docs/m5_evidence.py                          # M5 evidence: scenario end to end, modes1 vs pyModeS (~5 min)
python docs/m6_benchmark.py                         # M6 evidence: demodulator throughput (~2 min; on mains power)
python docs/dump1090_evidence.py                    # M3/M4 evidence against dump1090 (it says what to run in WSL)
python docs/m8_soak.py                              # M8 soak: an hour of signal through `run --stdin` (~10 min on mains)
python docs/gain_sweep.py                           # the dongle's best gain: check at each step, twice (~8 min)
python docs/signal_plot.py --ifile data/modes1.bin  # raw byte histogram and real pulses, from any recording
python docs/m8_live.py                              # M8 criterion: the live hour from the dongle, writes docs/m8_live.md
python docs/range_plot.py                           # polar range plot: synthetic demo, or --from public/data/range.json
python -I docs/make_icao_ranges.py flags.js adsb/data/icao_ranges.csv   # the country table, from tar1090 (adsb/data/README.md)
```

## Layout

```
adsb/
  __main__.py     CLI: decode | run | check | record | synth | serve | sightings
  config.py       loads config.toml, overlaid by config.local.toml (receiver location)
  io.py           IQ byte format and sources (file, stdin); chunking with overlap
  rtlsdr.py       the dongle via pyrtlsdr (optional): tuning, asynchronous reads, dropped blocks
  demod.py        magnitude, noise floor, preamble detection, bit slicing, RSSI (the reference)
  demod_fast.py   demod.py's decisions, faster: retries precomputed on a thread pool (default)
  demod_kernels.py  Numba kernels for demod_fast.py (the optional "fast" extra)
  crc.py          CRC-24, syndrome table, single-bit correction
  message.py      Message dataclass; DF, length, ICAO; CRC policy per DF
  bits.py         1-indexed bit-field helpers
  decode/         ident.py, altitude.py, position.py (CPR), velocity.py, status.py (TC 28/29/31),
                  surveillance.py (DF0/4/5/16/20/21), commb.py (Comm-B registers and their inference),
                  surface.py (TC 5-8: movement, ground track, surface CPR),
                  integrity.py (NIC and Rc from type code and supplements, version 0's NACp and SIL)
  encode/         encoders for the same message types
  meteo.py        wind and temperature from Comm-B speeds and heading
  geomag.py       World Magnetic Model (declination); coefficients in adsb/data/WMM.COF
  coverage.py     range outline: the farthest position heard in each 5-degree sector
  countries.py    the country an ICAO address belongs to; blocks in adsb/data/icao_ranges.csv
  aircraftdb.py   registration, type and operator by address, from tar1090-db's aircraft.csv.gz
  sightings.py    the sightings log (`run --log`) summed up, for `adsb sightings`
  watch.py        the watchlist (`run --watch`): rules by type, callsign, registration, flags, ...
  health.py       receiver health for `check`: noise floor, clipping, message stats, hints
  stats.py        stats.json as dump1090-fa writes it: samples, preambles, signal, CPR outcomes, tracks, CPU
  tracker.py      aircraft table, CPR pairing, sanity checks, expiry
  output.py       AVR lines, aircraft.json, receiver.json and antirez's data.json writers, real-time pacing
  sbs.py          SBS-1 (BaseStation) lines, as dump1090-fa writes them
  beast.py        Beast binary frames (12 MHz timestamp, signal byte, escaping), as dump1090-fa's
  net.py          a TCP port that sends the same bytes to every client (the SBS and Beast feeds)
  serve.py        static web server for public/ (`python -m adsb serve`); data/ also at dump1090's paths
  synth.py        synthetic IQ signal: PPM bursts, receiver filter, impairments, noise
  scenario.py     synthetic traffic: aircraft paths, message schedules, ground truth
public/index.html  the web map (Leaflet) and a sortable aircraft list; reads public/data/*.json
tests/            vectors.py, golden/, test_*.py
docs/             plots and investigation notes
data/             recordings and synthetic files with *.truth.jsonl (all gitignored); data/README.md
.github/workflows/tests.yml  CI: ruff and pytest on Windows and Ubuntu, Python 3.14 and 3.11
config.toml       defaults; config.local.toml (gitignored) holds the receiver location
```

## Conventions

- **Messages:** internally a message is a Python `int` plus its bit length. Hex strings (uppercase) appear only at I/O boundaries.
- **Bit fields:** read them with helpers that use **1-indexed, inclusive** positions, numbered exactly as the references number them, so the code reads like the spec (`me_bits(msg, 23, 39)`).
- **Units:** use protocol units throughout (feet, knots, ft/min, degrees), and put the unit in identifiers (`alt_baro_ft`, `gs_kt`). JSON output uses readsb's field names.
- **Timestamps:** for file input, derive time from the sample index (÷ 2,000,000) so replays are deterministic. Live input uses the wall clock.
- **Positions:** WGS-84 degrees, with longitude wrapped into [−180, 180).
- **Code style:** type hints everywhere, dataclasses for messages and aircraft state, and no global state.
- **Privacy:** the receiver location never goes in git. Read it from `config.local.toml`.

## Protocol essentials

If anything here disagrees with the references, the references win. They are:

- *The 1090 Megahertz Riddle* by Junzi Sun, free at mode-s.org
- the pyModeS source
- the dump1090 and readsb sources

**Signal.** RTL-SDR raw files hold interleaved unsigned 8-bit I/Q centred near 127.5, sampled at 2.0 MS/s, so one sample is 0.5 µs. Magnitude is `sqrt((I-127.5)**2 + (Q-127.5)**2)`.

**Preamble.**

- Four 0.5 µs pulses start at 0, 1.0, 3.5 and 4.5 µs.
- At 2 MS/s, the high samples sit at offsets 0, 2, 7 and 9. The low ones sit at 1, 3–6, 8 and 10–15.
- Data starts at offset 16.
- Real signals aren't sample-aligned, so energy spills into neighbouring samples. Messages about half a sample off are the hard case. Once a first version works, study how dump1090 and readsb handle them.

**Bits.** Bits use pulse-position modulation at 1 µs per bit, so 2 samples per bit. If the first sample is greater than the second, the bit is 1; otherwise it is 0. Keep `abs(a - b)` for each bit as a confidence score.

**Length.** The DF is bits 1–5. If DF ≥ 16 the message is 112 bits; otherwise it is 56 bits.

**DF17/18 layout.**

| Bits | Field |
|---|---|
| 1–5 | DF |
| 6–8 | CA/CF |
| 9–32 | ICAO address |
| 33–88 | ME |
| 89–112 | PI (parity) |

**CRC-24.** The generator is `0x1FFF409`. Polynomial division of a whole valid DF17/18 message, parity included, leaves remainder 0.

- **DF11:** the parity can carry an interrogator ID in its low bits. Follow dump1090-fa's and readsb's acceptance rule.
- **DF0/4/5/16/20/21 (stretch):** these use address/parity, so the remainder *is* the ICAO address. Accept only addresses already confirmed by a DF11 or DF17.
- **Error correction:** the CRC is linear, so a single-bit error's remainder (its syndrome) identifies the bit.
  - Precompute one syndrome per bit position.
  - Never correct bits 1–5 (the DF).
  - Count corrected messages separately.
  - Do no 2-bit correction.

**Type codes (ME bits 1–5).**

| Type code | Meaning |
|---|---|
| 1–4 | identification |
| 5–8 | surface position |
| 9–18 | airborne position (baro altitude) |
| 19 | airborne velocity |
| 20–22 | airborne position (GNSS height) |
| 28 | aircraft status |
| 29 | target state and status |
| 31 | operational status |

**Identification (TC 1–4).**

- ME 6–8 is the emitter category.
- ME 9–56 holds eight 6-bit characters: 1–26 → A–Z, 32 → space, 48–57 → 0–9. Any other value is invalid; show it as `#`, as pyModeS does.
- Strip leading and trailing spaces (pyModeS strips both ends); keep inner spaces.

**Airborne position (TC 9–18).**

| ME bits | Field |
|---|---|
| 9–20 | altitude |
| 21 | T |
| 22 | F (0 even, 1 odd) |
| 23–39 | LAT-CPR |
| 40–56 | LON-CPR |

**Altitude (12-bit field).** Bit 8 of the field is Q.

- If Q = 1, delete it and read the remaining 11 bits as N. Altitude = `25*N - 1000` ft.
- If Q = 0, the altitude is Gillham-coded in 100 ft steps: a Gray-coded 500 ft count (D2 D4 A1 A2 A4 B1 B2 B4)
  and a 100 ft count (C1 C2 C4) that runs down when the 500 ft count is odd; altitude = 500 n500 + 100 n100
  - 1300 ft. `adsb/decode/altitude.py` explains it; all 2,048 Q = 0 fields match pyModeS.
- All zeros means unavailable.
- TC 20–22 put GNSS height (above the WGS-84 ellipsoid) in this field. dump1090-fa and readsb read it
  with this same code; pyModeS and the Riddle read the 12 bits as whole metres, which can't exceed
  4,095 m (13,435 ft), below a cruising airliner. We follow dump1090-fa and readsb, an exception to
  pyModeS, decided 2026-12-03; `tests/test_position.py` pins pyModeS's different reading.

**CPR (airborne).** These formulas were checked against pyModeS on 3,000 random positions across all four hemispheres. `mod` means floor modulo (Python `%`), never C's `fmod`; the difference matters for negative coordinates.

Never take `floor(x/d)` and `x mod d` from separate operations. In floating point the division is rounded but the `mod` is exact, so at a zone edge they can disagree by one and place the aircraft a whole zone (hundreds of km) away. Use one `floor` (local decode) or one `divmod` (encode), as below. Hypothesis found this in M2, and `test_round_trips_at_every_zone_edge` guards it.

```
NZ = 15;  dlat_even = 360/60;  dlat_odd = 360/59
lat_e, lon_e, lat_o, lon_o = CPR field / 2**17            # fractions in [0, 1)

NL(lat) = floor(2*pi / acos(1 - (1 - cos(pi/(2*NZ))) / cos(pi*abs(lat)/180)**2))
          with NL(0) = 59, NL(±87) = 2, NL(|lat| > 87) = 1

Global decode: one even + one odd frame, same aircraft, at most 10 s apart
  j        = floor(59*lat_e - 60*lat_o + 0.5)
  Lat_even = dlat_even * ((j mod 60) + lat_e)            # if >= 270: -= 360
  Lat_odd  = dlat_odd  * ((j mod 59) + lat_o)            # if >= 270: -= 360
  if NL(Lat_even) != NL(Lat_odd): discard the pair         # straddles a zone boundary
  even newer: Lat = Lat_even; nl = NL(Lat); ni = max(nl, 1);     frac = lon_e
  odd newer:  Lat = Lat_odd;  nl = NL(Lat); ni = max(nl - 1, 1); frac = lon_o
  if abs(Lat) > 90: discard the pair                         # impossible: corrupt frames
  m   = floor(lon_e*(nl - 1) - lon_o*nl + 0.5)
  Lon = (360/ni) * ((m mod ni) + frac)                     # if >= 180: -= 360

Local decode: one frame, reference within 180 NM; i = 0 even, 1 odd
  dlat = 360/(60 - i)
  j    = floor(lat_ref/dlat - lat_cpr + 0.5)               # one floor, as pyModeS
  Lat  = dlat * (j + lat_cpr)
  dlon = 360/max(NL(Lat) - i, 1)
  m    = floor(lon_ref/dlon - lon_cpr + 0.5)
  Lon  = dlon * (m + lon_cpr)                              # wrap into [-180, 180)

Encode (for synthetic data and round-trip tests); i = 0 even, 1 odd
  dlat = 360/(60 - i)
  zone, rem = divmod(lat, dlat)                            # one divmod, never two ops
  yz   = floor(2**17 * rem/dlat + 0.5)
  rlat = dlat * (yz/2**17 + zone)
  dlon = 360/max(NL(rlat) - i, 1)
  xz   = floor(2**17 * (lon mod dlon)/dlon + 0.5)
  LAT-CPR = yz mod 2**17;  LON-CPR = xz mod 2**17
```

Position policy:

- An aircraft's first fix must come from a global decode. After that, local decoding against its last known position is fine.
- Every new fix must pass a speed sanity check against the previous one. Document the threshold.
  - Chosen in M5 (adsb/tracker.py): at most 1,500 kt x elapsed + 2 km from the previous fix (pyModeS's
    numbers); pairs within 10 s decode globally, otherwise local against a fix at most 30 s old; three
    rejections in a row reset the track; fixes beyond `max_range_nm` of a known receiver are refused.
  - A track whose last fix is older than 30 s resumes from one frame decoded against the receiver,
    if that fix was within 150 NM of it. The receiver never gives a first fix.
  - Surface positions (TC 5-8, `adsb/decode/surface.py`): the same policy with their own frames,
    never paired with airborne ones. Surface CPR zones span 90 degrees, so a pair needs a reference
    to choose among answers 90 degrees apart: the aircraft's last fix, else the receiver (none: no
    fix, as pyModeS). A lone surface frame decodes against a fix at most 30 s old (within 45 NM).

**Velocity (TC 19).** The subtype is in ME 6–8.

Subtypes 1–2 carry ground speed (subtype 2 is supersonic: multiply by 4).

| ME bits | Field |
|---|---|
| 14 | E-W sign (1 = west) |
| 15–24 | E-W speed |
| 25 | N-S sign (1 = south) |
| 26–35 | N-S speed |

Each speed is value − 1 kt, and 0 means unavailable. Then `gs = hypot(v_e, v_n)` and `track = degrees(atan2(v_e, v_n)) mod 360`.

Subtypes 3–4 carry airspeed (subtype 4: multiply by 4).

| ME bits | Field |
|---|---|
| 14 | heading-available flag |
| 15–24 | heading × 360/1024 (magnetic) |
| 25 | airspeed type (0 IAS, 1 TAS) |
| 26–35 | airspeed − 1 kt |

All subtypes share the vertical-rate fields.

| ME bits | Field |
|---|---|
| 36 | vertical-rate source (0 GNSS, 1 baro) |
| 37 | sign (1 = descending) |
| 38–46 | rate: (value − 1) × 64 ft/min, 0 = unavailable |

## Test vectors

All of these were verified against pyModeS 3.6, and every message has CRC remainder 0.

| Message | Expected |
|---|---|
| `8D4840D6202CC371C32CE0576098` | DF17, ICAO `4840D6`, TC 4, callsign `KLM1023` |
| `8D40621D58C382D690C8AC2863A7` | ICAO `40621D`, TC 11, even, LAT-CPR 93000, LON-CPR 51372, 38,000 ft |
| `8D40621D58C386435CC412692AD6` | same aircraft, odd, LAT-CPR 74158, LON-CPR 50194, 38,000 ft |
| the pair above, even frame newer | lat 52.2572021, lon 3.9193726 |
| the pair above, odd frame newer | lat 52.2657802, lon 3.9389125 |
| even frame alone, reference (52.258, 3.918) | lat 52.2572021, lon 3.9193726 |
| `8D485020994409940838175B284F` | TC 19 subtype 1: v_e −8, v_n −159 kt → gs 159.20 kt, track 182.880°, −832 ft/min (GNSS) |
| `8DA05F219B06B6AF189400CBC33F` | TC 19 subtype 3: heading 243.984°, TAS 375 kt, −2304 ft/min (baro) |

Beyond these, the broader check is agreement with pyModeS on every message we decode from recordings and synthetic files.

## Milestones

Each milestone ends with tests green, ruff clean, a commit, and its box ticked.

### M0 Scaffolding

Build:
- the package skeleton and a CLI stub
- `pyproject.toml` with the deps, plus pytest and ruff config
- `tests/vectors.py` and `config.toml`

Data: copy `testfiles/modes1.bin` from the antirez/dump1090 repo into `data/`, and record its source and licence in `data/README.md`.

Done when:
- [x] `pytest` runs
- [x] `python -m adsb --help` runs

### M1 CRC and framing

Build:
- CRC-24 and the syndrome table
- single-bit correction
- DF, length and ICAO extraction
- the per-DF CRC policy

Done when:
- [x] Every vector has remainder 0.
- [x] Flipping any single bit outside bits 1–5 of a valid DF17 gets corrected back exactly.
- [x] An exhaustive test over all 6,216 two-bit error patterns shows that none is miscorrected by the single-bit corrector. (This was checked when the spec was written; none should be.)

### M2 Field decoders and encoders

Build:
- decoders for identification, altitude (Q = 1), position fields, CPR (global and local) and velocity subtypes 1–4
- type-code dispatch
- encoders for the same types

Done when:
- [x] All vectors pass.
- [x] Hypothesis encode → decode round trips pass for every type.
- [x] CPR round trips land within 10 m for |lat| < 80°. Rejecting a pair at a zone boundary is fine; returning a wrong position never is.
- [x] Messages from our encoders also decode correctly in pyModeS.

### M3 Synthetic signal generator (files only)

Build:
- PPM bursts at an oversampled rate (for example 20 MS/s), low-passed and decimated to 2 MS/s
- impairments: random sub-sample timing, random carrier phase, small frequency offsets, complex Gaussian noise at a set SNR, and optional overlapping messages
- quantization to RTL-SDR-style 8-bit I/Q
- a scenario mode: N aircraft on simple paths around the receiver, at realistic rates (position and velocity about 2 Hz each, identification about 0.2 Hz)

Done when:
- [x] Generated files load in our reader.
- [x] If dump1090 is built, it decodes a clean high-SNR file. (`docs/dump1090_evidence.md`: antirez's dump1090 decodes 831 of 1,000 messages at 30 dB, nothing it outputs unsent; every miss among messages sent once is 0.4–0.5 samples off.)

### M4 Demodulator

Build:
- a chunked reader whose chunks overlap by at least one long message (240 samples)
- a noise-floor estimate, preamble detection and bit slicing
- a CRC filter
- RSSI in dBFS
- AVR output (`*<hex>;`)

Golden list: run antirez's dump1090 once, under WSL or on any Linux box, to produce the expected output. Use antirez's, not dump1090-fa or readsb: those two only demodulate 2.4 MS/s (dump1090-fa hard-codes `sample_rate = 2400000`), while `modes1.bin` and our synthetic files are 2.0 MS/s. antirez's default single-bit fixing matches our policy closely: DF11/17/18 only, never the first 5 bits of a long message, and a 60 s known-address cache for DF11 and address/parity replies.

```
( cat data/modes1.bin; head -c 1048576 /dev/zero | tr '\0' '\177' ) |
    ./dump1090 --ifile - --raw > tests/golden/modes1_dump1090.txt
```

Feed files to antirez on stdin, followed by silence (byte 127), never with `--ifile FILE`: with
`--ifile` it skips a file's last partial 256 KiB buffer (its reader flags the end before the main
loop reaches that buffer), which once cost the golden list 67 of modes1.bin's 284 messages.
`tests/golden/README.md` explains.

Expected differences, to note rather than chase:
- **DF11 with a nonzero IID.** When the IID is a power of two (1, 2, 4 … 64), antirez "fixes" a parity bit to make it valid and prints the altered hex. Other IIDs below 80 it accepts unchanged for known addresses. We accept the original message, for known addresses only.
- **DF18.** antirez lets DF18 confirm addresses; we don't.
- **Output format.** It prints hex in lowercase; compare case-insensitively.

Done when:
- [x] We recover at least 95% of the golden CRC-valid messages, and each miss is investigated in `docs/`. (284 of 284, no misses; `tests/test_m4_golden.py`, `docs/dump1090_evidence.md`.)
- [x] 100% of our output passes CRC.
- [x] We decode at least 99% of messages in high-SNR synthetic files. "High SNR" means 20 dB (as defined in `adsb/synth.py`), measured on messages that don't overlap another one: 2,000 given messages with random timing, phase and frequency offset, plus the non-overlapping messages of a 20-aircraft scenario. Report the decode rate of overlapping messages separately.
- [x] A decode-rate-vs-SNR plot is saved in `docs/`. (`docs/m4_synthetic.md`: 99.90% of 2,000 given messages and 99.80% of non-overlapping scenario messages at 20 dB.)

### M5 Tracker and outputs

Build:
- an aircraft table keyed by ICAO, with even/odd CPR buffers and timestamps
- the global-then-local position policy, using the receiver location as a local-decode reference
- the speed sanity check, and expiry after 60 s of silence
- `aircraft.json`, written atomically (temp file, then `os.replace`) every second with readsb field names: `hex`, `flight`, `alt_baro`, `gs`, `track`, `baro_rate`, `lat`, `lon`, `seen`, `seen_pos`, `messages`, `rssi`, `category`
- a terminal table view (`--interactive`)

Done when:
- [x] Every aircraft in a synthetic scenario is tracked within 10 m of ground truth. (`docs/m5_evidence.md`: largest error 3.6 m end to end.)
- [x] Positions on `modes1.bin` match pyModeS batch mode fed the same messages and timestamps, with any difference explained. (`docs/m5_evidence.md`.)
- [x] A snapshot test covers `aircraft.json`.

### M6 Real-time performance

Build:
- a benchmark measuring samples per second on a 60 s synthetic recording
- optimizations in this order: profile first, then vectorize preamble detection and slicing with NumPy, and use Numba only if that isn't enough

Keep the straightforward implementation as the reference. The fast path must produce identical messages on every test file.

Done when:
- [x] Throughput is at least 3× real time (6 MS/s) on Simon's laptop. (`docs/m6_benchmark.md`, on mains power: 17.6 MS/s with 12 threads, 9.9 MS/s on one, the same 5,963 messages as the reference; `tests/test_demod_fast.py` checks identity on every kind of test file. On battery the laptop is several times slower.)

### M7 Web map

Build:
- `public/index.html`, a Leaflet map that polls `data/aircraft.json` every second
- icons rotated to track, with callsign and altitude labels
- a receiver marker with range rings, and short trails
- serving via `python -m adsb serve`

Done when:
- [x] Replaying a synthetic scenario shows smooth, correctly placed traffic. (`docs/m7_evidence.md`: markers exactly at the `aircraft.json` positions, which were within 2.8 m of ground truth; one redraw per second of file time.)

### M8 Live input (once an RTL-SDR arrives)

Build:
- reading from stdin: `rtl_sdr -f 1090000000 -s 2000000 - | python -m adsb run --stdin`
- optionally, reading directly via pyrtlsdr

On Windows, pipe in cmd or WSL, because older PowerShell versions corrupt binary pipes.

Built before the hardware (2026-10-10): `--stdin` for `run` and `decode`, giving the same messages
and tracks as `--ifile`; stream time pinned to the wall clock, so live `aircraft.json` has Unix time;
snapshots that keep coming when nothing is heard (the demodulators' progress marks); a status line
each minute, with memory use, and a warning if decoding falls behind. `docs/m8_soak.md` pipes an
hour of signal through it. Then `--rtlsdr` (`adsb/rtlsdr.py`): the dongle read directly through
pyrtlsdr, at maximum gain unless told otherwise, with no pipe; tested with a fake dongle that
must give the same messages as the file. `docs/m8_live.py` runs the live hour and judges it: no
crash, every minute reported with messages, and no minute below a quarter of the median.
Still to do with the dongle: run it. `docs/hardware/README.md` is the staged guide to
getting there (buy, bring-up, gain, antenna, install), with `adsb check`, `adsb record`,
`docs/gain_sweep.py` and `docs/signal_plot.py` as its tools.

Done when:
- [ ] It runs live for an hour without crashing, with a steady message rate.

### Stretch goals, in rough priority

1. Gillham altitude. (Done 2026-10-10: decoder and encoder, `adsb/decode/altitude.py`.)
2. DF4/5/20/21 address/parity and 13-bit altitude. (Done 2026-10-10: altitude and squawk from replies,
   `adsb/decode/surveillance.py`; latest altitude wins, ADS-B or reply. Squawk goes to aircraft.json.)
3. TC 28, 29 and 31. (Done 2026-10-10: `adsb/decode/status.py`. Emergency and squawk (TC 28 subtype 1),
   the autopilot's settings and modes (TC 29 subtype 1, DO-260B only: pyModeS misreads version 1's
   subtype 0, so it stays undecoded), version and integrity (TC 31). All go to aircraft.json.)
4. Comm-B BDS 4,0, 5,0 and 6,0 inference, for wind and temperature from aircraft (see the Riddle).
   (Done 2026-10-10: registers 2,0, 4,0, 5,0 and 6,0 with pyModeS's inference, `adsb/decode/commb.py`;
   temperature and wind, `adsb/meteo.py`, combining a 5,0 and a 6,0 within 2 s, wind only at bank
   <= 2 deg; declination from NOAA's World Magnetic Model 2025, `adsb/geomag.py`, which matches all
   100 of NOAA's test values.)
5. A polar range plot by bearing. (Done 2026-10-10: `adsb/coverage.py` keeps the farthest accepted fix per
   5-degree sector; `run --json` writes range.json, reloaded across runs for the same receiver; the map
   draws the outline; `docs/range_plot.py` draws the polar chart.)
6. SBS-1 (port 30003) output. (Done 2026-10-10: `adsb/sbs.py`, one line per message in dump1090-fa's
   format, types 1-8; `run --sbs FILE|-` and `run --sbs-port N`. Received time is the wall clock live,
   or the run's start plus file time for a file; all times local, as BaseStation's.)
7. Pointing the LED flight display at our `aircraft.json`. (Built 2026-10-10, waiting on the display:
   `serve` gives public/data/ at dump1090's paths too (/skyaware/data/, /dump1090/data/, ...), and
   receiver.json has dump1090-fa's keys; `tests/test_display_feed.py` checks both against dump1090-fa's
   README-json.md over HTTP. For older programs, `run --json` also writes antirez's data.json
   (served at /data.json), matched to antirez's own output; `run --realtime --wall-clock` stamps a
   replay with Unix time. `docs/led_display.md` says how to point a display at it.)

## Status

- [x] M0 Scaffolding
- [x] M1 CRC and framing
- [x] M2 Field decoders and encoders
- [x] M3 Synthetic signal generator
- [x] M4 Demodulator
- [x] M5 Tracker and outputs
- [x] M6 Real-time performance
- [x] M7 Web map
- [ ] M8 Live input
