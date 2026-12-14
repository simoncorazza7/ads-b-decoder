# ADS-B Decoder

[![tests](https://github.com/simoncorazza7/ads-b-decoder/actions/workflows/tests.yml/badge.svg)](https://github.com/simoncorazza7/ads-b-decoder/actions/workflows/tests.yml)

A from-scratch 1090 MHz ADS-B / Mode S decoder in Python. It takes raw radio samples
in the format an RTL-SDR produces and turns them into an aircraft table, a
dump1090-compatible `aircraft.json` feed and a web map.

So far it has only been run on recordings and synthetic signals: I haven't built the
receiver hardware yet.

![The web map replaying a synthetic scenario](docs/m7_map.jpg)

## Why I built it

I'm passionate about commercial aviation, and I've always been into flight
tracking. Apps like Flightradar24 show you where every aircraft is, but not *how* they
know. I wanted to understand that from the ground up: what an aircraft actually
transmits, how a cheap USB radio hears it, and how a stream of radio pulses becomes a
callsign, an altitude and a position on a map.

So instead of installing dump1090, I wrote my own decoder: every step from the raw
samples to the map, explained in the code and checked against the established tools.

## What it does

- **Demodulates the signal:** finds Mode S preambles in raw 2 MS/s I/Q samples, slices
  the bits, checks the CRC-24 and fixes single-bit errors.
- **Decodes the messages:** identification, airborne and surface position (CPR, global
  and local decoding), velocity, altitude (including old Gillham-coded transponders), squawk
  codes, emergency status, autopilot settings, and replies to ground radar.
- **Gets weather from aircraft:** from Comm-B replies it works out wind and outside air
  temperature at the aircraft's altitude, using NOAA's World Magnetic Model for the
  heading correction.
- **Tracks aircraft:** an aircraft table with position sanity checks and expiry, the
  country each is registered in (from ICAO's address blocks), its registration, type
  and operator (from the aircraft database tar1090 uses, fetched with
  `python data/fetch_aircraft_db.py`), and how far each
  position can be trusted (NIC and its containment radius, NACp, SIL), as readsb
  reports it.
- **Shows them:** a terminal table, and a Leaflet web map with icons rotated to track
  and coloured by altitude, trails (the last hour for the aircraft you pick), range
  rings, the receiver's coverage outline, the message rate and signal level, and a
  sortable aircraft list beside the map.
- **Keeps a log:** with `--log`, one line per aircraft heard: callsign, country, when,
  lowest and highest altitude, closest and farthest distance. `adsb sightings` sums it
  up: aircraft per day, the most common types, airlines and countries, the farthest and
  highest catches, the regulars and any emergency squawks.
- **Watches for you:** with `--watch FILE`, a line as soon as an aircraft on your
  watchlist is heard: an A380, a military aircraft, a Canadian registration, an
  emergency squawk. `watchlist.example.txt` is a start.
- **Feeds other software:** dump1090-style `aircraft.json` and `history_N.json` (for
  LED flight displays, SkyAware, tar1090 and similar), dump1090-fa's `stats.json` (signal, noise, message and position counts per
  minute), antirez's older `data.json`, SBS-1 on port 30003 (for Virtual Radar Server
  and friends) and Beast binary on port 30005 (for readsb, tar1090 and the like).
- **Makes its own test signals:** a synthesiser writes realistic radio files with
  noise, timing and frequency errors, so everything could be built before buying any
  hardware.

It only ever receives. Nothing here transmits.

## Built with Claude

I built this together with [Claude Code](https://claude.com/claude-code), Anthropic's
AI coding assistant, as a way to learn the protocol rather than just get a result.
The ground rules are in [CLAUDE.md](CLAUDE.md), and they shaped the whole project:

- **Plan, then build.** The work was split into milestones (M0–M8). Each one started
  with a short plan that I approved before any code was written.
- **Tests first.** Anything that touches bits got unit tests before the code, plus
  property-based tests with Hypothesis. The suite now has over 1,000 tests.
- **Referees decide what's correct.** [pyModeS](https://github.com/junzis/pyModeS) is
  the referee for field decoding and antirez's
  [dump1090](https://github.com/antirez/dump1090) for demodulation. When we disagreed,
  our code was fixed. Expected values were never edited to make a test pass.
- **Explain the tricky parts.** CPR, CRC syndromes, Gillham altitude and the
  demodulator heuristics each have a docstring explaining the idea and pointing to the
  reference.
- **Small, green commits**, each saying what changed and why.

Working this way turned up some real findings. For example, antirez's dump1090 skips
the last partial buffer of a file given with `--ifile`, which had silently cut the
reference message list for the test recording from 284 messages to 217
([tests/golden/README.md](tests/golden/README.md)).

## Results

| Check | Result |
|---|---|
| Messages from the reference recording (`modes1.bin`) that dump1090 decodes | 284 of 284 recovered |
| Messages decoded from synthetic files at 20 dB SNR | 99.9% ([docs/m4_synthetic.md](docs/m4_synthetic.md)) |
| Tracked positions against ground truth in a synthetic scenario | within 3.6 m |
| Speed on my laptop (needs 2 MS/s for real time) | 17.6 MS/s ([docs/m6_benchmark.md](docs/m6_benchmark.md)) |

![Decode rate against signal-to-noise ratio](docs/decode_rate_vs_snr.png)

## Status

Milestones M0–M7 are done, and stretch goals 1–7 are built. Everything so far has been
tested on a public recording and on synthetic signals only.

The next step is the physical receiver: an RTL-SDR dongle and a 1090 MHz antenna, which
I haven't bought or built yet. M8 is to receive live for an hour with it. The code for
reading the dongle is written, but it has only been tested against a simulated one, so
expect some fixes once real hardware is connected.

[docs/hardware/README.md](docs/hardware/README.md) is the plan for that: what to buy,
then bring-up, gain, antenna and installation, each stage with a tool that measures it
(`adsb check`, `adsb record`, a gain sweep and a signal plot) and a way to know it worked.

## Quick start

Needs Python 3.11 or newer. On Windows:

```
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,fast]"
pytest -q
```

Get the test recording with `python data/fetch_modes1.py` (it checks the file's SHA-256;
[data/README.md](data/README.md) says where it comes from), then:

```
python -m adsb decode --ifile data/modes1.bin       # every message, decoded
python -m adsb synth --scenario --aircraft 20 --minutes 5 --snr 15 --out data/scenario.bin
python -m adsb run --ifile data/scenario.bin --json public/data --realtime --receiver 52.0,4.5
python -m adsb serve                                # in a second terminal: http://127.0.0.1:8080/
```

`pip install` also puts an `adsb` command in the virtual environment, so `adsb run ...`
is the same as `python -m adsb run ...`, and `adsb --version` says which version it is.

Once there's an RTL-SDR (`pip install -e ".[sdr]"` plus the driver; not yet tried on
real hardware):

```
python -m adsb run --rtlsdr --json public/data --interactive
```

Your receiver's location goes in `config.local.toml`, which is kept out of git. Copy
`config.local.example.toml` to start.

[CLAUDE.md](CLAUDE.md) has the full command list, the project layout and the protocol
notes.

## References

- Junzi Sun, *The 1090 Megahertz Riddle*, free at [mode-s.org](https://mode-s.org)
- [pyModeS](https://github.com/junzis/pyModeS), [dump1090](https://github.com/antirez/dump1090),
  [dump1090-fa](https://github.com/flightaware/dump1090) and
  [readsb](https://github.com/wiedehopf/readsb)
- NOAA's [World Magnetic Model](https://www.ncei.noaa.gov/products/world-magnetic-model)
  (coefficients in `adsb/data/`, public domain)
