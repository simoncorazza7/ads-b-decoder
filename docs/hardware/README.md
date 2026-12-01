# The receiver hardware: a staged guide

The software is built and tested on recordings and synthetic signals. This guide
takes it to a real receiver, one stage at a time. Each stage says what to do,
which tool measures it, and how you know it worked, the way the milestones do
for the software.

| Stage | What you do | How you know it worked |
|---|---|---|
| [H1 Buy](#h1-buy) | a dongle, an antenna, a cable | parts in hand, connectors that mate |
| [H2 Bring-up](#h2-bring-up) | driver, library, first messages | `adsb check --rtlsdr` decodes messages |
| [H3 Gain](#h3-gain) | a gain sweep | `docs/gain_sweep.md` picks a gain without overload |
| [H4 Antenna](#h4-antenna) | build a ground plane, compare it | a measured comparison, messages a minute and range |
| [H5 Install](#h5-install) | placement, cable run, weatherproofing | the range outline grows |
| [M8](#m8-the-live-hour) | an hour live | `docs/m8_live.py` passes |

The tools, all in this repository:

| Tool | What it tells you |
|---|---|
| `python -m adsb check --rtlsdr` | noise floor, clipping, messages a minute, signal strengths, aircraft, farthest range, and hints |
| `python -m adsb record --out data/x.bin` | nothing yet: it saves the raw samples, to replay with `--ifile` as often as you like |
| `python docs/signal_plot.py --ifile data/x.bin` | the converter's input and real pulses, drawn |
| `python docs/gain_sweep.py` | the best gain |
| `python docs/m8_live.py` | the live hour's verdict |
| `python docs/range_plot.py --from public/data/range.json` | the coverage you have built up, by bearing |

Everything here only receives. Nothing in the repository transmits.

---

## H1 Buy

**A dongle.** Any RTL2832U dongle with an R820T2 or R828D tuner works at the 2.0 MS/s
the decoder uses. Two good choices:

| | FlightAware Pro Stick Plus | RTL-SDR Blog V4 (with dipole kit) |
|---|---|---|
| Made for | ADS-B only | general use, 24 MHz to 1.7 GHz |
| Inside | an amplifier (LNA) and a 1090 MHz filter | no filter |
| Antenna included | no | a small adjustable dipole |
| Drivers | the standard ones | RTL-SDR Blog's own, newer ones |
| Best if | you only want aircraft, in a city with interference | you want to try other bands too |

Avoid unbranded "DVB-T TV sticks" with an unknown tuner, clones (buy from the
maker's store or its official listings), and the V4L "Lite" unless you are sure to
use RTL-SDR Blog's latest drivers: with old ones it appears but receives nothing.

**An antenna.** Where it is matters more than which one it is (see H5).

- To start: the V4 kit's dipole, vertical, each arm about 69 mm, at a window.
- Better: a 1090 MHz antenna, bought (FlightAware sells one) or built (H4).

**A cable, and the connectors.**

- The dongles have an **SMA** socket. Outdoor antennas usually have **N-type**, so you
  need an N-to-SMA cable.
- **RP-SMA** looks like SMA but the plug has no centre pin; it won't connect.
- A USB extension lets the dongle sit near the antenna, so the coax can be short, and
  away from the computer's own electrical noise.

Rough budget: US$40–60 to start (V4 kit at a window), US$100–130 for a good setup
(Pro Stick Plus, 1090 MHz antenna, low-loss cable). Check current prices.

**Done when** the parts are in hand and the connectors mate.

---

## H2 Bring-up

On Windows. You do the driver steps yourself: they change system drivers.

1. **Driver.** Plug in the dongle. Run [Zadig](https://zadig.akeo.ie) as
   administrator, choose *Options → List All Devices*, select **Bulk-In, Interface
   (Interface 0)**, check its USB ID reads `0BDA 2838`, choose **WinUSB**, and
   *Replace Driver*. Select nothing else.
2. **Library.** Download the Windows release from RTL-SDR Blog's GitHub releases
   (it also serves the Pro Stick, older Blog dongles and generic ones). Unzip it, say
   to `C:\rtl-sdr`, and add that folder to your user PATH. It holds `rtlsdr.dll`,
   `libusb-1.0.dll`, `rtl_sdr.exe` and `rtl_test.exe`.
3. **Check the dongle.** In a new terminal, `rtl_test` should name the dongle and its
   tuner. Ctrl+C after a few seconds.
4. **Python side.** `pip install -e ".[sdr]"` (pyrtlsdr).
5. **Your location.** Copy `config.local.example.toml` to `config.local.toml` and
   set the antenna's latitude and longitude. Git ignores that file.
6. **First messages.** With the antenna at a window:

   ```
   python -m adsb check --rtlsdr
   ```

   Then `python -m adsb record --seconds 60 --out data/first.bin`, and
   `python docs/signal_plot.py --ifile data/first.bin --out first.png`, to see your
   first real pulses.

**Done when** `check` opens the dongle and decodes messages. Any number counts here.

If it doesn't work, what the messages mean:

| You see | It means | Do |
|---|---|---|
| `pyrtlsdr is not installed` | step 4 not done | `pip install -e ".[sdr]"` |
| `pyrtlsdr can't load librtlsdr` | the DLLs aren't found | step 2: the folder on PATH, then a new terminal |
| `no RTL-SDR at device index 0` | the dongle isn't usable | plugged in? step 1 (Zadig) done for this dongle? |
| hint: `No messages` | no signal decoded | antenna connected (SMA, not RP-SMA)? view of the sky? aircraft about (check a flight-tracking site)? |
| hint: samples `clip` | overload | lower the gain, `--gain 40` and down (H3) |
| hint: messages `strong` | gain too high | H3 |
| hint: `very quiet` | gain very low | `--gain max` |

---

## H3 Gain

More gain helps only while it lifts weak signals out of the noise. Past that it
amplifies the noise too, and nearby aircraft or transmitters overload the dongle.
The best gain depends on your dongle, antenna and surroundings, so measure it, with
everything set up as it will stay:

```
python docs/gain_sweep.py
```

It runs `check` at each of the tuner's gain steps, twice (about 8 minutes), and
writes `docs/gain_sweep.md` with a row per gain and the pick: the most messages
without overload. Use that gain from then on, `--gain <pick>`. Expect a lower pick
with the Pro Stick Plus, whose amplifier already adds gain.

**Done when** the sweep picks a gain without overload. If every gain overloads,
something strong nearby (a phone mast, a broadcast transmitter) needs a 1090 MHz
filter, or the antenna moving.

---

## H4 Antenna

A quarter-wave ground plane is cheap, simple, and good at 1090 MHz.

**Dimensions.** The wavelength is λ = c / f = 299,792,458 / 1,090,000,000 = 275 mm, so a
quarter wave is **69 mm**.

- **The radiator:** one straight, stiff wire, 69 mm from the connector's centre pin
  to its tip, pointing straight up.
- **The radials:** four wires of the same length, from the connector's body (the
  ground), spread evenly around it and bent down about 45°. Bending them down raises
  the antenna's impedance towards the 50 Ω of the coax.
- **Materials:** a panel-mount SMA (or N-type) socket, 1.5–2.5 mm copper or brass
  wire, solder. Keep the radiator clear of the radials, and seal it against
  weather if it goes outside.

**The coax.** Loss at 1090 MHz grows with length, and thin cable is lossy. Rough
figures for 10 m (check the datasheet of what you buy):

| Cable | Loss over 10 m |
|---|---|
| RG-174 (thin) | about 10 dB |
| RG-58 | about 5–6 dB |
| RG-6 (75 Ω satellite cable) | about 2 dB |
| LMR-240 | about 2.5 dB |
| LMR-400 | about 1.3 dB |

Every 3 dB lost halves the signal. Keep the coax short, and for a long run put the
dongle near the antenna and lengthen the USB side instead.

**Comparing antennas.** With one dongle you can't run both at once, and traffic
changes over the day, so alternate: antenna A, B, A, B, 10 minutes each, at the same
spot and gain.

```
python -m adsb check --rtlsdr --gain <pick> --seconds 600
```

Note messages a minute and the farthest NM each time. Recording each run as well
(`adsb record`) keeps the evidence to look at again.

**Done when** you have a measured comparison and know which antenna is better.

---

## H5 Install

**Height and a clear view.** Radio at 1090 MHz travels in straight lines. The radio
horizon from an antenna h₁ metres up to an aircraft h₂ metres up is about
4.12 (√h₁ + √h₂) km:

| Aircraft at | Antenna at 3 m | Antenna at 15 m |
|---|---|---|
| 11,000 m (cruise) | about 440 km | about 450 km |
| 1,000 m (approach) | about 140 km | about 145 km |
| 300 m | about 78 km | about 87 km |

These assume flat ground and nothing in the way. Buildings, trees and hills in a
direction block it there, which is what the range outline shows.

- Indoors, a window facing the busiest airspace; better, an attic; best, outdoors
  above the roofline.
- **Outdoors:** seal the connectors (self-amalgamating tape), leave a drip loop in
  the cable, and follow local rules for grounding a mast against lightning. Never
  work on a roof alone or near power lines. An attic is a safe place to start.

**Watch it grow.** Run `run --rtlsdr --json public/data` for days. `range.json`
keeps the farthest position heard in each direction across runs, and the map draws
it. `python docs/range_plot.py --from public/data/range.json --out range.png` makes
the polar plot. That plot shows where the receiver is, so keep it out of git.

**Done when** the range outline grows and you know which directions are blocked.

---

## M8 The live hour

```
python docs/m8_live.py
```

It runs an hour from the dongle and writes `docs/m8_live.md` with the verdict: no
crash, messages in every minute, and no minute below a quarter of the median. Keep
the laptop on mains power and awake. When it passes, commit `docs/m8_live.md` and
tick M8 in CLAUDE.md.

The dongle code has been tested only against a simulated dongle, so the first real
runs may turn up something to fix. `adsb record` keeps the samples to debug with.

---

Sources for the buying and setup advice:
[RTL-SDR Blog V4L guide (drivers)](https://www.rtl-sdr.com/V4L),
[FlightAware Pro Stick Plus](https://www.rtl-sdr.com/flightaware-release-their-prostick-plus-ads-b-optimized-rtl-sdr-with-lna-and-filter-built-in/),
[V4L setup on Windows (SDRstore)](https://www.sdrstore.eu/rtl-sdr-v4l-setup-guide-windows-linux-raspberry-pi-sdrpp-sdrsharp-adsb/),
[an RP-SMA mix-up (FlightAware forum)](https://discussions.flightaware.com/t/help-with-new-setup-rtl-sdr/94334).
