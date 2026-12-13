# Pointing an LED flight display at our feed (stretch goal 7)

LED flight displays, and most other programs written for dump1090, poll its
`aircraft.json` over HTTP about once a second. Ours has the same name, the same
format and, through `python -m adsb serve`, the same paths, so such a display
needs only a new address. Programs from before `aircraft.json`, written for
antirez's original dump1090, poll its `/data.json`; we write and serve that too.

## Setting it up

1. **Decode.** Live, from the dongle (M8):

       rtl_sdr -f 1090000000 -s 2000000 - | python -m adsb run --stdin --json public/data

   or, to try it without one, replay a synthetic scenario at recorded speed:

       python -m adsb run --ifile data/scenario.bin --json public/data --realtime --receiver 52.0,4.5

   Add `--wall-clock` if the display ignores the replay (see "`now` in a replay"
   below).

2. **Serve it to the network**, in a second terminal:

       python -m adsb serve --host 0.0.0.0

   By default `serve` answers this machine only. With `--host 0.0.0.0` it answers
   every device on the network, and Windows Firewall asks whether Python may
   accept connections: allow it on private networks only.

3. **Find this machine's address.** `ipconfig` lists it as "IPv4 Address" under
   the Wi-Fi or Ethernet adapter, for example 192.168.1.20.

4. **Point the display at it**, keeping the display's own path if it is one of
   these (they all give the same file):

   | Written for | Path |
   |---|---|
   | dump1090-fa (SkyAware) | `/skyaware/data/aircraft.json` |
   | dump1090-fa, older | `/dump1090-fa/data/aircraft.json` |
   | dump1090-mutability | `/dump1090/data/aircraft.json` |
   | readsb with tar1090 | `/tar1090/data/aircraft.json` |
   | readsb, plain | `/data/aircraft.json` |
   | antirez's dump1090 (its own format) | `/data.json` |

   For example: `http://192.168.1.20:8080/skyaware/data/aircraft.json`. `serve`
   prints this URL when it starts, with a placeholder for the address.

5. **Check it from the display's side**: open the URL in a browser on another
   device, or run `curl` with it on the display's computer. You should see
   `{"now":...,"messages":...,"aircraft":[...]}`.

## What the display gets

`aircraft.json` follows dump1090-fa's description of it (its README-json.md):
`now`, `messages` and one object per aircraft. Each aircraft has the keys known for
it, among them `hex`, `flight` (8 characters, padded with spaces), `alt_baro`
(ft), `gs` (kt), `track` (degrees true), `baro_rate` (ft/min), `squawk`,
`category`, `lat`, `lon`, `seen`, `seen_pos`, `messages` and `rssi`. The Comm-B
and status fields (stretch goals 2-4) are there when heard, under readsb's names.
When the receiver's location is known, each aircraft with a position also has
readsb's `r_dst` and `r_dir`: its distance (NM) and bearing (degrees) from the
receiver, handy for a display that shows how far away a plane is.
`receiver.json` has `version`, `refresh` (ms), `history` and, when known, the
receiver's `lat` and `lon`.

Beside them, as dump1090-fa writes them:

- `history_0.json` to `history_119.json`: `aircraft.json` as it was, one every 30 s
  for the last hour, round and round; `history` in `receiver.json` says how many
  there are so far. SkyAware and tar1090 read them for the trails so far.
- `stats.json`: the receiver's message rate, signal, noise and more over the
  last minute, 5 and 15 minutes and the whole run (`adsb/stats.py` lists the fields
  and where they differ from dump1090-fa's).

`tests/test_display_feed.py` plays the display: it fetches both files over HTTP at
every path above and checks every key and type against README-json.md.

`data.json` is antirez's format, laid out exactly as its `aircraftsToJson` lays it
out: a list of the aircraft with a position, newest first, each with `hex`,
`flight`, `lat`, `lon`, `altitude` (ft), `track` (degrees) and `speed` (kt), whole
numbers cut toward zero as C cuts them, and 0 or "" when unknown.
`tests/test_legacy_json.py` compares it with antirez's own `/data.json` for
modes1.bin (`tests/golden/modes1_antirez_data.json`): the layout, address,
callsign, altitude and track are the same. Two values differ, and each is traced
to its cause:

- **Speed**, 371 kt against antirez's 372: antirez takes each velocity field as
  it stands, but the field holds the speed plus 1 kt. Ours subtracts the 1, as the
  Riddle and pyModeS do.
- **Position**, about 1.9 km apart: both use the same last pair of CPR frames. The
  even frame is the newer, so its latitude is the one to report, and ours is. antirez
  stamps frames to the millisecond, sees two equal times, and takes the odd one.

## Differences to know about

- **`now` in a replay.** Live, `now` is Unix time, as dump1090's is. Replaying a
  file, it is seconds from the start of the file, the same on every run, so a
  display that compares `now` with its own clock would take a replay for stale
  data. Most use `seen` and `seen_pos` (seconds before `now`), which are right
  either way. For one that doesn't, `run --realtime --wall-clock` stamps the
  replay with the time of day, as if it were live (the web map then shows a clock
  rather than file time). It needs `--realtime`: at full speed, file time would
  run far ahead of the clock.
- **Keys we never write:** `type`, `mlat`, `tisb`, `modea` and `modec`. dump1090
  leaves out unknown keys too, so displays should cope. `alt_geom` is derived as readsb derives it: the barometric
  altitude plus the GNSS-minus-baro difference from velocity messages, while that
  is at most 30 s old.
- **On the ground,** `alt_baro` is the word "ground" rather than a number, as in
  readsb's and dump1090-fa's files, and `data.json` gives altitude 0, as antirez's
  did. A display that expects a number there should check for it.
- **Aircraft without an ICAO address** (TIS-B and the like) are in
  `aircraft.json`, with `~` before `hex` as dump1090-fa marks them, but not in
  `data.json`, whose six hex digits can't say so.
- **Other old formats.** Forks of antirez's dump1090 added keys to `data.json`
  (`squawk`, `validposition`, `vert_rate`, `seen` and others); we write antirez's
  seven only.

## Privacy

On the network, `receiver.json` and `range.json` give the receiver's location to
anyone who can reach port 8080. That is fine on a home network; don't forward the
port to the internet.

## Status

Built and checked against the stand-ins and antirez's own output (2026-10-10).
Waiting on the display itself.
