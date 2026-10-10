# Pointing an LED flight display at our feed (stretch goal 7)

LED flight displays, and most other programs written for dump1090, poll its
`aircraft.json` over HTTP about once a second. Ours has the same name, the same
format and, through `python -m adsb serve`, the same paths, so such a display
needs only a new address.

## Setting it up

1. **Decode.** Live, from the dongle (M8):

       rtl_sdr -f 1090000000 -s 2000000 - | python -m adsb run --stdin --json public/data

   or, to try it without one, replay a synthetic scenario at recorded speed:

       python -m adsb run --ifile data/scenario.bin --json public/data --realtime --receiver 52.0,4.5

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
`receiver.json` has `version`, `refresh` (ms), `history` and, when known, the
receiver's `lat` and `lon`.

`tests/test_display_feed.py` plays the display: it fetches both files over HTTP at
every path above and checks every key and type against README-json.md.

## Differences to know about

- **`now` in a replay.** Live, `now` is Unix time, as dump1090's is. Replaying a
  file, it is seconds from the start of the file, so a display that compares `now`
  with its own clock would take a replay for stale data. Most use `seen` and
  `seen_pos` (seconds before `now`), which are right either way. If yours checks
  `now`, a replay can be given wall-clock time; that is not done yet.
- **Keys we never write:** `type`, `alt_geom`, `geom_rate`, `nic`, `rc`, `nac_v`,
  `sil_type`, `gva`, `sda`, `mlat`, `tisb`, `modea` and `modec`. We decode no
  surface positions, so `alt_baro` is never "ground". dump1090 leaves out unknown
  keys too, so displays should cope.
- **No `history_N.json` or `stats.json`.** `history` is 0 to say so.
- **antirez's dump1090** served `/data.json` with older names (`altitude`,
  `speed`, `validposition`). We don't, so a display that old would need an adapter.

## Privacy

On the network, `receiver.json` and `range.json` give the receiver's location to
anyone who can reach port 8080. That is fine on a home network; don't forward the
port to the internet.

## Status

Built and checked against the stand-in (2026-10-10). Waiting on the display
itself.
