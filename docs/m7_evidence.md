# M7 evidence: the web map

Criterion: replaying a synthetic scenario shows smooth, correctly placed traffic.

## Set-up (2026-10-10)

The scenario is `data/bench60.bin`, the M6 benchmark recording: 20 aircraft for
60 s at 15 dB around the public test location 52.0° N, 4.5° E, with its ground
truth in `data/bench60.truth.jsonl` (`python docs/m6_benchmark.py` makes both).
In two terminals:

```
python -m adsb serve
python -m adsb run --ifile data/bench60.bin --json public/data --realtime --receiver 52.0,4.5
```

and the page open at http://127.0.0.1:8080/ in a Chromium-based browser.

![The map 51 s into the replay](m7_map.jpg)

## What was checked

- **The page loads.** Leaflet 1.9.4 came from the CDN with its integrity hashes
  accepted. The receiver marker and the 50/100/150 NM rings appeared once
  `run` wrote `data/receiver.json`. Until then the page said it was waiting:
  the only console errors are those 404s, from before the replay started.
- **Placement.** Every marker is exactly where `aircraft.json` puts it. In six
  consecutive snapshots, a script in the page waited for each snapshot to be
  drawn, then compared every marker with the file: all 20 aircraft were present,
  none extra, and the largest difference was 0 m.

  ```js
  // in the browser console, while a replay runs
  const { state } = window.adsbMap;
  const json = await (await fetch("data/aircraft.json", { cache: "no-store" })).json();
  while (state.lastNow !== json.now) await new Promise((r) => setTimeout(r, 50));
  json.aircraft.filter((a) => Number.isFinite(a.lat)).map((a) =>
    state.planes.get(a.hex).marker.getLatLng().distanceTo([a.lat, a.lon]));
  ```

  `aircraft.json` itself matches ground truth: on the replay's last snapshot,
  each aircraft's position, against the truth at the time of its newest
  position message, was out by 1.7 m (median) and 2.8 m at most. M5's evidence
  covers this over whole scenarios.
- **Smoothness.** With `--realtime`, file time advances one second per wall-clock
  second, and the page redraws once per snapshot (the check above saw file times
  31, 32, 34, 35, 37, 38 s at its own 1.3 s rhythm). At the scale of the
  screenshot an airliner moves under a pixel per second, so the motion is
  continuous. Icons turn with `track`; trails hold the last 60 s of positions;
  callsign and altitude labels stay readable at this traffic density.
- **Restarting.** Running the replay again sends file time back to 0; the page
  noticed, cleared the old aircraft and trails, and drew the new replay.

## Limits

- Positions are drawn as received, with no extrapolation between snapshots. At
  very close zoom (12 and above) an aircraft visibly steps once a second.
- Map tiles come from openstreetmap.org, so the map needs an internet
  connection. The decoder, the server and `aircraft.json` do not.
