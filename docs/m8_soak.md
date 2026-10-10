# M8 soak test: an hour of signal through `run --stdin`

Made by `python docs/m8_soak.py --minutes 60`: data/bench60.bin (60 s, 20 aircraft) piped 60 times into `python -m adsb run --stdin`, as fast as it would take it.

- **Exit code 0**, after 60 minutes of signal in 9.8 minutes (6.1x real time).
- **Messages per minute:** 5,963 to 5,963 over 60 status lines.
- **Private memory:** 474 MB at the first minute, 484 MB at most, 471 MB at the last.

The status lines say decoding is a negative number of seconds behind: the
samples arrive faster than real time here, so stream time runs ahead of the
wall clock. Live, it should stay near zero.

| Minute | Messages | Aircraft | With a position | Memory (MB) |
|---:|---:|---:|---:|---:|
| 1 | 5,963 | 20 | 20 | 474 |
| 2 | 5,963 | 20 | 20 | 476 |
| 3 | 5,963 | 20 | 20 | 476 |
| 4 | 5,963 | 20 | 20 | 476 |
| 5 | 5,963 | 20 | 20 | 475 |
| 6 | 5,963 | 20 | 20 | 476 |
| 7 | 5,963 | 20 | 20 | 475 |
| 8 | 5,963 | 20 | 20 | 475 |
| 9 | 5,963 | 20 | 20 | 475 |
| 10 | 5,963 | 20 | 20 | 475 |
| 11 | 5,963 | 20 | 20 | 475 |
| 12 | 5,963 | 20 | 20 | 476 |
| 13 | 5,963 | 20 | 20 | 475 |
| 14 | 5,963 | 20 | 20 | 475 |
| 15 | 5,963 | 20 | 20 | 475 |
| 16 | 5,963 | 20 | 20 | 482 |
| 17 | 5,963 | 20 | 20 | 476 |
| 18 | 5,963 | 20 | 20 | 483 |
| 19 | 5,963 | 20 | 20 | 483 |
| 20 | 5,963 | 20 | 20 | 476 |
| 21 | 5,963 | 20 | 20 | 483 |
| 22 | 5,963 | 20 | 20 | 476 |
| 23 | 5,963 | 20 | 20 | 483 |
| 24 | 5,963 | 20 | 20 | 474 |
| 25 | 5,963 | 20 | 20 | 483 |
| 26 | 5,963 | 20 | 20 | 483 |
| 27 | 5,963 | 20 | 20 | 475 |
| 28 | 5,963 | 20 | 20 | 475 |
| 29 | 5,963 | 20 | 20 | 475 |
| 30 | 5,963 | 20 | 20 | 484 |
| 31 | 5,963 | 20 | 20 | 474 |
| 32 | 5,963 | 20 | 20 | 476 |
| 33 | 5,963 | 20 | 20 | 484 |
| 34 | 5,963 | 20 | 20 | 483 |
| 35 | 5,963 | 20 | 20 | 483 |
| 36 | 5,963 | 20 | 20 | 484 |
| 37 | 5,963 | 20 | 20 | 474 |
| 38 | 5,963 | 20 | 20 | 475 |
| 39 | 5,963 | 20 | 20 | 482 |
| 40 | 5,963 | 20 | 20 | 484 |
| 41 | 5,963 | 20 | 20 | 484 |
| 42 | 5,963 | 20 | 20 | 482 |
| 43 | 5,963 | 20 | 20 | 483 |
| 44 | 5,963 | 20 | 20 | 484 |
| 45 | 5,963 | 20 | 20 | 474 |
| 46 | 5,963 | 20 | 20 | 483 |
| 47 | 5,963 | 20 | 20 | 483 |
| 48 | 5,963 | 20 | 20 | 484 |
| 49 | 5,963 | 20 | 20 | 484 |
| 50 | 5,963 | 20 | 20 | 476 |
| 51 | 5,963 | 20 | 20 | 474 |
| 52 | 5,963 | 20 | 20 | 475 |
| 53 | 5,963 | 20 | 20 | 475 |
| 54 | 5,963 | 20 | 20 | 475 |
| 55 | 5,963 | 20 | 20 | 475 |
| 56 | 5,963 | 20 | 20 | 482 |
| 57 | 5,963 | 20 | 20 | 482 |
| 58 | 5,963 | 20 | 20 | 475 |
| 59 | 5,963 | 20 | 20 | 482 |
| 60 | 5,963 | 20 | 20 | 471 |

The decoder's last words:

```
adsb run: 11:00:45 5963 messages in the last 60 s, 20 aircraft (20 with a position), -2966.6 s behind, 482 MB in use
adsb run: 11:01:45 5963 messages in the last 60 s, 20 aircraft (20 with a position), -3014.6 s behind, 471 MB in use
adsb run: 357780 messages, 20 aircraft (20 with a position) at the end of 3600.0 s
```
