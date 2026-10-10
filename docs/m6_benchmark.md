# M6 benchmark

Recording: data/bench60.bin, 20 aircraft for 60 s at 15 dB (seed 60). Machine: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, Python 3.14.6.

| Demodulator | Samples timed | Seconds | Samples/s | x real time | Messages |
|---|---|---|---|---|---|
| reference (adsb/demod.py) | 4,000,000 | 16.9 | 237,179 | 0.12 | 196 |
| fast (adsb/demod_fast.py), 1 thread | 120,000,000 | 12.1 | 9,910,695 | 4.96 | 5,963 |
| fast (adsb/demod_fast.py), 12 threads | 120,000,000 | 6.8 | 17,605,308 | 8.80 | 5,963 |

Target: 6,000,000 samples/s (3x real time).

The fast path was first warmed up on the recording's first 2 s (1.0 s: loading compiled kernels and filling weight tables).

Measured on mains power. On battery the same laptop runs far slower: on
2026-10-09 the reference managed about 35,000 samples/s and the fast path
about 2.8 MS/s.
