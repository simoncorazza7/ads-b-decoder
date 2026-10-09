# M6 benchmark

Recording: data/bench60.bin, 20 aircraft for 60 s at 15 dB (seed 60). Machine: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, Python 3.14.6.

| Demodulator | Samples timed | Seconds | Samples/s | x real time | Messages |
|---|---|---|---|---|---|
| reference (adsb/demod.py) | 4,000,000 | 123.8 | 32,314 | 0.02 | 196 |

Target: 6,000,000 samples/s (3x real time).
