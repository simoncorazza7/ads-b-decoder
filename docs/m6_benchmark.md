# M6 benchmark

Recording: data/bench60.bin, 20 aircraft for 60 s at 15 dB (seed 60). Machine: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel, Python 3.14.6.

| Demodulator | Samples timed | Seconds | Samples/s | x real time | Messages |
|---|---|---|---|---|---|
| reference (adsb/demod.py) | 4,000,000 | 107.2 | 37,330 | 0.02 | 196 |
| fast (adsb/demod_fast.py) | 120,000,000 | 826.8 | 145,140 | 0.07 | 5,963 |

Target: 6,000,000 samples/s (3x real time).
