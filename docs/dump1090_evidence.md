# M3 and M4 evidence: dump1090

Referee: antirez/dump1090 at commit efe64db (2026-02-15), built under WSL (Ubuntu). Made by `python docs/dump1090_evidence.py`.

## M4: the golden list from modes1.bin

`tests/golden/modes1_dump1090.txt` holds dump1090's 217 messages; our
reference demodulator outputs 335 from the same file.

- **Recovered: 217 of 217 (100.0%).** Criterion: at least 95%.
- **Missed: 0.** Nothing to investigate.
- **Extra: 118** messages that dump1090 does not output. All pass our
  CRC policy; 0 extra DF17/18 have a nonzero remainder in
  pyModeS; our output names 1 aircraft in all. They are messages
  dump1090's simpler demodulator loses:
  ones half a sample off (which it only partly recovers), and ones whose plain
  slicing fails but our phase fit and coherent retries recover.

| Count | DF | CRC | Golden list | Found on |
|---:|---|---|---|---|
| 1 | DF0 | clean | another copy of a golden message | original stream |
| 1 | DF0 | clean | not in the golden list | half-sample stream |
| 1 | DF4 | clean | not in the golden list | original stream |
| 2 | DF5 | clean | another copy of a golden message | original stream |
| 13 | DF11 | clean | another copy of a golden message | half-sample stream |
| 24 | DF11 | clean | another copy of a golden message | original stream |
| 7 | DF17 | clean | another copy of a golden message | half-sample stream |
| 8 | DF17 | clean | another copy of a golden message | original stream |
| 20 | DF17 | clean | not in the golden list | half-sample stream |
| 29 | DF17 | clean | not in the golden list | original stream |
| 1 | DF17 | single-bit corrected | not in the golden list | half-sample stream |
| 3 | DF20 | clean | not in the golden list | half-sample stream |
| 5 | DF20 | clean | not in the golden list | original stream |
| 2 | DF21 | clean | not in the golden list | half-sample stream |
| 1 | DF21 | clean | not in the golden list | original stream |

Golden messages by DF: DF0 10, DF4 3, DF5 8, DF11 63, DF17 120, DF20 8, DF21 5. Ours: DF0 12, DF4 4, DF5 10, DF11 100, DF17 185, DF20 16, DF21 8.

## M3: dump1090 on a clean synthetic file

`data/m3_clean.bin`: 1000 messages, 30 dB (noise RMS 1.5 counts), 1 ms apart, no overlaps, nothing clipped, with random
sub-sample timing, carrier phase and frequency offset (up to 100 kHz).

| Decoder | Decoded | Output not sent |
|---|---:|---:|
| dump1090 | 817 (81.7%) | 0 |
| ours (fast path) | 1000 (100.0%) | 0 |

dump1090 decodes the file, and 0 of its outputs were never sent:
an independent decoder reads our signal as valid Mode S. It decodes
82% as many messages as we do here, against
65% on the real recording, so our synthetic signal is no harder
for it than real data. Of its misses among messages sent once,
63 of 67 are 0.4 to 0.5 samples off, the case its
phase correction only partly handles (binned by |offset| in samples):

| abs(offset) | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| sent | 45 | 81 | 69 | 66 | 83 | 41 |
| dump1090 missed | 3 | 0 | 0 | 1 | 22 | 41 |
