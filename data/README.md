# data/

Recordings and synthetic IQ files. `*.bin` files are gitignored, so this file
records where each one comes from and how to check you have the right copy.

## Synthetic files

Made with `python -m adsb synth`; see `adsb/synth.py` for the signal model and
the SNR definition. Each `NAME.bin` gets a `NAME.truth.jsonl` beside it: one
JSON line per message, with its start time, nearest sample, hex and the true
aircraft state. Truth files are gitignored too, because their positions reveal
the receiver location.

The same command and `--seed` always reproduce the same bytes, so a synthetic
file can be regenerated instead of stored. For example (about 100 s, 1.2 GB):

```
python -m adsb synth --scenario --aircraft 20 --minutes 5 --snr 15 --seed 0 --out data/scenario.bin
```

Scenarios centre on the receiver in `config.local.toml`, or on `--receiver LAT,LON`.

Two evidence scripts make their own files, around the public test location
52.0° N, 4.5° E:

- `bench60.bin` (240 MB): `python docs/m6_benchmark.py`, the M6 benchmark.
- `m3_clean.bin` (4 MB): `python docs/dump1090_evidence.py`, a clean 30 dB file
  for dump1090. dump1090's output for it, `m3_clean.dump1090.txt`, is gitignored
  as well; the script says how to make it.

## modes1.bin

A short real-world recording shipped with antirez's original dump1090 as its
test file. It is the M4 demodulator benchmark, compared against the golden
output in `tests/golden/modes1_dump1090.txt`.

| | |
|---|---|
| Source | <https://github.com/antirez/dump1090>, `testfiles/modes1.bin` |
| Pinned URL | <https://raw.githubusercontent.com/antirez/dump1090/7ca5a4b3a40293343be92f4b9840259935340597/testfiles/modes1.bin> |
| Commit | `7ca5a4b3a40293343be92f4b9840259935340597` (2013-01-05), the last commit to change the file |
| Size | 713,736 bytes |
| SHA-256 | `3a33e16025da8669149c780075950b4e908ca036ea21f9583c113f60d5fb3094` |
| Format | interleaved unsigned 8-bit I/Q, centred near 127.5, 2.0 MS/s |
| Length | 356,868 IQ samples = 0.178 s of file, but about 2 minutes of flight (see below) |
| Licence | BSD-3-Clause, the licence of the dump1090 repository (notice below) |

To fetch and verify it from the repo root (these commands work in cmd, PowerShell and bash):

```
python -c "import urllib.request as u; u.urlretrieve('https://raw.githubusercontent.com/antirez/dump1090/7ca5a4b3a40293343be92f4b9840259935340597/testfiles/modes1.bin', 'data/modes1.bin')"
python -c "import hashlib; print(hashlib.sha256(open('data/modes1.bin', 'rb').read()).hexdigest())"
```

The printed hash must match the SHA-256 above.

### Its timestamps are not real time

All 335 messages come from one aircraft, 4D2023 (AMC421), near Malta. Its
position messages step down 25 ft each, about 2.5 ms apart in the file, while
its velocity messages report a descent of about 1,900 ft/min. From the first
position (24,275 ft) to the last (20,025 ft) is therefore about 2¼ minutes of
flight in 0.178 s of file: the quiet gaps between messages have been cut out.
Sample-index times are fine for pairing frames and for comparing with other
decoders fed the same times, but `seen` values and message rates from this
file mean nothing physically.

### Licence notice

```
Copyright (c) 2012-present, Salvatore Sanfilippo <antirez@gmail.com>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
