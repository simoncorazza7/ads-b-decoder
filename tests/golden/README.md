# Golden files

## modes1_dump1090.txt

The M4 golden list: every message antirez's dump1090 prints for
`data/modes1.bin`, one AVR line (`*hex;`, lowercase) each.

- Referee: https://github.com/antirez/dump1090 at commit `efe64db` (2026-02-15),
  built with its Makefile under WSL (Ubuntu), against Ubuntu's `librtlsdr-dev`.
- Input: `data/modes1.bin`, SHA-256 `3a33e160…94` (see `data/README.md`), which
  is also the file in dump1090's own `testfiles/`.
- Command, from the repository root:

  ```
  ./dump1090 --ifile data/modes1.bin --raw > tests/golden/modes1_dump1090.txt
  ```

dump1090's `--stats` on the same file: 415 valid preambles, 211 with good CRC,
6 errors corrected, 217 usable messages. `tests/test_m4_golden.py` checks we
recover them; `docs/dump1090_evidence.md` compares the two in detail.

## aircraft_snapshot.json

The `aircraft.json` snapshot test's expected output (M5). Regenerate it only
deliberately, with `python tests/update_snapshot.py`, and review the diff.
