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

## modes1_antirez_data.json

antirez's dump1090's `/data.json` (its web map's feed, `aircraftsToJson`) after
all of `data/modes1.bin`, for `tests/test_legacy_json.py` (stretch goal 7).

- Referee: the same build as above.
- antirez serves HTTP only between sample buffers, and with `--ifile FILE` it
  skips a file's last, partial buffer (the reader flags the end before the main
  loop reaches it). So the file goes in on standard input, followed by a steady
  stream of byte 127 (no signal: no messages, no change to any aircraft), which
  keeps the loop turning until the page has been fetched. `--interactive` makes
  it track aircraft from the start; otherwise it tracks none until its first
  HTTP request. Under WSL, in the dump1090 directory, with `$FILE` the path of
  modes1.bin:

  ```
  ( cat "$FILE"; while true; do head -c 262144 /dev/zero | tr '\0' '\177'; sleep 0.05; done ) |
      timeout 8 ./dump1090 --ifile - --net --net-http-port 18080 --interactive > /dev/null &
  sleep 3; curl -s --http1.0 http://127.0.0.1:18080/data.json > modes1_antirez_data.json
  ```

## aircraft_snapshot.json

The `aircraft.json` snapshot test's expected output (M5). Regenerate it only
deliberately, with `python tests/update_snapshot.py`, and review the diff.
