"""Rewrite tests/golden/aircraft_snapshot.json (run from the repository root).

Only for a deliberate change to aircraft.json's format: run it, review the diff
with `git diff tests/golden/`, and say why in the commit. Never to make a failing
test pass.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_m5_criteria import SNAPSHOT, snapshot_text  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(snapshot_text(Path(tmp)), encoding="utf-8", newline="\n")
print(f"wrote {SNAPSHOT}; review it with git diff before committing")
