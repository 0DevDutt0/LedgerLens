"""Draw the FATURA screening subset: 25 validation documents per template, fixed seed (design D13, plan Task 11).

Usage (from the repository root):
  LedgerLens\\Scripts\\python.exe scripts\\make_screening_subset.py

Writes manifests/index/phase03_fatura_screening.jsonl (200 rows of the phase 01 index, sorted by document id)
and prints its SHA-256. The hash is recorded in the protocol document before any validation run. Only rows of
the validation split can be drawn.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _path in (SCRIPTS_DIR, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_baseline  # noqa: E402

OUTPUT = PROJECT_ROOT / "manifests" / "index" / "phase03_fatura_screening.jsonl"
PER_TEMPLATE = 25
SEED = 0


def select_screening_subset(rows: Sequence[dict], per_template: int = PER_TEMPLATE, seed: int = SEED) -> list[dict]:
    """per_template rows from every template, drawn with a seeded RNG; returned sorted by document id."""
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("only validation rows may be drawn")
    by_template: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_template[row["transaction_id"]].append(row)
    rng = random.Random(seed)
    chosen: list[dict] = []
    for template in sorted(by_template):
        members = sorted(by_template[template], key=lambda row: row["document_id"])
        if len(members) < per_template:
            raise ValueError(f"template {template} has only {len(members)} rows")
        chosen.extend(rng.sample(members, per_template))
    return sorted(chosen, key=lambda row: row["document_id"])


def main() -> int:
    rows = [row for row in run_baseline._read_index(run_baseline.FATURA_INDEX) if row["split"] == "validation"]
    subset = select_screening_subset(rows)
    data = ("\n".join(json.dumps(row, sort_keys=True) for row in subset) + "\n").encode("utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(data)
    print(f"wrote {OUTPUT.relative_to(PROJECT_ROOT)}: {len(subset)} rows, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
