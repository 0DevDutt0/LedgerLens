"""Validate the development synthetic dataset (phase 01).

Checks: every file against its index hash; every ground-truth and annotation file against the
schemas; no vendor in two splits; exact duplicates (page PNG bytes) within and across splits;
near duplicates (dHash <= 4 AND text Jaccard >= 0.9) within and across splits. Writes a JSON
report and exits non-zero if any check fails. Near duplicates across splits are leakage.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.datasets.dupes import NEAR_HAMMING, dhash, exact_duplicates, hamming, shingle_jaccard  # noqa: E402
from ledgerlens.datasets.validate import schema_errors, vendor_overlap, verify_index_files  # noqa: E402

DATA = PROJECT_ROOT / "data" / "synthetic"
REPORT = PROJECT_ROOT / "artifacts" / "phase01" / "validation-dev.json"


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    generation = json.loads((DATA / "generation.json").read_text(encoding="utf-8"))
    splits = list(generation["targets"])
    problems: dict[str, list[str]] = {}
    documents: list[dict] = []
    vendors: dict[str, set[str]] = {}
    for split in splits:
        index = DATA / split / "index.jsonl"
        records = _records(index)
        vendors[split] = {record["group_keys"]["vendor_id"] for record in records}
        problems[f"{split}.index_hashes"] = verify_index_files(DATA / split, index)
        problems[f"{split}.schemas"] = schema_errors(DATA / split, index)
        for record in records:
            record["split"] = split
            documents.append(record)

    problems["vendors_across_splits"] = [f"vendor {vendor} in several splits" for vendor in sorted(vendor_overlap(vendors))]

    def folder(record: dict) -> Path:
        return DATA / record["split"] / record["transaction_id"] / record["document_id"]

    pdf_hash = {
        record["document_id"]: hashlib.sha256((folder(record) / "document.pdf").read_bytes()).hexdigest()
        for record in documents
    }
    exact = exact_duplicates(pdf_hash)
    exact_across = [
        group for group in exact if len({next(r["split"] for r in documents if r["document_id"] == d) for d in group}) > 1
    ]
    problems["exact_duplicates_across_splits"] = [" ".join(group) for group in exact_across]

    page_hash = [dhash((folder(record) / "page-1.png").read_bytes()) for record in documents]
    text = {}
    for record in documents:
        annotation = json.loads((folder(record) / "annotations.json").read_text(encoding="utf-8"))
        text[record["document_id"]] = " ".join(field["value"]["raw"] or "" for field in annotation["fields"])
    near_within = 0
    near_across = []
    for first in range(len(documents)):
        for second in range(first + 1, len(documents)):
            if hamming(page_hash[first], page_hash[second]) > NEAR_HAMMING:
                continue
            left, right = documents[first], documents[second]
            if shingle_jaccard(text[left["document_id"]], text[right["document_id"]]) < 0.9:
                continue
            if left["split"] == right["split"]:
                near_within += 1
            else:
                near_across.append(f"{left['document_id']} {right['document_id']}")
    problems["near_duplicates_across_splits"] = near_across

    report = {
        "documents": len(documents),
        "splits": {split: sum(1 for r in documents if r["split"] == split) for split in splits},
        "near_duplicate_pairs_within_splits": near_within,
        "exact_duplicate_groups": len(exact),
        "checks": {name: {"problems": items[:20], "count": len(items)} for name, items in problems.items()},
        "passed": all(len(items) == 0 for items in problems.values()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"documents": report["documents"], "passed": report["passed"]}, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
