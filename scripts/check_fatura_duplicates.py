"""Duplicate checks for the FATURA dev set (phase 01).

Exact duplicates: identical image bytes (SHA-256). Near duplicates: dHash distance <= 4 AND text
Jaccard >= 0.9, the same rule as src/ledgerlens/datasets/dupes.py. Checks pairs within and across
splits. Writes the results into manifests/fatura_dev.json under "duplicate_checks".
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.datasets.dupes import NEAR_HAMMING, dhash, shingle_jaccard  # noqa: E402

IMAGES = PROJECT_ROOT / "data" / "interim" / "fatura" / "invoices_dataset_final" / "images"
CONVERTED = PROJECT_ROOT / "data" / "interim" / "fatura" / "converted"
INDEX = PROJECT_ROOT / "manifests" / "index" / "fatura_dev_index.jsonl"
MANIFEST = PROJECT_ROOT / "manifests" / "fatura_dev.json"


def main() -> int:
    records = [json.loads(line) for line in INDEX.read_text(encoding="utf-8").splitlines() if line.strip()]
    documents = []
    for record in records:
        stem = record["document_id"]
        image = (IMAGES / f"{stem}.jpg").read_bytes()
        converted = json.loads((CONVERTED / record["split"] / record["transaction_id"] / stem / "fatura.json").read_text(encoding="utf-8"))
        text = " ".join(region["raw_text"] or "" for region in converted["regions"])
        documents.append(
            {
                "id": stem,
                "split": record["split"],
                "sha256": hashlib.sha256(image).hexdigest(),
                "dhash": dhash(image),
                "text": text,
            }
        )

    by_sha: dict[str, list[str]] = {}
    for document in documents:
        by_sha.setdefault(document["sha256"], []).append(document["id"])
    exact_groups = [sorted(group) for group in by_sha.values() if len(group) > 1]
    split_of = {document["id"]: document["split"] for document in documents}
    exact_across = [group for group in exact_groups if len({split_of[item] for item in group}) > 1]

    hashes = np.array([document["dhash"] for document in documents], dtype=np.uint64)
    near_within = 0
    near_across: list[list[str]] = []
    checked_candidates = 0
    for first in range(len(documents) - 1):
        distances = np.bitwise_count(hashes[first] ^ hashes[first + 1 :])
        for offset in np.nonzero(distances <= NEAR_HAMMING)[0]:
            second = first + 1 + int(offset)
            checked_candidates += 1
            left, right = documents[first], documents[second]
            if shingle_jaccard(left["text"], right["text"]) < 0.9:
                continue
            if left["split"] == right["split"]:
                near_within += 1
            else:
                near_across.append([left["id"], right["id"]])

    result = {
        "documents": len(documents),
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_groups_across_splits": len(exact_across),
        "near_duplicate_candidates_by_dhash": checked_candidates,
        "near_duplicate_pairs_within_splits": near_within,
        "near_duplicate_pairs_across_splits": len(near_across),
        "across_split_examples": near_across[:10],
        "rule": "dHash distance <= 4 AND text word-shingle Jaccard >= 0.9",
    }
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["duplicate_checks"] = result
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0 if not exact_across and not near_across else 1


if __name__ == "__main__":
    raise SystemExit(main())
