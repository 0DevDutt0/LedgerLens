"""Build the development split manifest (phase 01).

Reads data/synthetic/generation.json and the per-split index files, copies the indexes into
manifests/index/ (hashes only, no documents), and writes manifests/dev_synthetic.json with counts,
seed, generator version and the SHA-256 of every index. It refuses to write if any vendor appears
in two splits (a group leak).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.datasets.validate import vendor_overlap  # noqa: E402

DATA = PROJECT_ROOT / "data" / "synthetic"
MANIFESTS = PROJECT_ROOT / "manifests"


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    generation = json.loads((DATA / "generation.json").read_text(encoding="utf-8"))
    (MANIFESTS / "index").mkdir(parents=True, exist_ok=True)
    splits: dict[str, dict] = {}
    vendors: dict[str, set[str]] = {}
    for split in generation["targets"]:
        source = DATA / split / "index.jsonl"
        target = MANIFESTS / "index" / f"dev_synthetic_{split}.jsonl"
        shutil.copyfile(source, target)
        records = _records(source)
        vendors[split] = {record["group_keys"]["vendor_id"] for record in records}
        labels = Counter(label for record in records for label in record["scenario_labels"])
        kinds = Counter(record["document_kind"] for record in records)
        splits[split] = {
            "documents": len(records),
            "transactions": len({record["transaction_id"] for record in records}),
            "vendors": len(vendors[split]),
            "pages": sum(record["page_count"] for record in records),
            "document_kinds": dict(sorted(kinds.items())),
            "scenario_label_counts": dict(sorted(labels.items())),
            "index_file": f"manifests/index/dev_synthetic_{split}.jsonl",
            "index_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    shared = vendor_overlap(vendors)
    if shared:
        raise SystemExit(f"refusing to write the manifest: vendors cross splits: {sorted(shared)[:5]}")
    manifest = {
        "manifest_version": 1,
        "dataset": "ledgerlens-synthetic-dev",
        "source_id": "synthetic-ledgerlens",
        "source_kind": "synthetic",
        "licence": "CC-BY-4.0",
        "real_documents": 0,
        "global_seed": generation["global_seed"],
        "generator_version_sha256": generation["generator_version_sha256"],
        "targets": generation["targets"],
        "proportions": generation["proportions"],
        "transactions_generated": generation["transactions_generated"],
        "splits": splits,
        "vendors_shared_across_splits": 0,
        "claims": "Synthetic data only. No real-world accuracy claims.",
    }
    path = MANIFESTS / "dev_synthetic.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path} documents={sum(s['documents'] for s in splits.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
