"""Generate the sealed locked test set (phase 01, design D10). Run once.

The seed is random (secrets.token_hex) and lives only in E:\\ledgerlens-sealed, outside the repository.
Only the SHA-256 of the seed is committed, together with per-file counts and the index hash, in
manifests/locked_test.json. Vendors that already appear in the development splits are skipped,
so the locked test shares no vendor with development data. Every written file is read-only.

Nothing in this script reads the locked set; phase 13 is the only planned reader (see
docs/evaluation/locked-test-access.md). The script refuses to run if a sealed seed already exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.synthetic.generator import generate_transaction  # noqa: E402
from ledgerlens.synthetic.layout import build_annotations, layout_document  # noqa: E402
from ledgerlens.synthetic.plan import scenario_plan  # noqa: E402
from ledgerlens.synthetic.render_pdf import render_pdf  # noqa: E402
from ledgerlens.synthetic.render_raster import render_png  # noqa: E402
from ledgerlens.synthetic.rng import derive_seed  # noqa: E402
from ledgerlens.synthetic.version import generator_version  # noqa: E402

SEALED = Path("E:/ledgerlens-sealed")
DOCUMENT_TARGET = 300
MANIFEST = PROJECT_ROOT / "manifests" / "locked_test.json"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD)


def development_vendors() -> set[str]:
    vendors: set[str] = set()
    for path in sorted((PROJECT_ROOT / "manifests" / "index").glob("dev_synthetic_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            vendors.add(json.loads(line)["group_keys"]["vendor_id"])
    return vendors


def main() -> int:
    seed_path = SEALED / "seed.txt"
    if seed_path.exists():
        raise SystemExit("refusing to run: a sealed seed already exists")
    SEALED.mkdir(parents=True, exist_ok=True)
    seed = secrets.token_hex(32)
    seed_path.write_text(seed + "\n", encoding="utf-8")
    _read_only(seed_path)

    excluded = development_vendors()
    locked_root = SEALED / "locked"
    index_path = SEALED / "locked-index.jsonl"
    written = 0
    transactions = 0
    skipped_shared_vendor = 0
    vendors: set[str] = set()
    labels: Counter[str] = Counter()
    number = 0
    with index_path.open("w", encoding="utf-8", newline="\n") as index:
        while written < DOCUMENT_TARGET:
            seed_value = derive_seed(seed, "transaction", number)
            transaction = generate_transaction(seed_value, "locked", scenario_plan(seed, number))
            number += 1
            if transaction.vendor.vendor_id in excluded:
                skipped_shared_vendor += 1
                continue
            transactions += 1
            vendors.add(transaction.vendor.vendor_id)
            for document in transaction.documents:
                layout = layout_document(document, transaction.vendor)
                annotation = build_annotations(document, layout)
                folder = locked_root / transaction.transaction_id / document.document_id
                folder.mkdir(parents=True, exist_ok=True)
                files = {
                    "ground_truth.json": document.model_dump_json(indent=2).encode("utf-8"),
                    "annotations.json": annotation.model_dump_json(indent=2).encode("utf-8"),
                    "document.pdf": render_pdf(layout),
                }
                for page in layout.pages:
                    files[f"page-{page.index + 1}.png"] = render_png(page)
                for name, data in files.items():
                    target = folder / name
                    target.write_bytes(data)
                    _read_only(target)
                labels.update(document.scenario_labels)
                record = {
                    "transaction_id": transaction.transaction_id,
                    "document_id": document.document_id,
                    "document_kind": document.document_kind,
                    "scenario_labels": list(document.scenario_labels),
                    "page_count": len(layout.pages),
                    "files": {name: _sha256(data) for name, data in sorted(files.items())},
                }
                index.write(json.dumps(record, sort_keys=True) + "\n")
                written += 1
    _read_only(index_path)

    manifest = {
        "manifest_version": 1,
        "dataset": "ledgerlens-synthetic-locked-test",
        "status": "sealed",
        "source_kind": "synthetic",
        "licence": "CC-BY-4.0",
        "real_documents": 0,
        "seed_commitment_sha256": _sha256(seed.encode("utf-8")),
        "documents": written,
        "transactions": transactions,
        "vendors": len(vendors),
        "vendor_ids": sorted(vendors),
        "vendors_shared_with_development": 0,
        "skipped_transactions_with_shared_vendor": skipped_shared_vendor,
        "scenario_label_counts": dict(sorted(labels.items())),
        "generator_version_sha256": generator_version(),
        "index_sha256": _sha256(index_path.read_bytes()),
        "sealed_location": "E:\\ledgerlens-sealed (outside the repository; not committed)",
        "access_procedure": "docs/evaluation/locked-test-access.md",
        "claims": "Synthetic only. No real-world accuracy claims.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"sealed documents={written} transactions={transactions} vendors={len(vendors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
