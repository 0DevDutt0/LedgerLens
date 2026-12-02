"""Generate labelled synthetic transactions into group-disjoint splits (phase 01).

Usage (from the project root, with the venv interpreter):
    python scripts\\generate_synthetic.py --global-seed ledgerlens-dev-2026-12-03 --train 1200 --validation 200 --calibration 150

Every transaction is generated from its index, then its vendor is assigned to a split by hashing
the vendor id (design D8). A vendor therefore never crosses splits. Writes, per document, under
<out>/<split>/<transaction_id>/<document_id>/:
    ground_truth.json, annotations.json, document.pdf and page-<n>.png
and one line per document in <out>/<split>/index.jsonl with the SHA-256 of every file.
Scenario labels come from a separate seeded stream, so the same arguments give the same dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.datasets.splits import assign_split  # noqa: E402
from ledgerlens.synthetic.generator import generate_transaction  # noqa: E402
from ledgerlens.synthetic.plan import scenario_plan  # noqa: E402
from ledgerlens.synthetic.layout import build_annotations, layout_document  # noqa: E402
from ledgerlens.synthetic.render_pdf import render_pdf  # noqa: E402
from ledgerlens.synthetic.render_raster import render_png  # noqa: E402
from ledgerlens.synthetic.rng import derive_seed  # noqa: E402
from ledgerlens.synthetic.version import generator_version  # noqa: E402

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_targets(args: argparse.Namespace) -> dict[str, int]:
    targets = {"train": args.train, "validation": args.validation, "calibration": args.calibration}
    if any(count <= 0 for count in targets.values()):
        raise SystemExit("every split target must be a positive integer")
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate labelled synthetic transactions.")
    parser.add_argument("--global-seed", required=True)
    parser.add_argument("--train", type=int, required=True, help="minimum documents in train")
    parser.add_argument("--validation", type=int, required=True, help="minimum documents in validation")
    parser.add_argument("--calibration", type=int, required=True, help="minimum documents in calibration")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    args = parser.parse_args(argv)

    targets = _parse_targets(args)
    total = sum(targets.values())
    proportions = {name: count / total for name, count in targets.items()}
    written = {name: 0 for name in targets}
    transactions_generated = 0
    index_handles = {}
    for name in targets:
        (args.out / name).mkdir(parents=True, exist_ok=True)
        index_handles[name] = (args.out / name / "index.jsonl").open("w", encoding="utf-8", newline="\n")
    try:
        index = 0
        while any(written[name] < targets[name] for name in targets):
            seed = derive_seed(args.global_seed, "transaction", index)
            transaction = generate_transaction(seed, "any", scenario_plan(args.global_seed, index))
            index += 1
            transactions_generated += 1
            split = assign_split(transaction.vendor.vendor_id, args.global_seed, proportions)
            if written[split] >= targets[split]:
                continue
            for document in transaction.documents:
                layout = layout_document(document, transaction.vendor)
                annotation = build_annotations(document, layout)
                folder = args.out / split / transaction.transaction_id / document.document_id
                folder.mkdir(parents=True, exist_ok=True)
                files = {
                    "ground_truth.json": document.model_dump_json(indent=2).encode("utf-8"),
                    "annotations.json": annotation.model_dump_json(indent=2).encode("utf-8"),
                    "document.pdf": render_pdf(layout),
                }
                for page in layout.pages:
                    files[f"page-{page.index + 1}.png"] = render_png(page)
                for name, data in files.items():
                    (folder / name).write_bytes(data)
                record = {
                    "split": split,
                    "transaction_id": transaction.transaction_id,
                    "document_id": document.document_id,
                    "document_kind": document.document_kind,
                    "scenario_labels": list(document.scenario_labels),
                    "page_count": len(layout.pages),
                    "group_keys": {
                        "vendor_id": document.group_keys.vendor_id,
                        "transaction_id": document.group_keys.transaction_id,
                    },
                    "files": {name: _sha256(data) for name, data in sorted(files.items())},
                }
                index_handles[split].write(json.dumps(record, sort_keys=True) + "\n")
                written[split] += 1
    finally:
        for handle in index_handles.values():
            handle.close()
    summary = {
        "global_seed": args.global_seed,
        "targets": targets,
        "proportions": proportions,
        "documents_written": written,
        "transactions_generated": transactions_generated,
        "generator_version_sha256": generator_version(),
    }
    (args.out / "generation.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"transactions_generated={transactions_generated} documents_written={json.dumps(written, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
