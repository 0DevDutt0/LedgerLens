"""Convert FATURA v2 annotations to the LedgerLens adapter record and write the dev manifest (phase 01).

Input:  data/interim/fatura/invoices_dataset_final (extracted by scripts/fetch_fatura.py).
Output: data/interim/fatura/converted/<split>/<template>/<document>/fatura.json (git-ignored),
        manifests/index/fatura_dev_index.jsonl (hashes only), manifests/fatura_dev.json (committed).

Only the white-background images are converted; the coloured variants share the same annotations.
Splits are assigned per template (50 templates), so a template never crosses splits.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.datasets.fatura import convert_document, load_label_map, split_templates  # noqa: E402
from ledgerlens.datasets.validate import verify_index_files  # noqa: E402

SOURCE = PROJECT_ROOT / "data" / "interim" / "fatura" / "invoices_dataset_final"
ANNOTATIONS = SOURCE / "Annotations" / "Original_Format"
IMAGES = SOURCE / "images"
CONVERTED = PROJECT_ROOT / "data" / "interim" / "fatura" / "converted"
LABEL_MAP = PROJECT_ROOT / "configs" / "fatura_label_map.json"
REGISTRY = PROJECT_ROOT / "configs" / "data_sources.json"
MANIFEST = PROJECT_ROOT / "manifests" / "fatura_dev.json"
INDEX = PROJECT_ROOT / "manifests" / "index" / "fatura_dev_index.jsonl"
SEED = "fatura-dev-2026-12-03"
PROPORTIONS = {"train": 0.7, "validation": 0.15, "calibration": 0.15}
ENGLISH_WORDS = ("invoice", "total", "date", "amount", "tax", "item", "quantity", "due", "bill", "address", "email", "bank", "price", "description", "subtotal", "number", "payment")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    label_map = load_label_map(LABEL_MAP)
    archive_sha = next(s for s in json.loads(REGISTRY.read_text(encoding="utf-8"))["sources"] if s["id"] == "fatura-v2")["sha256"]
    files = sorted(ANNOTATIONS.glob("*.json"), key=lambda p: (int(re.search(r"Template(\d+)", p.stem).group(1)), p.stem))
    templates = sorted({re.match(r"(Template\d+)_", p.stem).group(1) for p in files}, key=lambda t: int(t[8:]))
    assignment = split_templates(templates, SEED, PROPORTIONS)

    if CONVERTED.exists():
        shutil.rmtree(CONVERTED)
    for split in PROPORTIONS:
        (CONVERTED / split).mkdir(parents=True, exist_ok=True)

    region_status = Counter()
    source_classes = Counter()
    clipped = dropped = truncated = 0
    sizes = Counter()
    unknown_classes = Counter()
    documents_per_split = Counter()
    templates_per_split: dict[str, set[str]] = {split: set() for split in PROPORTIONS}
    ascii_chars = total_chars = 0
    keyword_hits = Counter()
    records = []
    for path in files:
        stem = path.stem
        template = re.match(r"(Template\d+)_", stem).group(1)
        split = assignment[template]
        image_path = IMAGES / f"{stem}.jpg"
        with Image.open(image_path) as image:
            width, height = image.size
        sizes[f"{width}x{height}"] += 1
        classes = json.loads(path.read_text(encoding="utf-8"))
        for source_class, value in classes.items():
            source_classes[source_class] += 1
            if source_class not in label_map["classes"]:
                unknown_classes[source_class] += 1
        document = convert_document(stem, classes, width, height, label_map)
        for region in document.regions:
            region_status[region.status] += 1
            clipped += int(region.clipped)
            if region.raw_text:
                total_chars += len(region.raw_text)
                ascii_chars += sum(1 for ch in region.raw_text if ord(ch) < 128)
                lowered = region.raw_text.lower()
                for word in ENGLISH_WORDS:
                    keyword_hits[word] += lowered.count(word)
        dropped += document.dropped_outside
        truncated += document.truncated_text
        folder = CONVERTED / split / template / stem
        folder.mkdir(parents=True, exist_ok=True)
        data = document.model_dump_json(indent=2).encode("utf-8")
        (folder / "fatura.json").write_bytes(data)
        documents_per_split[split] += 1
        templates_per_split[split].add(template)
        records.append({"split": split, "transaction_id": template, "document_id": stem, "files": {"fatura.json": _sha256(data)}})

    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with INDEX.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    integrity = {}
    for split in PROPORTIONS:
        split_records = [r for r in records if r["split"] == split]
        partial = INDEX.with_name(f"_tmp_{split}.jsonl")
        partial.write_text("\n".join(json.dumps(r, sort_keys=True) for r in split_records) + "\n", encoding="utf-8")
        integrity[split] = verify_index_files(CONVERTED / split, partial)
        partial.unlink()

    manifest = {
        "manifest_version": 1,
        "dataset": "fatura-v2-dev",
        "source_id": "fatura-v2",
        "source_kind": "third_party_synthetic",
        "licence": "CC-BY-4.0",
        "attribution": "FATURA: a multi-layout invoice image dataset (Zenodo 10371464, doi 10.5281/zenodo.10371464), licence CC BY 4.0",
        "real_documents": 0,
        "archive": "FATURA2.zip",
        "archive_sha256": archive_sha,
        "archive_bytes": 690717658,
        "documents_converted": len(records),
        "image_variant": "images/ (white background)",
        "page_dpi": 72,
        "image_sizes": dict(sizes),
        "splits": {
            split: {
                "documents": documents_per_split[split],
                "templates": len(templates_per_split[split]),
                "template_list": sorted(templates_per_split[split], key=lambda t: int(t[8:])),
            }
            for split in PROPORTIONS
        },
        "split_seed": SEED,
        "split_proportions": PROPORTIONS,
        "split_unit": "template (group)",
        "templates_crossing_splits": 0,
        "region_status_counts": dict(region_status),
        "source_class_counts": dict(source_classes.most_common()),
        "observed_source_classes": len(source_classes),
        "unmapped_source_classes": dict(unknown_classes),
        "regions_clipped_to_page": clipped,
        "regions_dropped_outside_page": dropped,
        "texts_truncated_to_500": truncated,
        "language_evidence": {
            "ascii_share_of_text": round(ascii_chars / total_chars, 4) if total_chars else None,
            "english_invoice_word_hits": dict(keyword_hits.most_common()),
        },
        "label_map_sha256": _sha256(LABEL_MAP.read_bytes()),
        "integrity_problems": {split: len(problems) for split, problems in integrity.items()},
        "claims": "Synthetic invoices from a third party. Not real documents. No real-world accuracy claims.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"documents": len(records), "splits": {s: documents_per_split[s] for s in PROPORTIONS}, "integrity": {s: len(p) for s, p in integrity.items()}}, sort_keys=True))
    return 0 if all(len(p) == 0 for p in integrity.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
