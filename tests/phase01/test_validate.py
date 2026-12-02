from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ledgerlens.datasets.validate import schema_errors, vendor_overlap, verify_index_files


def _write_document(split_dir: Path, body: bytes) -> dict:
    folder = split_dir / "TX-1" / "TX-1-PO"
    folder.mkdir(parents=True)
    (folder / "ground_truth.json").write_bytes(body)
    record = {
        "transaction_id": "TX-1",
        "document_id": "TX-1-PO",
        "files": {"ground_truth.json": hashlib.sha256(body).hexdigest()},
    }
    index = split_dir / "index.jsonl"
    index.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return record


def test_vendor_overlap_reports_vendors_present_in_two_splits():
    assert vendor_overlap({"train": {"V1", "V2"}, "validation": {"V2", "V3"}}) == {"V2"}
    assert vendor_overlap({"train": {"V1"}, "validation": {"V2"}}) == set()


def test_verify_index_files_detects_a_changed_file(tmp_path):
    split_dir = tmp_path / "train"
    _write_document(split_dir, b'{"ok": true}')
    assert verify_index_files(split_dir, split_dir / "index.jsonl") == []
    (split_dir / "TX-1" / "TX-1-PO" / "ground_truth.json").write_bytes(b'{"ok": false}')
    problems = verify_index_files(split_dir, split_dir / "index.jsonl")
    assert problems and "TX-1-PO" in problems[0]


def test_schema_errors_flags_a_ground_truth_file_that_does_not_validate(tmp_path):
    split_dir = tmp_path / "train"
    _write_document(split_dir, b"{}")
    errors = schema_errors(split_dir, split_dir / "index.jsonl")
    assert errors and "TX-1-PO" in errors[0]
