"""Dataset checks (phase 01): file integrity against the index, schema validity and split leakage.

Each function returns a list of problems. An empty list means the check passed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from ledgerlens.domain.annotations import AnnotationDocument
from ledgerlens.domain.documents import GroundTruthDocument


def _records(index_path: Path) -> list[dict]:
    return [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _document_folder(split_dir: Path, record: dict) -> Path:
    return split_dir / record["transaction_id"] / record["document_id"]


def verify_index_files(split_dir: Path, index_path: Path) -> list[str]:
    problems: list[str] = []
    for record in _records(index_path):
        folder = _document_folder(split_dir, record)
        for name, expected in record["files"].items():
            path = folder / name
            if not path.exists():
                problems.append(f"{record['document_id']}: missing {name}")
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                problems.append(f"{record['document_id']}: {name} does not match the index")
    return problems


def schema_errors(split_dir: Path, index_path: Path) -> list[str]:
    problems: list[str] = []
    for record in _records(index_path):
        folder = _document_folder(split_dir, record)
        try:
            GroundTruthDocument.model_validate_json((folder / "ground_truth.json").read_text(encoding="utf-8"))
            AnnotationDocument.model_validate_json((folder / "annotations.json").read_text(encoding="utf-8"))
        except (ValidationError, FileNotFoundError, ValueError) as error:
            problems.append(f"{record['document_id']}: {type(error).__name__}")
    return problems


def vendor_overlap(vendors_by_split: Mapping[str, set[str]]) -> set[str]:
    names = list(vendors_by_split)
    shared: set[str] = set()
    for position, first in enumerate(names):
        for second in names[position + 1 :]:
            shared |= vendors_by_split[first] & vendors_by_split[second]
    return shared
