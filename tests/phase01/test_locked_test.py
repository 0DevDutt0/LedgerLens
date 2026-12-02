from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEALED_NAME = "ledgerlens-sealed"
ALLOWED_REFERENCES = {
    "scripts/generate_locked_test.py",
    "tests/phase01/test_locked_test.py",
}


def _manifest() -> dict:
    return json.loads((REPO / "manifests" / "locked_test.json").read_text(encoding="utf-8"))


def _development_vendors() -> set[str]:
    vendors: set[str] = set()
    for path in sorted((REPO / "manifests" / "index").glob("dev_synthetic_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            vendors.add(json.loads(line)["group_keys"]["vendor_id"])
    return vendors


def test_the_locked_manifest_is_sealed_and_commits_to_a_seed_without_revealing_it():
    manifest = _manifest()
    assert manifest["status"] == "sealed"
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["seed_commitment_sha256"])
    assert manifest["real_documents"] == 0
    assert manifest["documents"] == 300


def test_the_locked_test_shares_no_vendor_with_development():
    manifest = _manifest()
    assert not (set(manifest["vendor_ids"]) & _development_vendors())
    assert manifest["vendors_shared_with_development"] == 0
    assert len(manifest["vendor_ids"]) == manifest["vendors"] == len(set(manifest["vendor_ids"]))


def test_the_sealed_path_is_referenced_only_by_the_generator_and_this_test():
    offenders = []
    for folder in ("src", "scripts", "tests"):
        for path in (REPO / folder).rglob("*.py"):
            relative = path.relative_to(REPO).as_posix()
            if SEALED_NAME in path.read_text(encoding="utf-8") and relative not in ALLOWED_REFERENCES:
                offenders.append(relative)
    assert offenders == [], f"development code references the sealed location: {offenders}"


def test_the_access_procedure_is_recorded():
    procedure = (REPO / "docs" / "evaluation" / "locked-test-access.md").read_text(encoding="utf-8")
    assert "phase 13" in procedure.lower()
    assert "log" in procedure.lower()
