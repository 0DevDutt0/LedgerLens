"""Source and licence registry (phase 01).

Every dataset that is used must have a licence (an SPDX identifier from the allow-list), a URL and,
for archives, a SHA-256 and a byte count. Generated data needs a manifest path instead of an archive.
Deferred and excluded sources are recorded for transparency and cannot be used.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

SOURCE_KINDS = frozenset({"synthetic", "third_party_synthetic", "real"})
STATUSES = frozenset({"used", "pending_download", "deferred", "excluded"})
ALLOWED_LICENCES = frozenset({"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "OFL-1.1"})
UNLICENSED_MARKERS = frozenset({"", "UNVERIFIED", "CONFLICTING"})
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
FATURA_ID = "fatura-v2"
FATURA_BYTES = 690717658
FATURA_DOI = "10.5281/zenodo.10371464"


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    source_kind: str
    licence: str
    status: str
    url: str | None
    doi: str | None
    archive: str | None
    bytes: int | None
    sha256: str | None
    manifest: str | None
    notes: str


@dataclass(frozen=True)
class Registry:
    sources: tuple[Source, ...]

    def get(self, source_id: str) -> Source:
        for source in self.sources:
            if source.id == source_id:
                return source
        raise KeyError(source_id)


def parse_registry(data: dict) -> Registry:
    fields = (
        "id", "title", "source_kind", "licence", "status", "url", "doi",
        "archive", "bytes", "sha256", "manifest", "notes",
    )  # fmt: skip
    sources = tuple(Source(**{key: entry[key] for key in fields}) for entry in data["sources"])
    return Registry(sources=sources)


def load_registry(path: Path) -> Registry:
    return parse_registry(json.loads(path.read_text(encoding="utf-8")))


def validate(registry: Registry) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for source in registry.sources:
        prefix = f"{source.id}:"
        if not ID_PATTERN.match(source.id):
            errors.append(f"{prefix} invalid source id")
        if source.id in seen:
            errors.append(f"duplicate source id {source.id}")
        seen.add(source.id)
        if source.source_kind not in SOURCE_KINDS:
            errors.append(f"{prefix} unknown source_kind {source.source_kind!r}")
        if source.status not in STATUSES:
            errors.append(f"{prefix} unknown status {source.status!r}")
        if source.status in ("used", "pending_download"):
            if source.licence in UNLICENSED_MARKERS or source.licence not in ALLOWED_LICENCES:
                errors.append(f"{prefix} licence {source.licence!r} is not an allowed SPDX identifier")
        if source.status == "used":
            if source.archive is None and not source.manifest:
                errors.append(f"{prefix} generated data needs a manifest path")
            if source.archive is not None:
                if not source.url:
                    errors.append(f"{prefix} a used archive needs a url")
                if source.sha256 is None or not SHA256_PATTERN.match(source.sha256):
                    errors.append(f"{prefix} a used archive needs a sha256 (64 lower-case hex)")
                if not source.bytes or source.bytes <= 0:
                    errors.append(f"{prefix} a used archive needs a positive byte count")
        if source.id == FATURA_ID:
            if source.licence != "CC-BY-4.0":
                errors.append(f"{prefix} licence must be the SPDX identifier CC-BY-4.0")
            if source.doi != FATURA_DOI:
                errors.append(f"{prefix} doi must be {FATURA_DOI}")
            if source.bytes != FATURA_BYTES:
                errors.append(f"{prefix} bytes must be {FATURA_BYTES} (Zenodo record size)")
            if source.archive != "FATURA2.zip":
                errors.append(f"{prefix} archive must be FATURA2.zip")
    return errors


def assert_usable(registry: Registry, source_id: str) -> None:
    source = registry.get(source_id)
    if source.status != "used":
        raise ValueError(f"source {source_id} has status {source.status!r} and cannot be used")
