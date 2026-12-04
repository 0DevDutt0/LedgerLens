"""One document through the VLM: ingestion, prompt, one retry, mapping (phase 03, design D5, D7, D10, D17).

prepare_pages repeats the first steps of ledgerlens.pipeline.process_document (resolve the input inside the
allowed root, check the size, copy and hash the original, detect the kind, rasterise in the isolated worker)
by calling the same checking functions. pipeline.py is not edited: process_document does the page work and
the OCR in one function. Hostile input raises IngestError before any model call.

extract_document asks the model once and, if the reply is invalid or truncated, once more with a fixed
instruction naming the failure code. An unavailable runtime (out of memory, no CUDA, input too large) is not
retried. The caller scores a status other than "ok" as an empty prediction (phase 02 rule for failures).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from PIL import Image

from ledgerlens.extract.schema import ExtractedDocument, Provenance
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import DPI
from ledgerlens.ingest.paths import resolve_input
from ledgerlens.ingest.runner import run_isolated
from ledgerlens.ingest.signature import check_size, detect_kind
from ledgerlens.vlm.mapping import map_output
from ledgerlens.vlm.parse import ParseCode, VlmParseError, parse_output
from ledgerlens.vlm.prompts import Exemplar, build_messages
from ledgerlens.vlm.runtime import GenerationResult, VlmUnavailable

_HASH_CHUNK_BYTES = 1024 * 1024
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class VlmDocumentResult:
    status: Literal["ok", "invalid", "unavailable"]
    document: ExtractedDocument | None
    attempts: int
    first_attempt_valid: bool
    failure_code: str | None  # a ParseCode value or a VlmUnavailable reason
    raw_texts: tuple[str, ...]
    generations: tuple[GenerationResult, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_pages(path: Path, allowed_root: Path, work_dir: Path) -> tuple[str, tuple[Image.Image, ...]]:
    """The SHA-256 of the original and its pages as RGB images, after the phase 02 safety checks."""
    resolved = resolve_input(path, allowed_root)
    check_size(resolved.stat().st_size)
    work_dir = Path(work_dir).resolve()  # the worker is a child process and reads these paths: they must be absolute
    work_dir.mkdir(parents=True, exist_ok=True)
    original = work_dir / "original.bin"
    shutil.copyfile(resolved, original)
    document_sha256 = _sha256(original)
    with original.open("rb") as handle:
        kind = detect_kind(handle.read(1024))
    job_file = work_dir / "job.json"
    job_file.write_text(
        json.dumps({"source": str(original), "kind": kind, "job_dir": str(work_dir), "dpi": DPI}),
        encoding="utf-8",
    )
    result = run_isolated(job_file)
    if result.get("ok") is not True:
        raise IngestError(IngestCode.PARSE_FAILED, "the worker did not return pages")
    pages = []
    for page in result["pages"]:
        with Image.open(page["png"]) as image:
            pages.append(image.convert("RGB"))
    return document_sha256, tuple(pages)


def extract_document(
    path: Path,
    allowed_root: Path,
    work_dir: Path,
    runtime,
    exemplars: Sequence[Exemplar] = (),
) -> VlmDocumentResult:
    document_sha256, pages = prepare_pages(path, allowed_root, work_dir)
    raw_texts: list[str] = []
    generations: list[GenerationResult] = []
    retry_code: ParseCode | None = None
    failure: ParseCode | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        result = runtime.generate(build_messages(pages, exemplars, retry_code))
        if isinstance(result, VlmUnavailable):
            return VlmDocumentResult(
                "unavailable", None, attempt, False, result.reason, tuple(raw_texts), tuple(generations)
            )
        raw_texts.append(result.text)
        generations.append(result)
        try:
            output = parse_output(result.text, truncated=result.truncated)
        except VlmParseError as exc:
            failure = retry_code = exc.code
            continue
        mapped = map_output(output)
        document = ExtractedDocument(
            document_sha256=document_sha256,
            route="vlm",
            kind=mapped.kind,
            header=mapped.header,
            lines=mapped.lines,
            provenance=Provenance(
                engine_revision=runtime.model_revision, dpi=DPI, created_at=datetime.now(timezone.utc)
            ),
        )
        return VlmDocumentResult(
            "ok", document, attempt, attempt == 1, None, tuple(raw_texts), tuple(generations)
        )
    return VlmDocumentResult(
        "invalid", None, MAX_ATTEMPTS, False, failure.value, tuple(raw_texts), tuple(generations)
    )
