"""Document pipeline: input path to ExtractedDocument (phase 02, Tasks 4 to 11).

Steps: resolve the input inside the allowed root, check its size, copy the original into the work
directory and hash the copy, detect the kind from the content, run the isolated worker to rasterise
the pages, extract word tokens by route, classify, extract the header and the lines, and assemble
the output with its provenance.

Orientation is corrected on the OCR route only. A page that the text-line classifier reports as
upside down is rotated 180 degrees before recognition, and the transform is recorded in provenance.
Nothing is silently truncated: a document that breaks a schema bound raises.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from ledgerlens.classify.rules import classify
from ledgerlens.domain.geometry import Transform
from ledgerlens.domain.values import FieldState
from ledgerlens.extract.header import EvidenceContext, extract_header
from ledgerlens.extract.lines import extract_lines
from ledgerlens.extract.schema import ExtractedDocument, Provenance
from ledgerlens.extract.tokens import Token
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import DPI
from ledgerlens.ingest.paths import resolve_input
from ledgerlens.ingest.pdf_text import native_word_tokens
from ledgerlens.ingest.preprocess import (
    DESKEW_ENABLED,
    MIN_DESKEW_DEG,
    deskew_page,
    estimate_skew_degrees,
    orientation_chain,
)
from ledgerlens.ingest.runner import run_isolated
from ledgerlens.ingest.signature import check_size, detect_kind
from ledgerlens.ocr.engine import LineOcr

HASH_CHUNK_BYTES = 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _kind_of(original: Path) -> str:
    with original.open("rb") as handle:
        return detect_kind(handle.read(1024))


def process_document(
    path: Path,
    allowed_root: Path,
    work_dir: Path,
    route: Literal["native", "ocr"],
    ocr: LineOcr | None = None,
) -> ExtractedDocument:
    resolved = resolve_input(path, allowed_root)
    check_size(resolved.stat().st_size)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    original = work_dir / "original.bin"
    shutil.copyfile(resolved, original)
    document_sha256 = _sha256(original)
    kind_of_input = _kind_of(original)
    if route == "native" and kind_of_input != "pdf":
        raise IngestError(IngestCode.UNSUPPORTED_TYPE, "the native route accepts PDF input only")
    if route == "ocr" and ocr is None:
        raise ValueError("the ocr route needs a LineOcr instance")

    job_file = work_dir / "job.json"
    job_file.write_text(
        json.dumps({"source": str(original), "kind": kind_of_input, "job_dir": str(work_dir), "dpi": DPI}),
        encoding="utf-8",
    )
    result = run_isolated(job_file)
    if result.get("ok") is not True:
        raise IngestError(IngestCode.PARSE_FAILED, "the worker did not return pages")

    created_at = datetime.now(timezone.utc)
    transforms: list[Transform] = []
    page_chains: dict[int, tuple[Transform, ...]] = {}
    tokens: list[Token] = []
    if route == "native":
        route_label: Literal["native_text", "ocr"] = "native_text"
        engine_revision = None
        for page in result["pages"]:
            tokens.extend(native_word_tokens(original, page["index"], DPI))
    else:
        route_label = "ocr"
        engine_revision = ocr.engine_revision
        for page in result["pages"]:
            image = Image.open(page["png"]).convert("RGB")
            chain: list[Transform] = []
            if ocr.page_is_upside_down(image):
                image = image.transpose(Image.Transpose.ROTATE_180)
                chain.extend(orientation_chain(True, image.width, image.height))
            if DESKEW_ENABLED:
                skew = estimate_skew_degrees(np.asarray(image.convert("L")))
                if abs(skew) >= MIN_DESKEW_DEG:
                    image, turn = deskew_page(image, skew)
                    chain.append(turn)
            page_chains[page["index"]] = tuple(chain)
            transforms.extend(chain)
            tokens.extend(ocr.recognize_words(image, page_index=page["index"]))

    kind = classify(" ".join(token.text for token in tokens)).label
    context = EvidenceContext(
        document_sha256=document_sha256,
        route=route_label,
        created_at=created_at,
        model_revision=engine_revision,
        page_transforms=tuple(sorted(page_chains.items())),
    )
    header = extract_header(tokens, kind, context)
    currency = header.currency.normalized if header.currency.state is FieldState.PRESENT else None
    lines = extract_lines(tokens, context, currency)
    return ExtractedDocument(
        document_sha256=document_sha256,
        route=route_label,
        kind=kind,
        header=header,
        lines=lines,
        provenance=Provenance(
            engine_revision=engine_revision,
            dpi=DPI,
            created_at=created_at,
            transform_chain=tuple(transforms),
        ),
    )
