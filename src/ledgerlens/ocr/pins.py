"""Pinned RapidOCR ONNX model artifacts and SHA-256 verification (phase 02, decision D1).

Each pin copies the filename and SHA-256 from the RapidOCR registry
(python/rapidocr/default_models.yaml, release v3.10.0). A model file is
used only after its SHA-256 matches the pin.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_CHUNK_BYTES = 1024 * 1024
_ONNX_BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"


class ModelIntegrityError(ValueError):
    """A model file does not match its pinned SHA-256."""


@dataclass(frozen=True)
class ModelPin:
    role: Literal["det", "rec", "cls"]
    filename: str
    sha256: str
    source_url: str


MODEL_PINS: tuple[ModelPin, ...] = (
    ModelPin(
        role="det",
        filename="PP-OCRv6_det_small.onnx",
        sha256="090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
        source_url=f"{_ONNX_BASE}/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
    ),
    ModelPin(
        role="rec",
        filename="PP-OCRv6_rec_small.onnx",
        sha256="6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
        source_url=f"{_ONNX_BASE}/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
    ),
    ModelPin(
        role="cls",
        filename="ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        sha256="e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
        source_url=f"{_ONNX_BASE}/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    ),
)


def verify_model_file(path: Path, expected_sha256: str) -> None:
    """Raise ModelIntegrityError unless the file at `path` hashes to `expected_sha256`."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256.lower():
        raise ModelIntegrityError(f"{path.name}: SHA-256 does not match the pinned value")
