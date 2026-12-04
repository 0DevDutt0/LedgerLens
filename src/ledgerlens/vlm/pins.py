"""Pinned VLM candidates and the model-folder guard (phase 03, design D1 and D4).

A model folder is used only if its config names an allow-listed model type, and, when a pin is given,
only if every pinned file hashes to its recorded SHA-256. The type check runs first, from the config
alone, so an unsupported architecture is refused before any weights are read. Nothing here touches the
network: a missing folder is an error, never a download.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ledgerlens.ocr.pins import ModelIntegrityError, verify_model_file

ALLOWED_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_vl"})
SCHEMA_VERSION = 1
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

__all__ = [
    "ALLOWED_MODEL_TYPES",
    "CandidatePin",
    "FilePin",
    "ModelIntegrityError",
    "ModelNotAvailableError",
    "UnsupportedModelError",
    "check_model_dir",
    "load_pins",
]


class UnsupportedModelError(ValueError):
    """The model folder's config names a model type that has not been reviewed."""


class ModelNotAvailableError(FileNotFoundError):
    """The model folder, its config or a pinned file is missing. No download is attempted."""


@dataclass(frozen=True)
class FilePin:
    filename: str
    sha256: str


@dataclass(frozen=True)
class CandidatePin:
    name: str
    repo_id: str
    revision: str
    license: str
    role: str
    files: tuple[FilePin, ...]


def load_pins(path: Path) -> dict[str, CandidatePin]:
    """Read the pins file (schema version 1) into a dict keyed by candidate name."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"pins file schema_version must be {SCHEMA_VERSION}")
    pins: dict[str, CandidatePin] = {}
    for entry in data["candidates"]:
        name = entry["name"]
        if not _REVISION.fullmatch(entry["revision"]):
            raise ValueError(f"{name}: revision must be 40 lowercase hex characters")
        files = tuple(FilePin(filename=item["filename"], sha256=item["sha256"]) for item in entry["files"])
        for item in files:
            if not _SHA256.fullmatch(item.sha256):
                raise ValueError(f"{name}: {item.filename} sha256 must be 64 lowercase hex characters")
        pins[name] = CandidatePin(
            name=name,
            repo_id=entry["repo_id"],
            revision=entry["revision"],
            license=entry["license"],
            role=entry["role"],
            files=files,
        )
    return pins


def check_model_dir(model_dir: Path, pin: CandidatePin | None = None) -> str:
    """Return the config's model_type after the allow-list check and, with a pin, the hash checks."""
    model_dir = Path(model_dir)
    config = model_dir / "config.json"
    if not config.is_file():
        raise ModelNotAvailableError(f"model folder is missing or has no config.json: {model_dir.name}")
    try:
        model_type = json.loads(config.read_text(encoding="utf-8")).get("model_type")
    except (json.JSONDecodeError, AttributeError):
        raise UnsupportedModelError("config.json could not be read as a JSON object") from None
    if model_type not in ALLOWED_MODEL_TYPES:
        raise UnsupportedModelError(f"model_type {str(model_type)[:40]!r} is not in the allow-list")
    if pin is not None:
        root = model_dir.resolve()
        for file_pin in pin.files:
            target = (model_dir / file_pin.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"pinned filename leaves the model folder: {file_pin.filename[:60]!r}")
            if not target.is_file():
                raise ModelNotAvailableError(f"pinned file is missing: {file_pin.filename}")
            verify_model_file(target, file_pin.sha256)
    return model_type
