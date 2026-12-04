"""Fetch approved VLM candidates at their pinned revisions (phase 03, design D1 and D3).

Usage (from the repository root):
  LedgerLens\\Scripts\\python.exe scripts\\fetch_vlm_models.py --stage 1          (dry run: models, revisions, sizes)
  LedgerLens\\Scripts\\python.exe scripts\\fetch_vlm_models.py --stage 1 --yes    (download)
  LedgerLens\\Scripts\\python.exe scripts\\fetch_vlm_models.py --models qwen3.5-4b,qwen3.5-2b --yes

This is the only code in the project that may touch the network, and only for models the user has
approved (design section 9): stage 1 is the 0.8B smoke model, stage 2 the three main candidates,
stage 3 the conditional Qwen3-VL-2B. Without --yes nothing is contacted. With --yes the Hub is queried
without credentials (token=False), each model is downloaded at its pinned commit into
models/vlm/<name>/ (git-ignored), and only the files the Hub lists are sized and hashed: the
.cache/huggingface metadata folder that a local_dir download adds is ignored. Large files are checked
against the SHA-256 the Hub records, every file's SHA-256 is recorded, and the pins are written to
configs/vlm_candidates.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.ocr.pins import ModelIntegrityError  # noqa: E402
from ledgerlens.vlm.pins import SCHEMA_VERSION, CandidatePin, FilePin, check_model_dir  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models" / "vlm"
PINS_PATH = PROJECT_ROOT / "configs" / "vlm_candidates.json"
_CHUNK_BYTES = 1024 * 1024

# Copied from design D1 (Hub facts read 2026-12-03; artifacts/phase03/hub-metadata-20261203.jsonl).
CANDIDATES: dict[str, dict] = {
    "qwen3.5-4b": {
        "repo_id": "Qwen/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "role": "primary",
        "license": "apache-2.0",
        "size_bytes": 9342907469,
    },
    "qwen3.5-2b": {
        "repo_id": "Qwen/Qwen3.5-2B",
        "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "role": "fallback",
        "license": "apache-2.0",
        "size_bytes": 4571274023,
    },
    "qwen3-vl-4b": {
        "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
        "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "role": "contrast",
        "license": "apache-2.0",
        "size_bytes": 8887292732,
    },
    "qwen3-vl-2b": {
        "repo_id": "Qwen/Qwen3-VL-2B-Instruct",
        "revision": "89644892e4d85e24eaac8bacfd4f463576704203",
        "role": "conditional",
        "license": "apache-2.0",
        "size_bytes": 4266648961,
    },
    "qwen3.5-0.8b": {
        "repo_id": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "role": "smoke",
        "license": "apache-2.0",
        "size_bytes": 1769980465,
    },
}
STAGES: dict[int, tuple[str, ...]] = {
    1: ("qwen3.5-0.8b",),
    2: ("qwen3.5-4b", "qwen3.5-2b", "qwen3-vl-4b"),
    3: ("qwen3-vl-2b",),
}


def plan_files(model_info) -> list[tuple[str, int, str | None]]:
    """(filename, size, Hub SHA-256 or None) for every file the Hub lists at the pinned revision."""
    entries = []
    for sibling in model_info.siblings:
        if sibling.size is None:
            raise ModelIntegrityError(f"{sibling.rfilename}: the Hub did not return a size")
        entries.append((sibling.rfilename, int(sibling.size), sibling.lfs.sha256 if sibling.lfs else None))
    return entries


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_download(model_dir: Path, entries: Sequence[tuple[str, int, str | None]]) -> tuple[FilePin, ...]:
    """Size and hash only the listed files. A file with a Hub hash must match it. Returns the pins."""
    root = Path(model_dir).resolve()
    pins = []
    for filename, size, hub_sha in entries:
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ModelIntegrityError(f"{filename[:60]!r}: the name leaves the model folder")
        if not path.is_file():
            raise ModelIntegrityError(f"{filename}: the file is missing after download")
        if path.stat().st_size != size:
            raise ModelIntegrityError(f"{filename}: size {path.stat().st_size} differs from the Hub size {size}")
        digest = _sha256_of(path)
        if hub_sha is not None and digest != hub_sha.lower():
            raise ModelIntegrityError(f"{filename}: SHA-256 does not match the hash the Hub records")
        pins.append(FilePin(filename=filename, sha256=digest))
    return tuple(pins)


def write_pins(path: Path, pins: Sequence[CandidatePin]) -> None:
    """Merge the pins into the pins file by candidate name, keeping every other candidate."""
    path = Path(path)
    merged: dict[str, dict] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{path.name}: schema_version must be {SCHEMA_VERSION}")
        merged = {entry["name"]: entry for entry in existing["candidates"]}
    for pin in pins:
        merged[pin.name] = {
            "name": pin.name,
            "repo_id": pin.repo_id,
            "revision": pin.revision,
            "license": pin.license,
            "role": pin.role,
            "files": [{"filename": item.filename, "sha256": item.sha256} for item in pin.files],
        }
    data = {"schema_version": SCHEMA_VERSION, "candidates": [merged[name] for name in sorted(merged)]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _default_hf_home() -> Path:
    cache_root = Path("E:/cache")  # the doctor's cache root (scripts/doctor.py)
    return cache_root / "hf" if cache_root.is_dir() else PROJECT_ROOT / "models" / ".hf-home"


def _ensure_online() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"  # before huggingface_hub is imported in this process
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HOME", str(_default_hf_home()))


def _hub_api(repo_id: str, revision: str):
    _ensure_online()
    from huggingface_hub import HfApi

    return HfApi().model_info(repo_id, revision=revision, files_metadata=True, token=False)


def _hub_downloader(repo_id: str, revision: str, local_dir: Path) -> None:
    _ensure_online()
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(local_dir), token=False)


def main(
    argv: Sequence[str] | None = None,
    api: Callable | None = None,
    downloader: Callable | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", type=int, choices=sorted(STAGES))
    group.add_argument("--models", help="comma-separated candidate names")
    parser.add_argument("--yes", action="store_true", help="download (without it nothing is contacted)")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--pins", type=Path, default=PINS_PATH)
    args = parser.parse_args(argv)

    names = STAGES[args.stage] if args.stage else tuple(n.strip() for n in args.models.split(",") if n.strip())
    unknown = [name for name in names if name not in CANDIDATES]
    if unknown:
        print(f"refused: unknown candidate(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    for name in names:
        entry = CANDIDATES[name]
        print(f"{name}: {entry['repo_id']} @ {entry['revision']}  {entry['size_bytes']} bytes -> {args.models_dir / name}")
    print(f"total {sum(CANDIDATES[name]['size_bytes'] for name in names)} bytes")
    if not args.yes:
        print("dry run: nothing downloaded; add --yes to download")
        return 0

    api = api or _hub_api
    downloader = downloader or _hub_downloader
    for name in names:
        entry = CANDIDATES[name]
        local_dir = args.models_dir / name
        try:
            entries = plan_files(api(entry["repo_id"], entry["revision"]))
            listed = sum(size for _, size, _ in entries)
            if listed != entry["size_bytes"]:
                raise ModelIntegrityError(f"the Hub lists {listed} bytes, the pin expects {entry['size_bytes']}")
            downloader(entry["repo_id"], entry["revision"], local_dir)
            files = verify_download(local_dir, entries)
            pin = CandidatePin(
                name=name,
                repo_id=entry["repo_id"],
                revision=entry["revision"],
                license=entry["license"],
                role=entry["role"],
                files=files,
            )
            model_type = check_model_dir(local_dir)
        except Exception as exc:  # reported by type and message; nothing is written for a failed model
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        write_pins(args.pins, [pin])
        print(f"ok {name}: {len(files)} files, {listed} bytes, model_type {model_type}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
