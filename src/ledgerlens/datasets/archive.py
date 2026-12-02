"""Safe archive extraction for third-party datasets (CONTRACTS C6).

Rejects absolute paths, drive letters and parent-directory parts; caps the total uncompressed size
and the file count; and refuses members whose compression ratio suggests a zip bomb.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path, PurePosixPath

MAX_TOTAL_BYTES = 3 * 1024**3
# FATURA2.zip has 50,012 members (50,004 files and 8 directories), checked on 2026-12-03.
# The cap was 50,000 before that check; it is now 100,000, which keeps a margin without losing the guard.
MAX_FILES = 100_000
MAX_RATIO = 200


def safe_members(archive: zipfile.ZipFile, max_files: int = MAX_FILES) -> list[zipfile.ZipInfo]:
    infos = archive.infolist()
    if len(infos) > max_files:
        raise ValueError(f"archive has {len(infos)} members; the limit is {max_files}")
    total = sum(info.file_size for info in infos)
    if total > MAX_TOTAL_BYTES:
        raise ValueError(f"uncompressed size {total} exceeds the limit {MAX_TOTAL_BYTES}")
    for info in infos:
        name = info.filename
        posix = PurePosixPath(name.replace("\\", "/"))
        if posix.is_absolute() or ":" in name or ".." in posix.parts:
            raise ValueError(f"unsafe member name {name!r}")
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            raise ValueError(f"member {name!r} has a compression ratio above {MAX_RATIO}; refusing as a possible bomb")
    return infos


def extract_safely(archive_path: Path, destination: Path) -> int:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in safe_members(archive):
            target = (destination / info.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"member {info.filename!r} escapes the destination")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            written += 1
    return written
