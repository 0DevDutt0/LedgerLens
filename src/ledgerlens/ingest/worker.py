"""Child-process entry point for ingestion (phase 02, decisions D4 to D6).

The runner starts this module as `python -I -c BOOTSTRAP <job.json> <src_dir>`. The job file
names the copied original, its job directory and the render DPI. The worker checks the size and
content, rasterises the pages, and writes one JSON object to stdout:

- success: {"ok": true, "kind": ..., "pages": [{"index", "width_px", "height_px", "png"}]}, exit 0
- controlled failure: {"ok": false, "code": "<IngestCode>"}, exit 2

The worker never writes file bytes, paths or tracebacks to the output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import DPI
from ledgerlens.ingest.render import load_image, render_pdf
from ledgerlens.ingest.signature import check_size, detect_kind


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload))
    sys.stdout.flush()


def main(job_file: Path) -> int:
    try:
        job = json.loads(Path(job_file).read_text(encoding="utf-8"))
        source = Path(job["source"])
        job_dir = Path(job["job_dir"])
        if int(job.get("dpi", DPI)) != DPI:
            raise IngestError(IngestCode.PARSE_FAILED, "render DPI must match the contract")
        check_size(source.stat().st_size)
        data_head = source.read_bytes()[:1024]
        kind = detect_kind(data_head)
        if kind == "pdf":
            pages = render_pdf(source, DPI, job_dir)
        else:
            pages = load_image(source, job_dir)
    except IngestError as error:
        _emit({"ok": False, "code": error.code.value})
        return 2
    except Exception:
        _emit({"ok": False, "code": IngestCode.PARSE_FAILED.value})
        return 2
    _emit(
        {
            "ok": True,
            "kind": kind,
            "pages": [
                {"index": page.index, "width_px": page.width_px, "height_px": page.height_px, "png": str(page.png)}
                for page in pages
            ],
        }
    )
    return 0
