"""Run the ingestion worker in a child Python process with a timeout and an output cap (phase 02, D5-D6).

Boundary, stated plainly: this is process-level separation, not an operating-system sandbox. The
child starts with `python -I`, a minimal environment and its working directory set to the job
directory, and it is killed when the timeout expires. The child can still read any file the
account can read. The output cap is checked after capture, so the timeout bounds run time and the
cap bounds what is parsed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import DOCUMENT_TIMEOUT_S, MAX_WORKER_STDOUT_BYTES

BOOTSTRAP = (
    "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[2]); "
    "from ledgerlens.ingest.worker import main; raise SystemExit(main(Path(sys.argv[1])))"
)
ENV_KEYS = ("SYSTEMROOT", "TEMP", "TMP", "PATH")


def _minimal_env() -> dict[str, str]:
    return {key: os.environ[key] for key in ENV_KEYS if key in os.environ}


def _worker_code(stdout: bytes) -> IngestCode | None:
    """The controlled error code the worker printed before exiting non-zero, if there is one."""
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("ok") is not False:
        return None
    try:
        return IngestCode(payload.get("code"))
    except ValueError:
        return None


def run_isolated(
    job_file: Path,
    *,
    timeout_s: float = DOCUMENT_TIMEOUT_S,
    argv: list[str] | None = None,
    src_dir: Path | None = None,
) -> dict:
    """Run one job in a child process and return its JSON object, or raise IngestError."""
    job_file = Path(job_file)
    if argv is None:
        if src_dir is None:
            src_dir = Path(__file__).resolve().parents[2]
        argv = [sys.executable, "-I", "-c", BOOTSTRAP, str(job_file), str(src_dir)]
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            timeout=timeout_s,
            cwd=job_file.parent,
            env=_minimal_env(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise IngestError(IngestCode.TIMEOUT, "document processing exceeded the time limit") from None
    if completed.returncode != 0:
        worker_code = _worker_code(completed.stdout)
        if worker_code is not None:
            raise IngestError(worker_code, "the worker rejected the input")
        raise IngestError(IngestCode.PARSE_FAILED, f"worker exited with status {completed.returncode}")
    if len(completed.stdout) > MAX_WORKER_STDOUT_BYTES:
        raise IngestError(IngestCode.PARSE_FAILED, "worker output exceeds the size cap")
    try:
        payload = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise IngestError(IngestCode.PARSE_FAILED, "worker output is not JSON") from None
    if not isinstance(payload, dict):
        raise IngestError(IngestCode.PARSE_FAILED, "worker output is not a JSON object")
    return payload
