import os
import sys
import time

import pytest

from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.paths import resolve_input
from ledgerlens.ingest.runner import run_isolated


def test_outside_root_is_rejected(tmp_path):
    root = tmp_path / "in"
    root.mkdir()
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF-")
    with pytest.raises(IngestError) as e:
        resolve_input(root / ".." / "secret.pdf", root)
    assert e.value.code is IngestCode.PATH_REJECTED


def test_directory_is_rejected(tmp_path):
    with pytest.raises(IngestError):
        resolve_input(tmp_path, tmp_path)


def test_symlink_is_rejected_when_the_os_allows_it(tmp_path):
    target = tmp_path / "a.pdf"
    target.write_bytes(b"%PDF-")
    link = tmp_path / "link.pdf"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlink creation is not permitted on this account")
    with pytest.raises(IngestError) as e:
        resolve_input(link, tmp_path)
    assert e.value.code is IngestCode.PATH_REJECTED


def test_timeout_kills_the_child(tmp_path):
    job = tmp_path / "job.json"
    job.write_text("{}")
    start = time.monotonic()
    with pytest.raises(IngestError) as e:
        run_isolated(job, timeout_s=0.5, argv=[sys.executable, "-c", "import time; time.sleep(10)"])
    assert e.value.code is IngestCode.TIMEOUT and time.monotonic() - start < 5


def test_stdout_cap_and_exit_status(tmp_path):
    job = tmp_path / "job.json"
    job.write_text("{}")
    with pytest.raises(IngestError) as big:
        run_isolated(job, argv=[sys.executable, "-c", "import sys; sys.stdout.write('x' * 5000000)"])
    assert big.value.code is IngestCode.PARSE_FAILED
    with pytest.raises(IngestError) as exited:
        run_isolated(job, argv=[sys.executable, "-c", "import sys; sys.exit(3)"])
    assert exited.value.code is IngestCode.PARSE_FAILED and "3" in exited.value.detail


def test_returns_parsed_json(tmp_path):
    job = tmp_path / "job.json"
    job.write_text("{}")
    assert run_isolated(job, argv=[sys.executable, "-c", "print('{\"ok\": true}')"]) == {"ok": True}


def test_worker_controlled_code_is_surfaced(tmp_path):
    job = tmp_path / "job.json"
    job.write_text("{}")
    program = "import sys, json; print(json.dumps({'ok': False, 'code': 'TOO_LARGE'})); sys.exit(2)"
    with pytest.raises(IngestError) as e:
        run_isolated(job, argv=[sys.executable, "-c", program])
    assert e.value.code is IngestCode.TOO_LARGE
