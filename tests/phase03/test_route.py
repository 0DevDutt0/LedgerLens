import hashlib
import os
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from ledgerlens.domain.documents import Header
from ledgerlens.domain.values import FieldState, Money
from ledgerlens.extract.schema import ExtractedDocument, Provenance
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import MAX_FILE_BYTES
from ledgerlens.vlm.parse import ParseCode
from ledgerlens.vlm.prompts import INSTRUCTION, retry_instruction
from ledgerlens.vlm.route import extract_document, prepare_pages
from ledgerlens.vlm.runtime import VlmUnavailable
from p3_helpers import FakeRuntime, make_invoice_png, make_pdf, make_png, png_header_only

VALID = '{"document_type": "invoice", "document_number": "INV-100234", "total": "1,250.00 USD"}'


def _run(tmp_path, replies, path=None):
    runtime = FakeRuntime(replies)
    path = path or make_invoice_png(tmp_path)
    return runtime, extract_document(path, tmp_path, tmp_path / "work", runtime)


def test_route_value_vlm_is_accepted():
    document = ExtractedDocument(
        document_sha256="0" * 64,
        route="vlm",
        kind="unknown",
        header=Header(),
        lines=(),
        provenance=Provenance(engine_revision=None, dpi=150, created_at=datetime.now(timezone.utc)),
    )
    assert document.route == "vlm"


def test_prepare_pages_returns_the_hash_of_the_original_and_rgb_pages(tmp_path):
    path = make_invoice_png(tmp_path)
    sha, pages = prepare_pages(path, tmp_path, tmp_path / "work")
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(pages) == 1 and pages[0].mode == "RGB"
    width, height = pages[0].size  # A4 at 150 dpi, give or take one pixel of rounding
    assert abs(width - 1240) <= 1 and abs(height - 1754) <= 1


def test_valid_first_reply_gives_ok_with_one_attempt(tmp_path):
    path = make_invoice_png(tmp_path)
    runtime, result = _run(tmp_path, [VALID], path)
    assert (result.status, result.attempts, result.first_attempt_valid, result.failure_code) == ("ok", 1, True, None)
    document = result.document
    assert document.route == "vlm" and document.kind == "invoice"
    assert document.header.document_number.normalized == "INV-100234"
    assert document.header.total.normalized == Money(amount=Decimal("1250.00"), currency="USD", exponent=2)
    assert document.provenance.engine_revision == "fake/model@00000000" and document.provenance.dpi == 150
    assert document.document_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result.raw_texts == (VALID,) and len(result.generations) == 1 and len(runtime.calls) == 1
    target = runtime.calls[0][-1]["content"]
    assert target[-1]["text"] == INSTRUCTION and len(target) == 2  # one page image, then the instruction only


def test_invalid_then_valid_uses_exactly_one_retry(tmp_path):
    runtime, result = _run(tmp_path, ["not json", VALID])
    assert (result.status, result.attempts, result.first_attempt_valid) == ("ok", 2, False)
    assert len(runtime.calls) == 2
    assert runtime.calls[1][-1]["content"][-1]["text"] == retry_instruction(ParseCode.NOT_JSON)
    assert result.raw_texts == ("not json", VALID)


def test_two_invalid_replies_give_invalid_with_no_third_call(tmp_path):
    runtime, result = _run(tmp_path, ["not json", "still not json", VALID])
    assert len(runtime.calls) == 2
    assert (result.status, result.attempts, result.failure_code, result.document) == ("invalid", 2, "not_json", None)
    assert result.first_attempt_valid is False and len(result.raw_texts) == 2


def test_truncated_reply_is_retried(tmp_path):
    runtime, result = _run(tmp_path, [('{"total": null}', True), VALID])
    assert (result.status, result.attempts) == ("ok", 2)
    assert runtime.calls[1][-1]["content"][-1]["text"] == retry_instruction(ParseCode.TRUNCATED)


def test_unavailable_runtime_is_not_retried(tmp_path):
    runtime, result = _run(tmp_path, [VlmUnavailable("cuda_oom", "CUDA out of memory"), VALID])
    assert (result.status, result.attempts, result.failure_code, result.document) == ("unavailable", 1, "cuda_oom", None)
    assert len(runtime.calls) == 1


def test_unavailable_after_a_first_invalid_reply_keeps_the_history(tmp_path):
    runtime, result = _run(tmp_path, ["not json", VlmUnavailable("input_too_large", "x")])
    assert (result.status, result.attempts, result.failure_code, result.first_attempt_valid) == ("unavailable", 2, "input_too_large", False)
    assert result.raw_texts == ("not json",)


def test_pages_reach_the_runtime_as_rgb_images_in_order(tmp_path):
    path = tmp_path / "two.pdf"
    path.write_bytes(make_pdf(pages=2))
    runtime, result = _run(tmp_path, [VALID], path)
    images = [item["image"] for item in runtime.calls[0][-1]["content"] if item["type"] == "image"]
    assert len(images) == 2 and all(image.mode == "RGB" for image in images)
    assert images[0].tobytes() != images[1].tobytes()  # page 1 and page 2 differ, so the order is the document's


def _bad_signature(tmp_path):
    path = tmp_path / "x.pdf"
    path.write_bytes(b"this is plainly not a pdf at all")
    return path, IngestCode.UNSUPPORTED_TYPE


def _nine_pages(tmp_path):
    path = tmp_path / "nine.pdf"
    path.write_bytes(make_pdf(pages=9))
    return path, IngestCode.TOO_MANY_PAGES


def _pixel_bomb(tmp_path):
    path = tmp_path / "bomb.png"
    path.write_bytes(png_header_only(30000, 30000))
    return path, IngestCode.TOO_MANY_PIXELS


def _oversize(tmp_path):
    path = tmp_path / "big.pdf"
    with path.open("wb") as handle:
        handle.write(b"%PDF-")
        handle.truncate(MAX_FILE_BYTES + 1)
    return path, IngestCode.TOO_LARGE


def _outside_root(tmp_path):
    root = tmp_path / "in"
    root.mkdir()
    (tmp_path / "secret.pdf").write_bytes(b"%PDF-")
    return root / ".." / "secret.pdf", IngestCode.PATH_REJECTED


def _symlink(tmp_path):
    target = tmp_path / "a.pdf"
    target.write_bytes(b"%PDF-")
    link = tmp_path / "link.pdf"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlink creation is not permitted on this account")
    return link, IngestCode.PATH_REJECTED


@pytest.mark.parametrize("case", [_bad_signature, _nine_pages, _pixel_bomb, _oversize, _outside_root, _symlink])
def test_hostile_inputs_are_rejected_before_any_model_call(tmp_path, case):
    path, code = case(tmp_path)
    root = tmp_path / "in" if case is _outside_root else tmp_path
    runtime = FakeRuntime([VALID])
    with pytest.raises(IngestError) as info:
        extract_document(path, root, tmp_path / "work", runtime)
    assert info.value.code is code
    assert runtime.calls == []


def test_a_blank_page_still_goes_through_the_model_not_around_it(tmp_path):
    path = tmp_path / "blank.png"
    path.write_bytes(make_png(600, 800))
    runtime, result = _run(tmp_path, ['{"document_type": "other"}'], path)
    assert result.status == "ok" and result.document.kind == "unknown"
    assert result.document.header.total.state is FieldState.NULL


def test_prepare_pages_accepts_a_relative_work_dir(tmp_path, monkeypatch):
    # The isolated worker runs as a child process and reads the paths in the job file, so they must be absolute.
    from pathlib import Path

    path = make_invoice_png(tmp_path)
    monkeypatch.chdir(tmp_path)
    sha, pages = prepare_pages(path, tmp_path, Path("relative-work"))
    assert len(pages) == 1 and pages[0].mode == "RGB"
    assert (tmp_path / "relative-work" / "original.bin").exists()
