import pytest
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import MAX_FILE_BYTES
from ledgerlens.ingest.signature import check_size, detect_kind

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff" + b"\x00" * 16
PDF = b"%PDF-1.7\n" + b"\x00" * 16


def test_kind_comes_from_content():
    assert detect_kind(PNG) == "png"
    assert detect_kind(JPEG) == "jpeg"
    assert detect_kind(PDF) == "pdf"


def test_empty_and_unknown_are_rejected():
    with pytest.raises(IngestError) as empty:
        detect_kind(b"")
    assert empty.value.code is IngestCode.EMPTY_FILE
    with pytest.raises(IngestError) as unknown:
        detect_kind(b"MZ\x90\x00")
    assert unknown.value.code is IngestCode.UNSUPPORTED_TYPE


def test_size_limit_is_exact():
    assert MAX_FILE_BYTES == 20 * 1024 * 1024
    check_size(MAX_FILE_BYTES)
    with pytest.raises(IngestError) as too_big:
        check_size(MAX_FILE_BYTES + 1)
    assert too_big.value.code is IngestCode.TOO_LARGE
