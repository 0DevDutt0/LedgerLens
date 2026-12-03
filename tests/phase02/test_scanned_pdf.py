import re

from helpers import MODEL_DIR, make_scanned_pdf
from ledgerlens.domain.values import FieldState
from ledgerlens.ocr.engine import LineOcr
from ledgerlens.pipeline import process_document


def _identifier(value: str) -> str:
    # Local comparison form (alphanumerics, lower case), as in test_pipeline.py.
    return re.sub(r"[^a-z0-9]", "", value.lower())


def test_scanned_pdf_without_a_text_layer_is_read_only_by_the_ocr_route(tmp_path):
    scanned = make_scanned_pdf(tmp_path)
    native = process_document(scanned, tmp_path, tmp_path / "work-native", "native")
    assert native.kind == "unknown"
    assert native.lines == () and native.header.total.state is FieldState.NULL
    ocr = process_document(scanned, tmp_path, tmp_path / "work-ocr", "ocr", ocr=LineOcr(MODEL_DIR))
    assert ocr.route == "ocr"
    assert ocr.kind == "invoice"
    assert _identifier(ocr.header.document_number.normalized) == "inv100234"
