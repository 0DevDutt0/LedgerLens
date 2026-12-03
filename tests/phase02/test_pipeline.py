import re
from decimal import Decimal

from helpers import MODEL_DIR, make_invoice_pdf, make_invoice_png, make_text_pdf
from ledgerlens.domain.values import FieldState
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ocr.engine import LineOcr
from ledgerlens.pipeline import process_document


def _identifier(value: str) -> str:
    # Local comparison form (alphanumerics, lower case). Task 13 provides norm_identifier.
    return re.sub(r"[^a-z0-9]", "", value.lower())


def test_native_route_extracts_a_generated_invoice(tmp_path):
    doc = process_document(make_invoice_pdf(tmp_path), tmp_path, tmp_path / "work", "native")
    assert doc.kind == "invoice"
    assert doc.header.document_number.normalized == "INV-100234"
    assert doc.header.total.normalized.amount == Decimal("1250.00")


def test_blank_pdf_is_unknown_with_null_fields(tmp_path):
    doc = process_document(make_text_pdf(tmp_path, []), tmp_path, tmp_path / "work", "native")
    assert doc.kind == "unknown"
    assert doc.header.total.state is FieldState.NULL and doc.lines == ()


def test_ocr_route_reads_the_invoice_number(tmp_path):
    doc = process_document(make_invoice_png(tmp_path), tmp_path, tmp_path / "work", "ocr", ocr=LineOcr(MODEL_DIR))
    assert _identifier(doc.header.document_number.normalized) == "inv100234"


def test_native_route_refuses_an_image(tmp_path):
    png = make_invoice_png(tmp_path)
    try:
        process_document(png, tmp_path, tmp_path / "work", "native")
    except IngestError as error:
        assert error.code is IngestCode.UNSUPPORTED_TYPE
    else:
        raise AssertionError("native route accepted an image")


def test_ocr_route_deskews_a_rotated_page_and_records_it(tmp_path):
    from PIL import Image

    png = make_invoice_png(tmp_path)
    rotated = tmp_path / "rotated.png"
    Image.open(png).convert("RGB").rotate(2.0, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255)).save(rotated)
    doc = process_document(rotated, tmp_path, tmp_path / "work", "ocr", ocr=LineOcr(MODEL_DIR))
    assert any(transform.kind == "rotate_deg" for transform in doc.provenance.transform_chain)
    assert _identifier(doc.header.document_number.normalized) == "inv100234"
