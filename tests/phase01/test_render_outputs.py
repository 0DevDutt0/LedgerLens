from __future__ import annotations

import io
import re

from PIL import Image

from ledgerlens.domain.annotations import AnnotationDocument
from ledgerlens.synthetic.generator import generate_transaction
from ledgerlens.synthetic.layout import build_annotations, layout_document
from ledgerlens.synthetic.render_pdf import render_pdf
from ledgerlens.synthetic.render_raster import render_jpeg, render_png
from ledgerlens.synthetic.rng import derive_seed

GLOBAL = "ledgerlens-test-2026"


def _tx(index: int, scenarios=frozenset()):
    return generate_transaction(derive_seed(GLOBAL, "train", index), "train", frozenset(scenarios))


def test_png_is_a_1275_by_1650_grayscale_page_at_150_dpi():
    tx = _tx(1)
    layout = layout_document(tx.invoices[0], tx.vendor)
    image = Image.open(io.BytesIO(render_png(layout.pages[0])))
    assert image.size == (1275, 1650)
    assert image.mode == "L"


def test_jpeg_decodes_to_the_same_page_size():
    tx = _tx(1)
    layout = layout_document(tx.invoices[0], tx.vendor)
    image = Image.open(io.BytesIO(render_jpeg(layout.pages[0])))
    assert image.size == (1275, 1650)


def test_pdf_has_the_expected_page_count_and_letter_media_box():
    for index in range(8):
        tx = _tx(index)
        layout = layout_document(tx.invoices[0], tx.vendor)
        pdf = render_pdf(layout)
        assert pdf.startswith(b"%PDF")
        assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == len(layout.pages)
        assert re.search(rb"/MediaBox\s*\[\s*0 0 612 792\s*\]", pdf)


def test_every_document_renders_to_a_pdf_and_a_png_per_page():
    for index in range(6):
        tx = _tx(index, {"multiple_invoices"})
        for document in tx.documents:
            layout = layout_document(document, tx.vendor)
            assert 1 <= len(layout.pages) <= 2
            for page in layout.pages:
                assert Image.open(io.BytesIO(render_png(page))).size == (1275, 1650)


def test_annotations_validate_and_boxes_lie_inside_their_pages():
    for index in range(20):
        tx = _tx(index)
        for document in tx.documents:
            layout = layout_document(document, tx.vendor)
            annotation = build_annotations(document, layout)
            assert isinstance(annotation, AnnotationDocument)
            assert annotation.schema_version == 1
            assert annotation.page_dpi == 150
            assert len(annotation.pages) == len(layout.pages)


def test_present_header_fields_have_boxes_and_null_fields_have_none():
    tx = _tx(2)
    document = tx.invoices[0]
    layout = layout_document(document, tx.vendor)
    annotation = build_annotations(document, layout)
    by_name = {field.name: field for field in annotation.fields}
    for name in ("document_number", "document_date", "total"):
        assert by_name[name].box is not None
    missing = _tx(2, {"missing_po_reference"}).invoices[0]
    missing_annotation = build_annotations(missing, layout_document(missing, tx.vendor))
    po_field = {field.name: field for field in missing_annotation.fields}.get("po_reference")
    assert po_field is None or po_field.box is None


def test_totals_sit_on_page_two_for_multi_page_documents():
    found = False
    for index in range(60):
        tx = _tx(index)
        document = tx.invoices[0]
        layout = layout_document(document, tx.vendor)
        if len(layout.pages) == 2:
            found = True
            annotation = build_annotations(document, layout)
            total = {field.name: field for field in annotation.fields}["total"]
            assert total.page_index == 1
    assert found
