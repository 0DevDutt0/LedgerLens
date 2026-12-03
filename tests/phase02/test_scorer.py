from datetime import date
from decimal import Decimal

import pytest

from ledgerlens.domain.documents import Header, LineItem
from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.domain.values import FieldState, FieldValue, Money
from ledgerlens.eval.localisation import iou
from ledgerlens.eval.normalize import norm_identifier, norm_text
from ledgerlens.eval.scorer import score_header, score_lines, summarise
from ledgerlens.extract.schema import ExtractedLine


def _pres(value):
    return FieldValue(state=FieldState.PRESENT, raw=str(value), normalized=value)


def _money(amount):
    return Money(amount=Decimal(amount), currency="USD", exponent=2)


def _gt_line(line_id, description, total):
    return LineItem(
        line_id=line_id, po_line_id=line_id, sku="SKU-1", description=description,
        quantity=Decimal("1"), unit="EA", unit_price=_money(total), line_total=_money(total),
        tax_amount=_money("0.00"),
    )


def _pred_line(line_ref, description, total):
    return ExtractedLine(
        line_ref=line_ref,
        sku=_pres("SKU-1"),
        description=_pres(description),
        quantity=FieldValue(state=FieldState.PRESENT, raw="1", normalized="1"),
        unit=_pres("EA"),
        unit_price=_pres(_money(total)),
        line_total=_pres(_money(total)),
        tax_amount=_pres(_money("0.00")),
    )


def test_hand_calculated_header_counts():
    usd_100 = Money(amount=Decimal("100.00"), currency="USD", exponent=2)
    gt = Header(document_number=_pres("INV-1"), total=_pres(usd_100), due_date=_pres(date(2026, 1, 2)))
    pred = Header(document_number=_pres("inv 1"), total=_pres(usd_100), currency=_pres("USD"))
    outcomes = score_header(pred, gt)
    assert outcomes["document_number"] == "correct" and outcomes["total"] == "correct"
    assert outcomes["due_date"] == "missing" and outcomes["currency"] == "extra"
    micro = summarise([outcomes])["micro"]
    assert micro["precision"] == pytest.approx(2 / 3) and micro["recall"] == pytest.approx(2 / 3)


def test_iou_of_half_overlap():
    assert iou(BoundingBox(x0=0, y0=0, x1=10, y1=10), BoundingBox(x0=5, y0=0, x1=15, y1=10)) == pytest.approx(1 / 3)


def test_lines_align_regardless_of_order():
    gt_two_lines = [_gt_line("L001", "Widget", "20.00"), _gt_line("L002", "Gadget", "5.00")]
    pred_swapped = [_pred_line("L001", "Gadget", "5.00"), _pred_line("L002", "Widget", "20.00")]
    result = score_lines(pred_swapped, gt_two_lines)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0) and result["field_accuracy"] == 1.0


def test_low_similarity_is_not_matched():
    result = score_lines([_pred_line("L001", "Zzz", "1.00")], [_gt_line("L001", "Widget", "20.00")])
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 1)


def test_identifier_and_text_normalisation():
    assert norm_identifier("inv-1") == norm_identifier("INV 1") == "inv1"
    assert norm_text("  Acme   Ltd ") == "acme ltd"
