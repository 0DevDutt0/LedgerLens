from ledgerlens.classify.rules import classify


def test_invoice_text_is_labelled():
    assert classify("INVOICE\nInvoice No 77\nAmount due 10.00").label == "invoice"


def test_purchase_order_text_is_labelled():
    assert classify("PURCHASE ORDER\nPO Number 9\nShip to: Depot").label == "po"


def test_goods_receipt_text_is_labelled():
    assert classify("GOODS RECEIPT\nGR No 4\nReceived by: J").label == "gr"


def test_one_keyword_abstains():
    assert classify("Invoice").label == "unknown"


def test_tie_abstains():
    assert classify("Invoice No 1. Purchase order PO No 2.").label == "unknown"


def test_blank_text_abstains_with_zero_scores():
    result = classify("   ")
    assert result.label == "unknown" and set(result.scores.values()) == {0}
