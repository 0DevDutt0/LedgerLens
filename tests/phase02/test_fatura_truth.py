import datetime
import importlib.util
import pathlib
from decimal import Decimal

from ledgerlens.domain.values import FieldState, Money

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("run_baseline", ROOT / "scripts" / "run_baseline.py")
run_baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_baseline)


def test_printed_label_is_not_part_of_the_ground_truth_value():
    value = run_baseline._fatura_value("document_number", "INVOICE # INV/30-14/832")
    assert value.state is FieldState.PRESENT and value.normalized == "INV/30-14/832"


def test_printed_month_name_dates_are_read_for_ground_truth():
    value = run_baseline._fatura_value("document_date", "Date: 03-Jan-1994")
    assert value.state is FieldState.PRESENT and value.normalized == datetime.date(1994, 1, 3)


def test_printed_money_keeps_its_currency_code_after_the_label():
    value = run_baseline._fatura_value("total", "TOTAL : 441.14 EUR")
    assert value.state is FieldState.PRESENT
    assert value.normalized == Money(amount=Decimal("441.14"), currency="EUR", exponent=2)


def test_printed_invoice_number_label_without_a_separator_is_removed():
    value = run_baseline._fatura_value("document_number", "Invoice number INV07820771")
    assert value.state is FieldState.PRESENT and value.normalized == "INV07820771"


def test_printed_invoice_id_label_without_a_separator_is_removed():
    value = run_baseline._fatura_value("document_number", "INVOICE ID INV/30-53/825")
    assert value.state is FieldState.PRESENT and value.normalized == "INV/30-53/825"


def test_printed_dollar_sign_is_not_assumed_to_be_a_currency():
    # Ruling R21 applied to ground truth: a bare "$" does not determine the currency, so the total is unknown.
    value = run_baseline._fatura_value("total", "TOTAL : 999.99 $")
    assert value.state is FieldState.UNKNOWN
