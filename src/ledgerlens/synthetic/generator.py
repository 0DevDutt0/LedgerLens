"""Deterministic generator of linked synthetic documents: a purchase order, goods receipts and invoices.

Every base value comes from one random stream, drawn in a fixed order before any scenario is applied.
Scenario changes then draw nothing, so a clean twin (same seed, no labels) differs only where the
label says it should. Names are fictional. Money is Decimal, quantized to cents (exponent 2).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from ledgerlens.domain.documents import SCENARIO_LABELS, GroundTruthDocument, GroupKeys, Header, LineItem
from ledgerlens.domain.values import FieldState, FieldValue, Money
from ledgerlens.synthetic.vendors import Vendor, make_vendor

CENT = Decimal("0.01")
HUNDRED = Decimal("100")
ZERO = Decimal("0.00")
CURRENCIES = ("USD", "EUR", "GBP")
SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£"}
TAX_RATES = ("0", "5", "7", "10", "20")
UNITS = ("EA", "BOX", "KG", "PK")
SKU_PREFIXES = ("VLV", "BRK", "CBL", "PMP", "SNS", "FLT")
NOUNS = (
    "Gasket set", "Pressure sensor", "Hose coupling", "Filter cartridge",
    "Relay module", "Bearing kit", "Control valve", "Seal ring",
)  # fmt: skip
QUALIFIERS = ("steel 3/8in", "PTFE 50mm", "industrial", "compact", "IP67", "heavy duty", "std 12V")
DOCUMENT_TITLES = {"po": "PURCHASE ORDER", "gr": "GOODS RECEIPT", "invoice": "INVOICE"}
CREDIT_NOTE_TITLE = "CREDIT NOTE"
INVOICE_MUTATIONS = (
    "overbilling",
    "price_mismatch",
    "total_error",
    "tax_error",
    "missing_po_reference",
    "currency_mismatch",
    "ambiguous_currency",
    "unsupported_credit_note",
)
ABSENT = FieldValue(state=FieldState.NULL)


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    vendor: Vendor
    currency: str
    scenarios: frozenset[str]
    po: GroundTruthDocument
    grs: tuple[GroundTruthDocument, ...]
    invoices: tuple[GroundTruthDocument, ...]

    @property
    def documents(self) -> tuple[GroundTruthDocument, ...]:
        return (self.po, *self.grs, *self.invoices)


def _draw(rng: random.Random) -> dict:
    vendor = make_vendor(rng)
    currency = CURRENCIES[rng.randrange(len(CURRENCIES))]
    sequence = rng.randint(100000, 999999)
    base_day = rng.randrange(240)
    multi_page = rng.random() < 0.25
    receive_percent = rng.randint(50, 80)
    lines = []
    for _ in range(rng.randint(2, 4)):
        sku = f"{SKU_PREFIXES[rng.randrange(len(SKU_PREFIXES))]}-{rng.randint(100, 999)}"
        description = f"{NOUNS[rng.randrange(len(NOUNS))]} {QUALIFIERS[rng.randrange(len(QUALIFIERS))]}"
        lines.append(
            {
                "sku": sku,
                "description": description,
                "quantity": rng.randint(2, 40),
                "unit": UNITS[rng.randrange(len(UNITS))],
                "unit_price_cents": rng.randint(150, 99999),
                "tax_rate": TAX_RATES[rng.randrange(len(TAX_RATES))],
            }
        )
    return {
        "vendor": vendor,
        "currency": currency,
        "sequence": sequence,
        "base_day": base_day,
        "multi_page": multi_page,
        "receive_percent": receive_percent,
        "lines": lines,
    }


def _money(amount: Decimal, currency: str) -> Money:
    return Money(amount=amount, currency=currency, exponent=2)


def _priced_line(index: int, spec: dict, quantity: int, cents: int, currency: str) -> LineItem:
    line_id = f"L{index:03d}"
    unit_price = (Decimal(cents) / HUNDRED).quantize(CENT)
    rate = Decimal(spec["tax_rate"])
    line_total = (Decimal(quantity) * unit_price).quantize(CENT, rounding=ROUND_HALF_UP)
    tax = (line_total * rate / HUNDRED).quantize(CENT, rounding=ROUND_HALF_UP)
    return LineItem(
        line_id=line_id,
        po_line_id=line_id,
        sku=spec["sku"],
        description=spec["description"],
        quantity=Decimal(quantity),
        unit=spec["unit"],
        unit_price=_money(unit_price, currency),
        tax_rate_percent=rate,
        line_total=_money(line_total, currency),
        tax_amount=_money(tax, currency),
    )


def _receipt_line(index: int, spec: dict, quantity: int) -> LineItem:
    line_id = f"L{index:03d}"
    return LineItem(
        line_id=line_id,
        po_line_id=line_id,
        sku=spec["sku"],
        description=spec["description"],
        quantity=Decimal(quantity),
        unit=spec["unit"],
    )


def _totals(lines: tuple[LineItem, ...]) -> tuple[Decimal, Decimal, Decimal]:
    subtotal = sum((line.line_total.amount for line in lines), ZERO)
    tax = sum((line.tax_amount.amount for line in lines), ZERO)
    return subtotal, tax, subtotal + tax


def _text(value: str) -> FieldValue:
    return FieldValue(state=FieldState.PRESENT, normalized=value)


def _date_value(value: date) -> FieldValue:
    return FieldValue(state=FieldState.PRESENT, normalized=value)


def _money_value(amount: Decimal, currency: str) -> FieldValue:
    return FieldValue(state=FieldState.PRESENT, normalized=_money(amount, currency))


def _header(
    vendor: Vendor,
    *,
    currency_field: FieldValue,
    currency_code: str | None,
    document_number: str,
    document_date: date,
    due_date: date | None,
    po_reference: str | None,
    subtotal: Decimal | None,
    tax_total: Decimal | None,
    total: Decimal | None,
) -> Header:
    def money(amount: Decimal | None) -> FieldValue:
        if amount is None:
            return ABSENT
        return _money_value(amount, currency_code or "USD")

    return Header(
        supplier_name=_text(vendor.name),
        supplier_tax_id=_text(vendor.tax_id),
        document_number=_text(document_number),
        document_date=_date_value(document_date),
        due_date=_date_value(due_date) if due_date else ABSENT,
        po_reference=_text(po_reference) if po_reference else ABSENT,
        currency=currency_field,
        subtotal=money(subtotal),
        tax_total=money(tax_total),
        total=money(total),
    )


def _ordered(labels: set[str]) -> tuple[str, ...]:
    return tuple(label for label in SCENARIO_LABELS if label in labels)


def _received(quantity: int, partial: bool, receive_percent: int) -> int:
    if not partial:
        return quantity
    return min(quantity, max(2, quantity * receive_percent // 100))


def generate_transaction(seed: int, split: str, scenarios: frozenset[str]) -> Transaction:
    unknown = sorted(set(scenarios) - set(SCENARIO_LABELS))
    if unknown:
        raise ValueError(f"unknown scenario labels: {unknown}")

    base = _draw(random.Random(seed))
    vendor: Vendor = base["vendor"]
    currency: str = base["currency"]
    sequence: int = base["sequence"]
    specs: list[dict] = base["lines"]
    partial = "partial_receipt" in scenarios
    multiple_receipts = "multiple_receipts" in scenarios
    multiple_invoices = "multiple_invoices" in scenarios

    transaction_id = f"TX-{split[:3].upper()}-{sequence:06d}"
    keys = GroupKeys(vendor_id=vendor.vendor_id, transaction_id=transaction_id)
    po_number = f"PO-{sequence:06d}"
    po_date = date(2026, 1, 1) + timedelta(days=base["base_day"])

    # Purchase order: ordered quantities at the agreed prices.
    po_lines = tuple(
        _priced_line(index, spec, spec["quantity"], spec["unit_price_cents"], currency)
        for index, spec in enumerate(specs, start=1)
    )
    po_subtotal, po_tax, po_total = _totals(po_lines)
    po = GroundTruthDocument(
        document_id=f"{transaction_id}-PO",
        document_kind="po",
        title=DOCUMENT_TITLES["po"],
        header=_header(
            vendor,
            currency_field=_text(currency),
            currency_code=currency,
            document_number=po_number,
            document_date=po_date,
            due_date=None,
            po_reference=None,
            subtotal=po_subtotal,
            tax_total=po_tax,
            total=po_total,
        ),
        lines=po_lines,
        scenario_labels=("valid",),
        group_keys=keys,
        page_count=1,
    )

    # Goods receipts: received quantities, optionally split across two receipts.
    received = [_received(spec["quantity"], partial, base["receive_percent"]) for spec in specs]
    if multiple_receipts:
        first = [quantity // 2 for quantity in received]
        receipt_quantities = [first, [q - f for q, f in zip(received, first)]]
    else:
        receipt_quantities = [received]
    grs: list[GroundTruthDocument] = []
    for number, quantities in enumerate(receipt_quantities, start=1):
        lines = tuple(
            _receipt_line(index, spec, quantity)
            for index, (spec, quantity) in enumerate(zip(specs, quantities), start=1)
            if quantity > 0
        )
        labels = {"valid"}
        if partial:
            labels.add("partial_receipt")
        if multiple_receipts:
            labels.add("multiple_receipts")
        grs.append(
            GroundTruthDocument(
                document_id=f"{transaction_id}-GR{number}",
                document_kind="gr",
                title=DOCUMENT_TITLES["gr"],
                header=_header(
                    vendor,
                    currency_field=ABSENT,
                    currency_code=None,
                    document_number=f"GR-{sequence:06d}-{number}",
                    document_date=po_date + timedelta(days=7),
                    due_date=None,
                    po_reference=po_number,
                    subtotal=None,
                    tax_total=None,
                    total=None,
                ),
                lines=lines,
                scenario_labels=_ordered(labels),
                group_keys=keys,
                page_count=1,
            )
        )

    # Invoices: bill what was received, optionally split across two invoices.
    billed = received
    if multiple_invoices:
        invoice_quantities = [[b // 2 for b in billed], [b - b // 2 for b in billed]]
    else:
        invoice_quantities = [billed]
    other_currency = next(code for code in CURRENCIES if code != currency)
    invoices: list[GroundTruthDocument] = []
    for number, quantities in enumerate(invoice_quantities, start=1):
        first_invoice = number == 1
        lines_list: list[LineItem] = []
        for index, (spec, quantity) in enumerate(zip(specs, quantities), start=1):
            if quantity <= 0:
                continue
            cents = spec["unit_price_cents"]
            if first_invoice and index == 1:
                if "price_mismatch" in scenarios:
                    cents = cents * 11 // 10
                if "overbilling" in scenarios:
                    quantity += 2
            lines_list.append(_priced_line(index, spec, quantity, cents, currency))
        lines = tuple(lines_list)
        subtotal, tax, total = _totals(lines)

        currency_field = _text(currency)
        po_reference: str | None = po_number
        title = DOCUMENT_TITLES["invoice"]
        if first_invoice:
            if "total_error" in scenarios:
                total = total + Decimal("1.00")
            if "tax_error" in scenarios:
                tax = tax + Decimal("0.50")
                total = subtotal + tax
            if "currency_mismatch" in scenarios:
                currency_field = _text(other_currency)
            if "ambiguous_currency" in scenarios:
                currency_field = FieldValue(state=FieldState.AMBIGUOUS, raw=SYMBOLS[currency])
            if "missing_po_reference" in scenarios:
                po_reference = None
            if "unsupported_credit_note" in scenarios:
                title = CREDIT_NOTE_TITLE

        labels = {"valid"}
        if first_invoice:
            mutated = {label for label in INVOICE_MUTATIONS if label in scenarios}
            labels = set(mutated) if mutated else {"valid"}
        if multiple_invoices:
            labels.add("multiple_invoices")
        multi_page = base["multi_page"] and first_invoice
        invoices.append(
            GroundTruthDocument(
                document_id=f"{transaction_id}-INV{number}",
                document_kind="invoice",
                title=title,
                header=_header(
                    vendor,
                    currency_field=currency_field,
                    currency_code=currency,
                    document_number=f"INV-{sequence:06d}-{number}",
                    document_date=po_date + timedelta(days=14),
                    due_date=po_date + timedelta(days=44),
                    po_reference=po_reference,
                    subtotal=subtotal,
                    tax_total=tax,
                    total=total,
                ),
                lines=lines,
                scenario_labels=_ordered(labels),
                group_keys=keys,
                page_count=2 if multi_page else 1,
            )
        )

    if "duplicate_invoice" in scenarios:
        original = invoices[0]
        copy = original.model_copy(
            update={
                "document_id": f"{transaction_id}-INV1-DUP",
                "scenario_labels": ("duplicate_invoice",),
            }
        )
        invoices.append(copy)

    return Transaction(
        transaction_id=transaction_id,
        vendor=vendor,
        currency=currency,
        scenarios=frozenset(scenarios),
        po=po,
        grs=tuple(grs),
        invoices=tuple(invoices),
    )
