from __future__ import annotations

from ledgerlens.synthetic.generator import generate_transaction
from ledgerlens.synthetic.layout import PAGE_H_PT, PAGE_W_PT, layout_document
from ledgerlens.synthetic.rng import derive_seed

GLOBAL = "ledgerlens-test-2026"


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, width) * max(0.0, height)


def test_every_template_keeps_text_on_the_page_and_free_of_overlaps():
    templates_seen = set()
    for index in range(40):
        transaction = generate_transaction(derive_seed(GLOBAL, "train", index), "train", frozenset())
        templates_seen.add(transaction.vendor.template_index)
        for document in transaction.documents:
            layout = layout_document(document, transaction.vendor)
            for page in layout.pages:
                for run in page.runs:
                    x0, y0, x1, y1 = run.box
                    assert 0 <= x0 and x1 <= PAGE_W_PT, (document.document_id, run.text)
                    assert 0 <= y0 and y1 <= PAGE_H_PT, (document.document_id, run.text)
                for position, first in enumerate(page.runs):
                    for second in page.runs[position + 1 :]:
                        assert _overlap(first.box, second.box) <= 0.01, (
                            document.document_id,
                            first.text,
                            second.text,
                        )
    assert templates_seen == set(range(12))
