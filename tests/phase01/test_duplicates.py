from __future__ import annotations

import hashlib
import io

from PIL import Image

from ledgerlens.datasets.dupes import dhash, exact_duplicates, hamming, is_near_duplicate, shingle_jaccard
from ledgerlens.synthetic.generator import generate_transaction
from ledgerlens.synthetic.layout import layout_document
from ledgerlens.synthetic.render_raster import render_png
from ledgerlens.synthetic.rng import derive_seed

GLOBAL = "ledgerlens-test-2026"


def _page(index: int, scenarios=frozenset()):
    transaction = generate_transaction(derive_seed(GLOBAL, "train", index), "train", frozenset(scenarios))
    layout = layout_document(transaction.invoices[0], transaction.vendor)
    text = " ".join(run.text for run in layout.pages[0].runs)
    return transaction, render_png(layout.pages[0]), text


def test_identical_pages_have_identical_hashes():
    _, png, _ = _page(3)
    assert dhash(png) == dhash(png)


def test_one_changed_pixel_stays_within_the_near_duplicate_threshold():
    _, png, _ = _page(3)
    image = Image.open(io.BytesIO(png)).convert("L")
    pixels = image.load()
    pixels[5, 5] = 0 if pixels[5, 5] > 127 else 255
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    assert hamming(dhash(png), dhash(buffer.getvalue())) <= 4


def test_a_copy_with_a_one_pixel_change_is_a_near_duplicate():
    _, png, text = _page(3)
    image = Image.open(io.BytesIO(png)).convert("L")
    image.load()[5, 5] = 0
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    assert is_near_duplicate(png, buffer.getvalue(), text, text)


def test_different_invoices_are_not_near_duplicates_even_when_their_hashes_are_close():
    _, png_a, text_a = _page(1)
    _, png_b, text_b = _page(2)
    assert shingle_jaccard(text_a, text_b) < 0.9
    assert not is_near_duplicate(png_a, png_b, text_a, text_b)


def test_shingle_jaccard_bounds():
    assert shingle_jaccard("one two three four", "one two three four") == 1.0
    assert shingle_jaccard("alpha beta gamma delta", "north south east west") == 0.0
    assert shingle_jaccard("", "") == 1.0


def test_exact_duplicates_group_identical_bytes_only():
    assert exact_duplicates({"a": "h1", "b": "h1", "c": "h2"}) == [["a", "b"]]
    assert exact_duplicates({"a": "h1", "b": "h2"}) == []


def test_a_duplicate_invoice_scenario_produces_an_exact_duplicate_pair():
    transaction = generate_transaction(
        derive_seed(GLOBAL, "train", 6), "train", frozenset({"duplicate_invoice"})
    )
    original, copy = transaction.invoices
    hashes = {}
    for document in (original, copy):
        layout = layout_document(document, transaction.vendor)
        hashes[document.document_id] = hashlib.sha256(render_png(layout.pages[0])).hexdigest()
    pairs = exact_duplicates(hashes)
    assert pairs == [sorted([original.document_id, copy.document_id])]
