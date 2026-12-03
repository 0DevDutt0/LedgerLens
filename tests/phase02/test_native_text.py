from helpers import make_text_pdf

from ledgerlens.ingest.pdf_text import native_lines


def test_two_lines_in_reading_order(tmp_path):
    pdf = make_text_pdf(tmp_path, [(72, 700, "Invoice No: INV-100234"), (72, 600, "Total: 1,250.00 USD")])
    lines = native_lines(pdf, 0)
    assert [line.text for line in lines] == ["Invoice No: INV-100234", "Total: 1,250.00 USD"]
    assert lines[0].box.y0 < lines[1].box.y0


def test_boxes_stay_on_the_page_raster(tmp_path):
    pdf = make_text_pdf(tmp_path, [(72, 700, "Invoice No: INV-100234")])
    box = native_lines(pdf, 0)[0].box
    assert 0 <= box.x0 < box.x1 <= round(595.27 * 150 / 72)
    assert 0 <= box.y0 < box.y1 <= round(841.89 * 150 / 72)


def test_text_free_page_gives_no_lines(tmp_path):
    assert native_lines(make_text_pdf(tmp_path, []), 0) == []


def test_word_tokens_split_on_spaces_with_boxes_on_the_page(tmp_path):
    from ledgerlens.ingest.pdf_text import native_word_tokens

    pdf = make_text_pdf(tmp_path, [(72, 700, "Invoice No: INV-100234")])
    words = native_word_tokens(pdf, 0)
    assert [token.text for token in words] == ["Invoice", "No:", "INV-100234"]
    assert all(token.source == "native_text" and token.page_index == 0 for token in words)
    for token in words:
        box = token.box
        assert 0 <= box.x0 < box.x1 <= round(595.27 * 150 / 72) and 0 <= box.y0 < box.y1 <= round(841.89 * 150 / 72)
