import pytest
from PIL import Image, ImageDraw, ImageFont

from helpers import MODEL_DIR, REPO_ROOT
from ledgerlens.ocr.engine import LineOcr
from ledgerlens.ocr.pins import MODEL_PINS, ModelIntegrityError

FONT = REPO_ROOT / "assets" / "fonts" / "liberation" / "LiberationSans-Regular.ttf"


def _text_image(lines, size=(1000, 420)):
    font = ImageFont.truetype(str(FONT), 36)
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    for index, text in enumerate(lines):
        draw.text((40, 40 + index * 70), text, fill="black", font=font)
    return img


def test_refuses_to_load_a_wrong_model(tmp_path):
    for pin in MODEL_PINS:
        (tmp_path / pin.filename).write_bytes(b"wrong")
    with pytest.raises(ModelIntegrityError):
        LineOcr(tmp_path)


def test_reads_known_text_on_cpu():
    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((40, 60), "INVOICE 12345", fill="black", font=ImageFont.truetype(str(FONT), 36))
    lines = LineOcr(MODEL_DIR).recognize(img)
    text = " ".join(line.text for line in lines).lower()
    assert "invoice" in text and "12345" in text
    for line in lines:
        assert 0 <= line.box.x0 < line.box.x1 <= 900 and 0 <= line.box.y0 < line.box.y1 <= 200
        assert 0.0 <= line.score <= 1.0


def test_blank_page_gives_no_real_text():
    lines = LineOcr(MODEL_DIR).recognize(Image.new("RGB", (400, 300), "white"))
    assert all(len(line.text.strip()) <= 1 for line in lines)


def test_page_orientation_check_separates_upright_from_upside_down():
    ocr = LineOcr(MODEL_DIR)
    upright = _text_image(["INVOICE 12345", "Total 1,250.00 USD", "Due date 2026-12-31"])
    assert ocr.page_is_upside_down(upright) is False
    assert ocr.page_is_upside_down(upright.transpose(Image.Transpose.ROTATE_180)) is True


def test_word_tokens_carry_words_boxes_and_page_index():
    words = LineOcr(MODEL_DIR).recognize_words(_text_image(["INVOICE 12345"]), page_index=2)
    texts = [word.text.lower() for word in words]
    assert "invoice" in texts and "12345" in texts
    for word in words:
        assert word.source == "ocr" and word.page_index == 2 and word.score is not None
        assert 0 <= word.box.x0 < word.box.x1 <= 1000 and 0 <= word.box.y0 < word.box.y1 <= 420
