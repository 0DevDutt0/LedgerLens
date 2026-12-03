import json

from helpers import make_pdf, make_png, png_header_only, run_job


def test_png_reports_size(tmp_path):
    result = run_job(tmp_path, make_png(300, 200), "png")
    assert result["rc"] == 0
    assert result["pages"][0]["width_px"] == 300 and result["pages"][0]["height_px"] == 200


def test_a4_pdf_renders_at_150_dpi(tmp_path):
    result = run_job(tmp_path, make_pdf(pages=1), "pdf")
    assert result["rc"] == 0
    assert abs(result["pages"][0]["width_px"] - round(595.27 * 150 / 72)) <= 1
    assert abs(result["pages"][0]["height_px"] - round(841.89 * 150 / 72)) <= 1


def test_nine_pages_is_rejected(tmp_path):
    result = run_job(tmp_path, make_pdf(pages=9), "pdf")
    assert result["rc"] == 2 and result["code"] == "TOO_MANY_PAGES"


def test_pixel_bomb_is_rejected_before_decoding(tmp_path):
    result = run_job(tmp_path, png_header_only(30000, 30000), "png")
    assert result["code"] == "TOO_MANY_PIXELS"
    assert not list(tmp_path.glob("page-*.png"))


def test_truncated_inputs_are_parse_failures_without_bytes(tmp_path):
    for data, kind in ((make_png(300, 200)[:40], "png"), (b"%PDF-1.4\n%garbage", "pdf")):
        result = run_job(tmp_path, data, kind)
        text = json.dumps(result)
        assert result["code"] == "PARSE_FAILED"
        assert "garbage" not in text and "PNG" not in text
