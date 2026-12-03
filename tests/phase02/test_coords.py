import pytest
from hypothesis import given, strategies as st

from ledgerlens.ingest.coords import pdf_box_to_px, pdf_point_to_px, px_point_to_pdf, quad_to_box


def test_a4_origin_and_corner():
    x, y = pdf_point_to_px(72.0, 841.89 - 72.0, 841.89, dpi=150)
    assert (round(x, 6), round(y, 6)) == (150.0, 150.0)


@given(
    x=st.floats(0, 2000), y=st.floats(0, 3000), h=st.floats(100, 3000),
    dpi=st.sampled_from([72, 150, 300]),
)
def test_round_trip(x, y, h, dpi):
    px = pdf_point_to_px(x, y, h, dpi)
    back = px_point_to_pdf(*px, h, dpi)
    assert back[0] == pytest.approx(x, abs=1e-6) and back[1] == pytest.approx(y, abs=1e-6)


def test_pdf_box_flips_y_and_scales():
    box = pdf_box_to_px(72, 100, 172, 200, 841.89, dpi=150)
    assert box.x0 == pytest.approx(150.0) and box.x1 == pytest.approx(172 * 150 / 72)
    assert box.y0 == pytest.approx((841.89 - 200) * 150 / 72)
    assert box.y1 == pytest.approx((841.89 - 100) * 150 / 72)


def test_quad_envelope_is_the_axis_aligned_box():
    box = quad_to_box([(10, 20), (50, 22), (48, 40), (8, 38)])
    assert (box.x0, box.y0, box.x1, box.y1) == (8, 20, 50, 40)
