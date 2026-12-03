import numpy as np
from PIL import Image, ImageDraw

from ledgerlens.ingest.preprocess import estimate_skew_degrees, orientation_chain


def stripes(angle: float) -> np.ndarray:
    img = Image.new("L", (800, 600), 255)
    draw = ImageDraw.Draw(img)
    for y in range(100, 500, 40):
        draw.rectangle((100, y, 700, y + 10), fill=0)
    return np.array(img.rotate(angle, resample=Image.BILINEAR, fillcolor=255))


def test_straight_page_has_no_skew():
    assert abs(estimate_skew_degrees(stripes(0.0))) < 0.2


def test_two_degree_skew_is_recovered():
    assert abs(estimate_skew_degrees(stripes(2.0)) - 2.0) < 0.3


def test_upside_down_page_gets_a_rotate180_transform():
    assert [t.kind for t in orientation_chain(True, 800, 600)] == ["rotate180"]
    assert orientation_chain(False, 800, 600) == ()


def test_deskew_page_turns_the_page_back_and_records_the_transform():
    from PIL import Image as PilImage

    from ledgerlens.ingest.preprocess import deskew_page

    skewed = PilImage.fromarray(stripes(2.0))
    straightened, transform = deskew_page(skewed, 2.0)
    assert transform.kind == "rotate_deg" and transform.params == (-2.0,)
    assert abs(estimate_skew_degrees(np.asarray(straightened.convert("L")))) < 0.3
