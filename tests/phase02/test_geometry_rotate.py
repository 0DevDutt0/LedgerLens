import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from ledgerlens.domain.geometry import BoundingBox, Transform, apply_chain, invert_chain


def test_rotate_deg_takes_one_angle_and_is_bounded():
    assert Transform(kind="rotate_deg", params=(2.0,)).params == (2.0,)
    with pytest.raises(ValidationError):
        Transform(kind="rotate_deg", params=(2.0, 3.0))
    with pytest.raises(ValidationError):
        Transform(kind="rotate_deg", params=(20.0,))


def test_forward_mapping_matches_pil_rotation():
    width, height, angle = 800, 600, 2.0
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).rectangle((300, 200, 304, 204), fill=255)
    rotated = np.asarray(image.rotate(angle, resample=Image.NEAREST, fillcolor=0))
    ys, xs = np.nonzero(rotated > 127)
    observed = (xs.mean() + 0.5, ys.mean() + 0.5)
    box = BoundingBox(x0=300, y0=200, x1=305, y1=205)
    mapped, _, _ = apply_chain(box, [Transform(kind="rotate_deg", params=(angle,))], width, height)
    predicted = ((mapped.x0 + mapped.x1) / 2, (mapped.y0 + mapped.y1) / 2)
    assert abs(observed[0] - predicted[0]) < 1.5 and abs(observed[1] - predicted[1]) < 1.5


def test_inverse_restores_a_point_exactly():
    # A box under a turn becomes the envelope of its corners, so only points round-trip exactly.
    # A one-pixel box has its centre at the turned centre, so the centre is the point under test.
    chain = [Transform(kind="rotate_deg", params=(-1.5,))]
    point_box = BoundingBox(x0=199.5, y0=99.5, x1=200.5, y1=100.5)
    mapped, _, _ = apply_chain(point_box, chain, 800, 600)
    back = invert_chain(mapped, chain, 800, 600)
    centre_x, centre_y = (back.x0 + back.x1) / 2, (back.y0 + back.y1) / 2
    assert centre_x == pytest.approx(200.0, abs=1e-6) and centre_y == pytest.approx(100.0, abs=1e-6)
