from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from ledgerlens.domain.geometry import (
    BoundingBox,
    Transform,
    apply_chain,
    inside_page,
    invert_chain,
)


def test_box_accepts_positive_area():
    box = BoundingBox(x0=10, y0=20, x1=30, y1=50)
    assert (box.x0, box.y0, box.x1, box.y1) == (10, 20, 30, 50)


@pytest.mark.parametrize(
    "x0, y0, x1, y1",
    [(30, 20, 10, 50), (10, 50, 30, 20), (10, 20, 10, 50), (10, 20, 30, 20), (-1, 0, 5, 5)],
)
def test_box_rejects_inverted_zero_area_and_negative_coordinates(x0, y0, x1, y1):
    with pytest.raises(ValidationError):
        BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def test_box_rejects_non_finite_coordinates():
    with pytest.raises(ValidationError):
        BoundingBox(x0=math.nan, y0=0, x1=5, y1=5)
    with pytest.raises(ValidationError):
        BoundingBox(x0=0, y0=0, x1=math.inf, y1=5)


def test_inside_page_is_inclusive_of_the_edges_only():
    box = BoundingBox(x0=0, y0=0, x1=100, y1=200)
    assert inside_page(box, 100, 200)
    assert not inside_page(box, 99, 200)
    assert not inside_page(box, 100, 199)


def test_rotate90_maps_top_left_to_top_right_clockwise():
    # A 200 px wide, 100 px high page. Clockwise rotation gives a 100 px wide, 200 px high page.
    box = BoundingBox(x0=0, y0=0, x1=10, y1=10)
    moved, width, height = apply_chain(box, [Transform(kind="rotate90")], 200, 100)
    assert (moved.x0, moved.y0, moved.x1, moved.y1) == (90, 0, 100, 10)
    assert (width, height) == (100, 200)


def test_transform_parameters_are_validated_per_kind():
    with pytest.raises(ValidationError):
        Transform(kind="rotate90", params=(1.0,))
    with pytest.raises(ValidationError):
        Transform(kind="scale", params=(-1.0, 2.0))
    with pytest.raises(ValidationError):
        Transform(kind="crop", params=(1.0, 1.0))


def test_crop_that_removes_a_box_is_rejected():
    box = BoundingBox(x0=0, y0=0, x1=10, y1=10)
    with pytest.raises(ValueError):
        apply_chain(box, [Transform(kind="crop", params=(20.0, 0.0, 0.0, 0.0))], 100, 100)


@st.composite
def _page_and_chain(draw):
    width = draw(st.floats(min_value=50, max_value=2000))
    height = draw(st.floats(min_value=50, max_value=2000))
    x0 = draw(st.floats(min_value=0, max_value=width * 0.9))
    y0 = draw(st.floats(min_value=0, max_value=height * 0.9))
    x1 = draw(st.floats(min_value=x0 + 1e-3, max_value=width))
    y1 = draw(st.floats(min_value=y0 + 1e-3, max_value=height))
    steps = []
    for _ in range(draw(st.integers(min_value=1, max_value=4))):
        kind = draw(st.sampled_from(["rotate90", "rotate180", "rotate270", "scale"]))
        if kind == "scale":
            steps.append(
                Transform(
                    kind="scale",
                    params=(draw(st.floats(min_value=0.5, max_value=2.0)), draw(st.floats(min_value=0.5, max_value=2.0))),
                )
            )
        else:
            steps.append(Transform(kind=kind))
    return (BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1), steps, width, height)


@settings(max_examples=200, deadline=None)
@given(_page_and_chain())
def test_apply_then_invert_round_trips_within_one_pixel(case):
    box, chain, width, height = case
    moved, _, _ = apply_chain(box, chain, width, height)
    back = invert_chain(moved, chain, width, height)
    for a, b in ((box.x0, back.x0), (box.y0, back.y0), (box.x1, back.x1), (box.y1, back.y1)):
        assert abs(a - b) <= 1.0
