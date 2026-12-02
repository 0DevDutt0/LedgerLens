from __future__ import annotations

import json
from pathlib import Path

import pytest

from ledgerlens.datasets.fatura import (
    FaturaDocument,
    convert_document,
    flip_box,
    load_label_map,
    split_templates,
)

REPO = Path(__file__).resolve().parents[2]
PAGE_W, PAGE_H = 595, 841


def _label_map() -> dict:
    return load_label_map(REPO / "configs" / "fatura_label_map.json")


def test_flip_box_matches_the_coco_centre_and_height_for_the_table_example():
    # Original format TABLE box for Template1_Instance0; the COCO entry for the same region has
    # normalised centre y 0.6731393933296204 and normalised height 0.12841854989528656.
    x0, y0, x1, y1 = flip_box([[10.0, 328.88980000000004], [560.0, 220.8898]], PAGE_H)
    assert (x0, x1) == (10.0, 560.0)
    assert abs(((y0 + y1) / 2) / PAGE_H - 0.6731393933296204) < 0.0005
    assert abs((y1 - y0) / PAGE_H - 0.12841854989528656) < 0.0005


def test_point_order_does_not_change_the_converted_box():
    assert flip_box([[10, 220], [560, 328]], PAGE_H) == flip_box([[560, 328], [10, 220]], PAGE_H)


def test_a_box_beyond_the_page_edge_is_clipped_and_marked():
    entries = {"NOTE": [{"bbox": [[580.0, 100.0], [640.0, 120.0]], "text": "overflow"}]}
    document = convert_document("Template1_Instance0", entries, PAGE_W, PAGE_H, _label_map())
    region = document.regions[0]
    assert region.clipped is True
    assert region.box.x1 <= PAGE_W
    assert document.dropped_outside == 0


def test_a_box_entirely_outside_the_page_is_dropped_and_counted():
    entries = {"NOTE": [{"bbox": [[700.0, 100.0], [740.0, 120.0]], "text": "gone"}]}
    document = convert_document("Template1_Instance0", entries, PAGE_W, PAGE_H, _label_map())
    assert document.regions == ()
    assert document.dropped_outside == 1


def test_unsupported_and_container_classes_are_not_mapped_to_header_fields():
    entries = {
        "TOTAL": {"bbox": [[400.0, 100.0], [500.0, 112.0]], "text": "Total: 12.00"},
        "GST(18%)": {"bbox": [[400.0, 120.0], [500.0, 132.0]], "text": "GST 18%: 2.16"},
        "TABLE": [[{"bbox": [[10.0, 300.0], [560.0, 220.0]]}]],
    }
    document = convert_document("Template1_Instance0", entries, PAGE_W, PAGE_H, _label_map())
    by_class = {region.source_class: region for region in document.regions}
    assert by_class["TOTAL"].status == "mapped" and by_class["TOTAL"].canonical_field == "total"
    assert by_class["GST(18%)"].status == "unsupported" and by_class["GST(18%)"].canonical_field is None
    assert by_class["TABLE"].status == "container"


def test_text_longer_than_500_characters_is_truncated_and_counted():
    entries = {"NOTE": [{"bbox": [[10.0, 100.0], [300.0, 120.0]], "text": "x" * 600}]}
    document = convert_document("Template1_Instance0", entries, PAGE_W, PAGE_H, _label_map())
    assert len(document.regions[0].raw_text) == 500
    assert document.truncated_text == 1


def test_the_label_map_covers_every_observed_class():
    label_map = _label_map()
    observed = label_map["observed_classes"]
    assert len(observed) == 35
    assert set(observed) <= set(label_map["classes"])
    for name, entry in label_map["classes"].items():
        assert entry["status"] in {"mapped", "unsupported", "container"}, name


def test_a_converted_document_validates_and_keeps_every_box_inside_the_page():
    entries = {
        "DATE": {"bbox": [[328.0, 776.4058], [428.704, 788.4058]], "text": "Date: 20-Mar-2008"},
        "TOTAL": {"bbox": [[300.0, 100.0], [520.0, 112.0]], "text": "Total: 1,234.00"},
    }
    document = convert_document("Template1_Instance0", entries, PAGE_W, PAGE_H, _label_map())
    assert isinstance(document, FaturaDocument)
    FaturaDocument.model_validate_json(document.model_dump_json())
    for region in document.regions:
        assert 0 <= region.box.x0 < region.box.x1 <= PAGE_W
        assert 0 <= region.box.y0 < region.box.y1 <= PAGE_H


def test_templates_are_assigned_as_whole_groups():
    templates = [f"Template{number}" for number in range(1, 51)]
    proportions = {"train": 0.7, "validation": 0.15, "calibration": 0.15}
    assignment = split_templates(templates, "fatura-dev-test", proportions)
    assert set(assignment) == set(templates)
    assert set(assignment.values()) <= set(proportions)
    assert assignment == split_templates(templates, "fatura-dev-test", proportions)


@pytest.mark.parametrize("name", ["Template1", "Template50"])
def test_a_template_name_is_stable_under_the_split_function(name):
    proportions = {"train": 0.7, "validation": 0.15, "calibration": 0.15}
    assert split_templates([name], "fatura-dev-test", proportions)[name] in proportions


def test_the_label_map_file_is_valid_json():
    json.loads((REPO / "configs" / "fatura_label_map.json").read_text(encoding="utf-8"))
