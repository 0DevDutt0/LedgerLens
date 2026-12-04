import pytest
import vlm_dev
from ledgerlens.vlm.runtime import BUDGETS, MAX_INPUT_TOKENS


def test_expected_image_tokens_match_smart_resize():
    cases = {(595, 841): (540, 1053, 2106), (1275, 1650): (1008, 2080, 2080), (3000, 4000): (972, 2255, 4015)}
    for (width, height), expected in cases.items():
        assert tuple(vlm_dev.expected_image_tokens(width, height, BUDGETS[name]) for name in "SML") == expected
    assert vlm_dev.expected_image_tokens(3000, 4000, BUDGETS["L"]) <= 4096  # the largest page the ingestion allows


def test_choose_budget_takes_the_fewest_tokens_within_0_01_of_the_best():
    tokens = {"S": 700, "M": 1500, "L": 3000}
    assert vlm_dev.choose_budget({"S": 0.50, "M": 0.60, "L": 0.605}, tokens) == "M"
    assert vlm_dev.choose_budget({"S": 0.595, "M": 0.60, "L": 0.605}, tokens) == "S"


def test_choose_budget_boundary_and_ties():
    tokens = {"S": 700, "M": 1500, "L": 3000}
    assert vlm_dev.choose_budget({"S": 0.60, "M": 0.61, "L": 0.50}, tokens) == "S"  # exactly 0.01 below the best is within
    assert vlm_dev.choose_budget({"S": 0.60, "M": 0.6101, "L": 0.50}, tokens) == "M"
    equal = {"S": 5, "M": 5, "L": 5}
    assert vlm_dev.choose_budget({"S": 0.6, "M": 0.6, "L": 0.6}, equal) == "S"  # equal tokens: the earlier budget in S, M, L order
    assert vlm_dev.choose_budget({"M": 0.6, "L": 0.6}, {"M": 5, "L": 5}) == "M"


def test_estimate_gpu_hours_formula():
    assert vlm_dev.estimate_gpu_hours({"a": 6.0, "b": 8.0}) == pytest.approx((417 * 6 + 417 * 8 + 1400 * 8) / 3600)
    assert vlm_dev.estimate_gpu_hours({"only": 10.0}, screening_pages=100, remaining_full_pages=0) == pytest.approx(1000 / 3600)


def test_few_shot_two_page_worst_case_is_under_the_input_cap():
    for name, budget in BUDGETS.items():
        t = vlm_dev.expected_image_tokens(1275, 1650, budget)
        # three exemplar pages, a two-page target, and 4000 tokens for four copies of the instruction and three gold answers
        assert 3 * t + 2 * t + 4000 < MAX_INPUT_TOKENS, name


def test_timing_decision_goes_only_within_budget_and_under_the_input_cap():
    ok = {"a": {"warm_p50_s_per_page": 2.0, "max_input_tokens": 9000}, "b": {"warm_p50_s_per_page": 3.0, "max_input_tokens": 12000}}
    decision = vlm_dev.timing_decision(ok)
    assert decision["decision"] == "go" and decision["within_budget"] is True and decision["input_cap_violations"] == []
    assert decision["estimate_gpu_hours"] == round(vlm_dev.estimate_gpu_hours({"a": 2.0, "b": 3.0}), 2)
    slow = {"a": {"warm_p50_s_per_page": 30.0, "max_input_tokens": 9000}}
    assert vlm_dev.timing_decision(slow)["decision"] == "stop"
    too_big = {"a": {"warm_p50_s_per_page": 1.0, "max_input_tokens": MAX_INPUT_TOKENS}}
    over = vlm_dev.timing_decision(too_big)
    assert over["decision"] == "stop" and over["input_cap_violations"] == ["a"]


def test_the_dev_scripts_only_draw_train_documents():
    docs = vlm_dev.pixel_test_documents()
    assert len(docs["fatura"]) == 30 and len(docs["synthetic"]) == 30
    assert all(d.dataset == "fatura" for d in docs["fatura"]) and all(d.dataset == "synthetic" for d in docs["synthetic"])
    ids = {d.id for d in docs["fatura"] + docs["synthetic"]}
    import vlm_common
    train = {d.id for d in vlm_common.load_documents("synthetic", "train", "train")} | {d.id for d in vlm_common.load_documents("fatura", "train", "train")}
    assert ids <= train
    timing = vlm_dev.timing_documents(5, 5)
    assert len(timing) == 10 and timing[0].pages == 2 and timing[0].truth_kind == "invoice"  # the two-page invoice comes first
    assert sum(d.dataset == "fatura" for d in timing) == 5


def test_the_sample_size_is_configurable_for_mechanics_runs():
    small = vlm_dev.pixel_test_documents(2)
    assert len(small["fatura"]) == 2 and len(small["synthetic"]) == 2
    assert len(vlm_dev.pixel_test_documents()["fatura"]) == 30  # the registered default


def test_a_finished_budget_is_reused_only_when_the_run_matches(tmp_path):
    path = tmp_path / "pixel-test-partial" / "S.json"
    result = {"mean_f1": 0.9, "mean_image_tokens_per_attempt": 800.0}
    vlm_dev.save_partial(path, "qwen3.5-4b", 30, "abc", "S", result)
    assert vlm_dev.read_partial(path, "qwen3.5-4b", 30, "abc", "S") == result
    assert vlm_dev.read_partial(path, "qwen3.5-2b", 30, "abc", "S") is None  # another model
    assert vlm_dev.read_partial(path, "qwen3.5-4b", 2, "abc", "S") is None  # another sample size
    assert vlm_dev.read_partial(path, "qwen3.5-4b", 30, "xyz", "S") is None  # another instruction
    assert vlm_dev.read_partial(path, "qwen3.5-4b", 30, "abc", "M") is None  # another budget
    assert vlm_dev.read_partial(tmp_path / "missing.json", "qwen3.5-4b", 30, "abc", "S") is None
    path.write_text("{not json", encoding="utf-8")  # what a kill during the write leaves behind
    assert vlm_dev.read_partial(path, "qwen3.5-4b", 30, "abc", "S") is None
    path.write_text("[1, 2]", encoding="utf-8")
    assert vlm_dev.read_partial(path, "qwen3.5-4b", 30, "abc", "S") is None


def test_pixel_test_saves_each_budget_and_a_rerun_skips_the_finished_ones(tmp_path, monkeypatch):
    """Control flow only: the model, the documents and the scoring are stubbed, so no GPU is touched."""
    import argparse
    import json

    loaded = []
    monkeypatch.setattr(vlm_dev, "_load_runtime", lambda model, budget: loaded.append(budget) or object())
    monkeypatch.setattr(vlm_dev.bench, "run_document", lambda *a, **k: {"attempts": 1, "tokens": {"image": 1000}})
    monkeypatch.setattr(
        vlm_dev.bench,
        "summarise_records",
        lambda records, docs: {"header": {"micro": {"f1": 0.5}}, "validity": {"first_attempt_valid": len(records)}},
    )
    monkeypatch.setattr(vlm_dev, "pixel_test_documents", lambda n: {"synthetic": ["a"], "fatura": ["b"]})
    args = argparse.Namespace(model="qwen3.5-4b", sample=1, artifacts_dir=tmp_path)

    assert vlm_dev.cmd_pixel_test(args) == 0
    assert loaded == ["S", "M", "L"]
    partials = tmp_path / "pixel-test-partial"
    assert sorted(path.stem for path in partials.glob("*.json")) == ["L", "M", "S"]
    first = json.loads((tmp_path / "pixel-test.json").read_text(encoding="utf-8"))
    assert first["resumed_budgets"] == [] and first["decision"] in "SML"

    (partials / "L.json").unlink()  # a run killed during the last budget leaves S and M behind
    loaded.clear()
    assert vlm_dev.cmd_pixel_test(args) == 0
    assert loaded == ["L"]  # S and M were not computed again
    second = json.loads((tmp_path / "pixel-test.json").read_text(encoding="utf-8"))
    assert second["resumed_budgets"] == ["S", "M"] and second["results"] == first["results"]
