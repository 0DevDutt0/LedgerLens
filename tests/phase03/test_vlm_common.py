import pathlib

import pytest
import run_baseline
import vlm_common

REPO = pathlib.Path(__file__).resolve().parents[2]


def test_require_split_exits_2_for_other_splits(capsys):
    for split, allowed in (("calibration", "validation"), ("validation", "train"), ("train", "validation"), ("", "train")):
        with pytest.raises(SystemExit) as info:
            vlm_common.require_split(split, allowed)
        assert info.value.code == 2
    assert "refused" in capsys.readouterr().err  # on stderr, like the phase 02 runner
    vlm_common.require_split("validation", "validation")
    vlm_common.require_split("train", "train")


def test_require_split_refuses_an_allowed_value_that_is_not_permitted():
    for split in ("calibration", "test", "locked"):
        with pytest.raises(SystemExit) as info:
            vlm_common.require_split(split, split)
        assert info.value.code == 2


def test_benchmark_loader_returns_the_validation_documents():
    synthetic = vlm_common.load_documents("synthetic", "validation", "validation")
    assert len(synthetic) == 202 and [d.id for d in synthetic] == sorted(d.id for d in synthetic)
    assert sum(d.pages for d in synthetic) == 217
    fatura = vlm_common.load_documents("fatura", "validation", "validation")
    assert len(fatura) == 1600
    templates = {}
    for doc in fatura:
        templates[doc.template] = templates.get(doc.template, 0) + 1
    assert len(templates) == 8 and set(templates.values()) == {200}
    assert all(doc.truth_kind == "invoice" and doc.truth_lines == () and doc.pages == 1 for doc in fatura)


def test_dev_loader_returns_train_documents_only():
    synthetic = vlm_common.load_documents("synthetic", "train", "train")
    fatura = vlm_common.load_documents("fatura", "train", "train")
    assert len(synthetic) == 1200 and len(fatura) == 7600
    validation_ids = {d.id for d in vlm_common.load_documents("synthetic", "validation", "validation")}
    validation_ids |= {d.id for d in vlm_common.load_documents("fatura", "validation", "validation")}
    assert not validation_ids & {d.id for d in synthetic + fatura}
    assert all("train" in str(d.source) or d.dataset == "fatura" for d in synthetic)


def test_wrong_split_for_the_caller_is_refused():
    for args in (("synthetic", "train", "validation"), ("fatura", "calibration", "train"), ("synthetic", "validation", "train")):
        with pytest.raises(SystemExit) as info:
            vlm_common.load_documents(*args)
        assert info.value.code == 2


def test_truth_comes_from_the_phase_02_builders():
    for doc in vlm_common.load_documents("synthetic", "validation", "validation")[:3]:
        header, lines, kind, pages = run_baseline.synthetic_truth(doc.source.parent / "ground_truth.json")
        assert (doc.truth_header, doc.truth_lines, doc.truth_kind, doc.pages) == (header, lines, kind, pages)
        assert doc.annotations == doc.source.parent / "annotations.json"
    for doc in vlm_common.load_documents("fatura", "validation", "validation")[:3]:
        truth_path = run_baseline.FATURA_CONVERTED / doc.template / doc.id / "fatura.json"
        assert doc.truth_header == run_baseline.fatura_truth_header(truth_path)


def test_scenario_labels_are_loaded_for_synthetic_documents():
    docs = vlm_common.load_documents("synthetic", "train", "train")
    assert any("ambiguous_currency" in d.scenario_labels for d in docs)
    assert all(isinstance(d.scenario_labels, tuple) for d in docs[:5])


def test_draw_train_sample_is_deterministic():
    first = vlm_common.draw_train_sample("fatura", 30)
    assert [d.id for d in first] == [d.id for d in vlm_common.draw_train_sample("fatura", 30)]
    assert len(first) == 30 and [d.id for d in first] == sorted(d.id for d in first)
    assert [d.id for d in first] != [d.id for d in vlm_common.draw_train_sample("fatura", 30, seed=1)]
    assert len(vlm_common.draw_train_sample("synthetic", 30)) == 30


def test_draw_train_sample_builds_truth_only_for_the_sampled_documents(monkeypatch):
    calls = []
    real = run_baseline.fatura_truth_header
    monkeypatch.setattr(vlm_common.run_baseline, "fatura_truth_header", lambda path: (calls.append(path), real(path))[1])
    sample = vlm_common.draw_train_sample("fatura", 30, seed=7)
    assert len(sample) == 30 and len(calls) == 30  # not one per train document (7600)


def test_first_two_page_train_invoice_builds_one_document(monkeypatch):
    calls = []
    real = run_baseline.synthetic_truth
    monkeypatch.setattr(vlm_common.run_baseline, "synthetic_truth", lambda path: (calls.append(path), real(path))[1])
    doc = vlm_common.first_two_page_train_invoice()
    assert doc.pages == 2 and len(calls) == 1


def test_first_two_page_train_invoice():
    doc = vlm_common.first_two_page_train_invoice()
    assert doc.truth_kind == "invoice" and doc.pages == 2 and doc.dataset == "synthetic"
    assert doc.id == min(
        d.id for d in vlm_common.load_documents("synthetic", "train", "train") if d.truth_kind == "invoice" and d.pages == 2
    )


def test_is_priced_document():
    docs = vlm_common.load_documents("synthetic", "train", "train")
    by_kind = {}
    for doc in docs:
        by_kind.setdefault(doc.truth_kind, doc)
    assert vlm_common.is_priced_document(by_kind["invoice"]) is True
    assert vlm_common.is_priced_document(by_kind["po"]) is True
    assert vlm_common.is_priced_document(by_kind["gr"]) is False
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[0]
    assert vlm_common.is_priced_document(fatura) is False  # no truth lines


def test_gpu_sample_has_the_expected_keys_or_a_clean_error():
    sample = vlm_common.gpu_sample()
    assert "ac_power" in sample
    assert {"temperature_c", "power_w", "sm_clock_mhz", "memory_used_mib"} <= set(sample) or "error" in sample


def test_no_phase03_file_names_the_calibration_or_locked_paths():
    files = list((REPO / "src" / "ledgerlens" / "vlm").glob("*.py")) + [REPO / "src" / "ledgerlens" / "eval" / "bootstrap.py"]
    for name in (
        "fetch_vlm_models", "vlm_smoke", "make_screening_subset", "run_vlm_benchmark",
        "summarise_phase03", "vlm_fit_probe", "vlm_dev",
    ):  # fmt: skip
        files.append(REPO / "scripts" / f"{name}.py")
    checked = 0
    for path in files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        assert "calibration" not in text and "locked_test" not in text, path.name
        checked += 1
    assert checked >= 8  # the vlm package modules and the scripts that exist so far


def test_build_exemplars_renders_three_train_pages_with_gold_answers(tmp_path):
    from ledgerlens.vlm.parse import parse_output

    exemplars = vlm_common.build_exemplars(tmp_path)
    assert [e.kind for e in exemplars] == ["invoice", "po", "gr"]
    train_ids = {d.id for d in vlm_common.load_documents("synthetic", "train", "train")}
    for exemplar in exemplars:
        assert exemplar.document_id in train_ids
        assert len(exemplar.pages) == 1 and exemplar.pages[0].mode == "RGB"
        assert parse_output(exemplar.answer).document_type is not None
