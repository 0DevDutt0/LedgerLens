import json

import run_vlm_benchmark as bench
import summarise_phase03 as summ
import vlm_common
from ledgerlens.domain.documents import Header
from ledgerlens.vlm.selection import ConfigScore

HEADER_FIELDS = tuple(Header.model_fields)


def _docs(n=8):
    return vlm_common.load_documents("synthetic", "validation", "validation")[:n]


def _record(doc, outcome="correct", **overrides):
    record = {
        "id": doc.id, "config_hash": "h", "complete": True, "status": "ok", "attempts": 1,
        "first_attempt_valid": True, "failure_code": None, "raw_texts": ['{"currency": null}'],
        "truncated_attempts": 0, "outcomes": {f: outcome for f in HEADER_FIELDS},
        "lines": {"tp": 3, "fp": 0, "fn": 0, "field_accuracy": 1.0} if doc.dataset == "synthetic" else None,
        "kind_truth": doc.truth_kind, "kind_pred": doc.truth_kind,
        "tokens": {"input": 100, "image": 50, "output": 10}, "seconds_total": 2.0 * doc.pages, "cold": False,
        "peak_allocated_bytes": 0, "peak_reserved_bytes": 0, "spilled": False, "pages": doc.pages,
        "template": doc.template, "scenario_labels": list(doc.scenario_labels),
    }  # fmt: skip
    record.update(overrides)
    return record


def _phase02_record(doc, outcome="missing", error=None):
    return {
        "id": doc.id, "truth_kind": doc.truth_kind, "predicted_kind": "unknown", "route": "ocr",
        "outcomes": {f: outcome for f in HEADER_FIELDS},
        "lines": {"tp": 0, "fp": 2, "fn": 3, "field_accuracy": 0.0} if doc.dataset == "synthetic" else None,
        "seconds": 4.0 * doc.pages, "pages": doc.pages, "error": error,
    }  # fmt: skip


def _write_run(directory, records):
    directory.mkdir(parents=True, exist_ok=True)
    for record in records:
        (directory / f"{record['id']}.json").write_text(json.dumps(record), encoding="utf-8")
    (directory / "telemetry.jsonl").write_text('{"tag": "start"}\n', encoding="utf-8")


def test_load_records_reads_complete_json_records_only_and_filters_by_id(tmp_path):
    docs = _docs(3)
    _write_run(tmp_path / "run", [_record(d) for d in docs])
    (tmp_path / "run" / "broken.json").write_text('{"id": "x", "config_h', encoding="utf-8")
    (tmp_path / "run" / "incomplete.json").write_text(json.dumps({"id": "y", "complete": False}), encoding="utf-8")
    assert [r["id"] for r in summ.load_records(tmp_path / "run")] == sorted(d.id for d in docs)
    only = summ.load_records(tmp_path / "run", ids={docs[0].id, docs[2].id})
    assert [r["id"] for r in only] == sorted([docs[0].id, docs[2].id])


def test_baseline_resummary_uses_only_the_requested_ids(tmp_path):
    docs = _docs(3)
    _write_run(tmp_path / "synthetic-ocr", [_phase02_record(d, "missing") for d in docs[:2]] + [_phase02_record(docs[2], "correct")])
    chosen = {docs[0].id, docs[1].id}
    adapted = summ.phase02_as_records(summ.load_records(tmp_path / "synthetic-ocr", ids=chosen), docs)
    summary = bench.summarise_records(adapted, docs)
    assert summary["documents"] == 2 and summary["header"]["micro"]["correct"] == 0  # the third document is not counted
    assert summary["header"]["micro"]["missing"] == 2 * len(HEADER_FIELDS)
    assert summary["lines"]["fp"] == 4 and summary["lines"]["fn"] == 6
    assert summary["latency"]["warm_p50_s"] == 4.0  # per page, from the saved seconds


def test_a_phase_02_error_becomes_an_ingest_error_record():
    doc = _docs(1)[0]
    adapted = summ.phase02_as_records([_phase02_record(doc, error="TOO_LARGE")], [doc])
    assert adapted[0]["status"] == "ingest_error" and adapted[0]["failure_code"] == "TOO_LARGE"


def test_priced_line_f1_ignores_goods_receipt_lines():
    docs = _docs(40)
    gr = next(d for d in docs if d.truth_kind == "gr")
    invoice = next(d for d in docs if d.truth_kind == "invoice")
    adapted = summ.phase02_as_records([_phase02_record(gr), _phase02_record(invoice)], [gr, invoice])
    summary = bench.summarise_records(adapted, [gr, invoice])
    assert summary["lines"]["documents"] == 2 and summary["lines_priced"]["documents"] == 1


def test_currency_audit_counts_definite_currency_on_ambiguous_documents():
    docs = [d for d in vlm_common.load_documents("synthetic", "validation", "validation") if "ambiguous_currency" in d.scenario_labels][:4]
    assert len(docs) == 4
    records = [
        _record(docs[0], raw_texts=['{"currency": "USD"}']),
        _record(docs[1], raw_texts=['{"currency": null}']),
        _record(docs[2], raw_texts=['{"currency": "$"}']),
        _record(docs[3], status="invalid", raw_texts=["not json"]),
        _record(_docs(1)[0]),  # not an ambiguous_currency document
    ]
    assert summ.currency_audit(records) == {"documents": 4, "definite_currency": 1, "no_currency": 2, "no_valid_reply": 1}


def test_group_micro_f1_by_template_and_kind():
    docs = _docs(6)
    records = [_record(d, "correct" if i % 2 == 0 else "wrong") for i, d in enumerate(docs)]
    by_kind = summ.group_micro_f1(records, lambda r: r["kind_truth"])
    assert set(by_kind) == {d.truth_kind for d in docs} and all(0.0 <= v <= 1.0 for v in by_kind.values())
    assert summ.group_micro_f1([_record(docs[0], "correct")], lambda r: "all") == {"all": 1.0}


def test_paired_comparison_aligns_by_document_id():
    docs = _docs(6)
    a = [_record(d, "correct") for d in docs]
    b = [_record(d, "wrong") for d in docs]
    forward = summ.paired_comparison(a, b)
    shuffled = summ.paired_comparison(a, list(reversed(b)))
    assert forward == shuffled and forward["documents"] == 6 and forward["mean_difference"] > 0
    assert summ.paired_comparison(a, b[:3])["documents"] == 3  # only documents both systems cover


def _config(model, mode="zero_shot", budget="M", s=0.5, p50=5.0, reason=None):
    return ConfigScore(model, 4.0, mode, budget, s, s, s, p50, reason)


def test_config_scores_use_the_screening_fatura_documents_only():
    synthetic = _docs(4)
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[:6]
    screening_ids = {d.id for d in fatura[:3]}
    synthetic_records = [_record(d, "correct") for d in synthetic]
    fatura_records = [_record(d, "correct") for d in fatura[:3]] + [_record(d, "wrong") for d in fatura[3:]]
    score = summ.build_config_score("qwen3.5-4b", "zero_shot", "M", synthetic_records, fatura_records, synthetic, fatura[:3], screening_ids)
    assert score.fatura_header_f1 == 1.0  # the "wrong" documents outside the screening ids are ignored
    assert score.synthetic_header_f1 == 1.0 and score.size_billion == 4.0 and score.ineligible_reason is None
    assert score.warm_p50_s == 2.0


def test_an_incomplete_run_is_ineligible():
    synthetic = _docs(4)
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[:3]
    score = summ.build_config_score("qwen3.5-2b", "few_shot", "M", [_record(d) for d in synthetic[:2]], [_record(d) for d in fatura], synthetic, fatura, {d.id for d in fatura})
    assert score.ineligible_reason.startswith("incomplete run")


def test_a_model_with_no_valid_reply_is_ineligible():
    synthetic = _docs(3)
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[:2]
    bad = lambda d: _record(d, status="invalid", attempts=2, first_attempt_valid=False)  # noqa: E731
    score = summ.build_config_score("qwen3-vl-4b", "zero_shot", "M", [bad(d) for d in synthetic], [bad(d) for d in fatura], synthetic, fatura, {d.id for d in fatura})
    assert "no valid reply" in score.ineligible_reason


def test_run_summary_writes_selection_and_report_tables(tmp_path):
    artifacts, phase02 = tmp_path / "phase03", tmp_path / "phase02"
    synthetic = _docs(6)
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[:4]
    screening = fatura[:3]
    for model, outcome in (("qwen3.5-4b", "correct"), ("qwen3.5-2b", "wrong")):
        _write_run(artifacts / "runs" / f"synthetic-{model}-zero_shot-M", [_record(d, outcome) for d in synthetic])
        _write_run(artifacts / "runs" / f"fatura-{model}-zero_shot-M", [_record(d, outcome) for d in fatura])
    _write_run(phase02 / "synthetic-ocr", [_phase02_record(d) for d in synthetic])
    _write_run(phase02 / "synthetic-native", [_phase02_record(d) for d in synthetic])
    _write_run(phase02 / "fatura-ocr", [_phase02_record(d) for d in fatura])

    selection = summ.run_summary(artifacts, phase02, synthetic, fatura, {d.id for d in screening}, stage="screening", resamples=50)
    assert [c["model"] for c in selection["ranking"]] == ["qwen3.5-4b", "qwen3.5-2b"]
    assert selection["primary"] is None  # the fit probes have not run at the screening stage
    assert json.loads((artifacts / "selection.json").read_text(encoding="utf-8"))["ranking"][0]["model"] == "qwen3.5-4b"
    report = (artifacts / "report-tables.md").read_text(encoding="utf-8")
    for needle in ("qwen3.5-4b", "qwen3.5-2b", "priced-line", "OCR", "native", "bootstrap", "Currency audit"):
        assert needle in report, needle


def test_final_stage_reads_the_fit_probe_files(tmp_path):
    artifacts, phase02 = tmp_path / "phase03", tmp_path / "phase02"
    synthetic = _docs(4)
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[:3]
    for model, outcome in (("qwen3.5-4b", "correct"), ("qwen3.5-2b", "correct")):
        _write_run(artifacts / "runs" / f"synthetic-{model}-zero_shot-M", [_record(d, outcome) for d in synthetic])
        _write_run(artifacts / "runs" / f"fatura-{model}-zero_shot-M", [_record(d, outcome) for d in fatura])
    _write_run(phase02 / "synthetic-ocr", [_phase02_record(d) for d in synthetic])
    _write_run(phase02 / "synthetic-native", [_phase02_record(d) for d in synthetic])
    _write_run(phase02 / "fatura-ocr", [_phase02_record(d) for d in fatura])
    (artifacts / "fit-probe-qwen3.5-4b.json").write_text(json.dumps({"passes": False}), encoding="utf-8")
    (artifacts / "fit-probe-qwen3.5-2b.json").write_text(json.dumps({"passes": True}), encoding="utf-8")
    selection = summ.run_summary(artifacts, phase02, synthetic, fatura, {d.id for d in fatura}, stage="final", resamples=50)
    assert selection["primary"]["model"] == "qwen3.5-2b" and selection["probes"] == {"qwen3.5-4b": False, "qwen3.5-2b": True}


def test_final_stage_marks_models_without_a_probe_file_as_not_run(tmp_path):
    artifacts, phase02 = tmp_path / "phase03", tmp_path / "phase02"
    synthetic = _docs(3)
    fatura = vlm_common.load_documents("fatura", "validation", "validation")[:2]
    for model in ("qwen3.5-4b", "qwen3.5-2b"):
        _write_run(artifacts / "runs" / f"synthetic-{model}-zero_shot-M", [_record(d) for d in synthetic])
        _write_run(artifacts / "runs" / f"fatura-{model}-zero_shot-M", [_record(d) for d in fatura])
    (artifacts / "fit-probe-qwen3.5-2b.json").write_text(json.dumps({"passes": True}), encoding="utf-8")
    selection = summ.run_summary(artifacts, phase02, synthetic, fatura, {d.id for d in fatura}, stage="final", resamples=20)
    assert selection["probes"] == {"qwen3.5-2b": True, "qwen3.5-4b": "not run"}
    assert selection["primary"]["model"] == "qwen3.5-2b"  # a missing probe never counts as a pass
    only_missing = summ.run_summary(artifacts, phase02, synthetic, fatura, {d.id for d in fatura}, stage="screening", resamples=20)
    assert only_missing["probes"] == {} and only_missing["primary"] is None
