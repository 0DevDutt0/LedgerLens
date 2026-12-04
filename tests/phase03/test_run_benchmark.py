import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import run_vlm_benchmark as bench
import vlm_common
from ledgerlens.domain.annotations import AnnotationDocument
from ledgerlens.domain.documents import Header
from ledgerlens.domain.values import FieldState
from ledgerlens.vlm.prompts import gold_json
from ledgerlens.vlm.runtime import BUDGETS, VlmUnavailable
from p3_helpers import FakeRuntime

REPO = Path(__file__).resolve().parents[2]
OTHER = '{"document_type": "other"}'
HASH = "h" * 64
HEADER_FIELDS = tuple(Header.model_fields)


def _docs():
    return vlm_common.load_documents("synthetic", "validation", "validation")


def _valid_docs(n):
    return [d for d in _docs() if d.scenario_labels == ("valid",)][:n]


def _run(documents, replies, runs_dir, **kwargs):
    runtime = FakeRuntime(replies)
    result = bench.run_benchmark(
        documents, runtime, runs_dir, HASH, sampler=lambda: {}, work_root=runs_dir.parent / "work", **kwargs
    )
    return runtime, result


def _record(doc, **overrides):
    record = {
        "id": doc.id, "config_hash": HASH, "complete": True, "status": "ok", "attempts": 1,
        "first_attempt_valid": True, "failure_code": None, "raw_texts": ["{}"], "truncated_attempts": 0,
        "outcomes": {field: "both_absent" for field in HEADER_FIELDS},
        "lines": {"tp": 0, "fp": 0, "fn": 0, "field_accuracy": 0.0},
        "kind_truth": doc.truth_kind, "kind_pred": doc.truth_kind,
        "tokens": {"input": 100, "image": 50, "output": 10}, "seconds_total": 2.0 * doc.pages, "cold": False,
        "peak_allocated_bytes": 100 * 2**20, "peak_reserved_bytes": 200 * 2**20, "spilled": False,
        "pages": doc.pages, "template": None, "scenario_labels": list(doc.scenario_labels),
    }  # fmt: skip
    record.update(overrides)
    return record


# ---- guards and the command line ----


def test_other_splits_exit_2():
    for split in ("train", "calibration"):
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "run_vlm_benchmark.py"), "--dataset", "synthetic", "--model", "qwen3.5-0.8b",
             "--mode", "zero_shot", "--budget", "M", "--subset", "all", "--split", split],
            capture_output=True, text=True, cwd=REPO,
        )  # fmt: skip
        assert result.returncode == 2, result.stderr[-500:]
        assert "refused" in result.stderr


def test_synthetic_runs_accept_only_the_all_subset(tmp_path):
    code = bench.main(
        ["--model", "fake", "--mode", "zero_shot", "--budget", "M", "--dataset", "synthetic", "--subset", "screening",
         "--artifacts-dir", str(tmp_path)], runtime=FakeRuntime([]), sampler=lambda: {},
    )  # fmt: skip
    assert code == 2


def test_screening_and_non_screening_split_the_fatura_validation_documents():
    screening = bench.select_documents("fatura", "screening", None)
    rest = bench.select_documents("fatura", "non_screening", None)
    everything = bench.select_documents("fatura", "all", None)
    assert (len(screening), len(rest), len(everything)) == (200, 1400, 1600)
    assert not {d.id for d in screening} & {d.id for d in rest}
    assert {d.id for d in screening} | {d.id for d in rest} == {d.id for d in everything}
    assert [d.id for d in bench.select_documents("synthetic", "all", 5)] == [d.id for d in _docs()[:5]]


# ---- crash safety and resume ----


def test_write_record_never_leaves_partial_content(tmp_path, monkeypatch):
    path = tmp_path / "r.json"

    def boom(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        bench.write_record(path, {"id": "x"})
    assert not path.exists() and list(tmp_path.iterdir()) == []


def test_record_is_complete_rejects_unreadable_incomplete_and_foreign_records(tmp_path):
    path = tmp_path / "r.json"
    assert bench.record_is_complete(path, HASH) is False  # missing
    path.write_text('{"id": "x", "config_h', encoding="utf-8")
    assert bench.record_is_complete(path, HASH) is False  # cut off in the middle of a write
    bench.write_record(path, {"id": "x", "config_hash": HASH, "complete": False})
    assert bench.record_is_complete(path, HASH) is False
    bench.write_record(path, {"id": "x", "config_hash": "other", "complete": True})
    assert bench.record_is_complete(path, HASH) is False
    bench.write_record(path, {"id": "x", "config_hash": HASH, "complete": True})
    assert bench.record_is_complete(path, HASH) is True


def test_resume_skips_complete_records_and_reruns_a_half_written_one(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    docs = _valid_docs(3)
    first = runs / f"{docs[0].id}.json"
    bench.write_record(first, {"id": docs[0].id, "config_hash": HASH, "complete": True, "marker": "kept"})
    kept = first.read_bytes()
    (runs / f"{docs[1].id}.json").write_text('{"id": "x", "config_h', encoding="utf-8")
    bench.write_record(runs / f"{docs[2].id}.json", {"id": docs[2].id, "config_hash": "other", "complete": True})
    runtime, result = _run(docs, [OTHER, OTHER], runs)
    assert result.code == 0 and len(runtime.calls) == 2 and first.read_bytes() == kept
    assert all(bench.record_is_complete(runs / f"{d.id}.json", HASH) for d in docs)
    assert result.executed == 2 and len(result.records) == 3 and result.records[0]["marker"] == "kept"


# ---- the circuit breaker ----


def test_five_unavailable_in_a_row_exit_3_but_invalid_replies_never_do(tmp_path):
    docs = _valid_docs(8)
    runtime, result = _run(docs, [VlmUnavailable("cuda_oom", "x")] * 8, tmp_path / "a")
    assert result.code == 3 and len(runtime.calls) == 5 and len(result.records) == 5
    assert all(r["status"] == "unavailable" and r["failure_code"] == "cuda_oom" for r in result.records)
    _, calm = _run(docs[:5], ["not json"] * 20, tmp_path / "b")
    assert calm.code == 0 and all(r["status"] == "invalid" for r in calm.records)


def test_unavailable_input_too_large_does_not_count_toward_the_stop(tmp_path):
    _, result = _run(_valid_docs(8), [VlmUnavailable("input_too_large", "x")] * 8, tmp_path / "a")
    assert result.code == 0 and len(result.records) == 8


def test_a_success_resets_the_unavailable_count(tmp_path):
    down = VlmUnavailable("runtime_error", "RuntimeError")
    _, result = _run(_valid_docs(9), [down] * 4 + [OTHER] + [down] * 4, tmp_path / "a")
    assert result.code == 0 and len(result.records) == 9


# ---- scoring ----


def test_invalid_reply_scores_as_an_empty_prediction(tmp_path):
    doc = next(d for d in _docs() if d.truth_kind == "invoice" and d.scenario_labels == ("valid",))
    _, result = _run([doc], ["not json", "not json"], tmp_path / "r")
    record = result.records[0]
    assert (record["status"], record["kind_pred"], record["kind_truth"]) == ("invalid", "unknown", "invoice")
    present = [f for f in HEADER_FIELDS if getattr(doc.truth_header, f).state is FieldState.PRESENT]
    assert present and all(record["outcomes"][f] == "missing" for f in present)
    assert record["lines"]["tp"] == 0 and record["lines"]["fn"] == len(doc.truth_lines)
    assert record["attempts"] == 2 and record["first_attempt_valid"] is False and record["failure_code"] == "not_json"


def test_ingest_errors_are_recorded_and_score_as_empty(tmp_path):
    doc = dataclasses.replace(_valid_docs(1)[0], source=tmp_path / "missing.pdf")
    runtime, result = _run([doc], [OTHER], tmp_path / "r")
    record = result.records[0]
    assert (record["status"], record["failure_code"], record["attempts"]) == ("ingest_error", "PATH_REJECTED", 0)
    assert runtime.calls == [] and record["kind_pred"] == "unknown"


def test_oracle_runtime_scores_perfectly_where_the_page_decides_the_value(tmp_path):
    docs = _valid_docs(6)
    replies = [
        gold_json(AnnotationDocument.model_validate_json(d.annotations.read_text(encoding="utf-8")), d.truth_kind)
        for d in docs
    ]
    _, result = _run(docs, replies, tmp_path / "r")
    assert result.code == 0 and all(r["status"] == "ok" and r["first_attempt_valid"] for r in result.records)
    summary = bench.summarise_records(result.records, docs)
    micro = summary["header"]["micro"]
    # Header micro-F1 cannot be 1.0: about a fifth of synthetic dates read both ways and are flagged by design.
    assert micro["wrong"] == 0 and micro["extra"] == 0 and micro["precision"] == 1.0 and micro["correct"] > 0
    flagged = {f for r in result.records for f, outcome in r["outcomes"].items() if outcome == "flagged"}
    assert flagged <= {"document_date", "due_date"}
    priced_truth = sum(len(d.truth_lines) for d in docs if vlm_common.is_priced_document(d))
    lines = summary["lines_priced"]
    assert (lines["tp"], lines["fp"], lines["fn"]) == (priced_truth, 0, 0) and priced_truth > 0


def test_cold_is_true_only_for_the_first_executed_document(tmp_path):
    _, result = _run(_valid_docs(3), [OTHER] * 3, tmp_path / "r")
    assert [r["cold"] for r in result.records] == [True, False, False]


def test_few_shot_mode_sends_three_exemplars_before_the_target(tmp_path):
    exemplars = vlm_common.build_exemplars(tmp_path / "ex")
    runtime, _ = _run(_valid_docs(1), [OTHER], tmp_path / "r", exemplars=exemplars)
    assert [m["role"] for m in runtime.calls[0]] == ["user", "assistant"] * 3 + ["user"]


# ---- configuration hash ----


def test_config_hash_changes_with_model_revision_prompt_budget_and_mode_but_not_with_the_subset():
    def parts(revision="m@1", fingerprint="f" * 64, budget="M", mode="zero_shot", dataset="synthetic"):
        return bench.build_config_parts(revision, fingerprint, BUDGETS[budget], mode, dataset)

    base = bench.config_hash(parts())
    assert base == bench.config_hash(dict(reversed(list(parts().items()))))  # key order is irrelevant
    for changed in (parts(revision="m@2"), parts(fingerprint="e" * 64), parts(budget="L"), parts(mode="few_shot"), parts(dataset="fatura")):
        assert bench.config_hash(changed) != base
    assert "subset" not in json.dumps(parts())


# ---- the summary ----


def test_summary_mirrors_the_phase_02_keys_and_adds_the_phase_03_ones():
    docs = _docs()[:1]
    summary = bench.summarise_records([_record(docs[0])], docs)
    assert {"documents", "header", "lines", "lines_priced", "classification", "latency", "tokens", "validity", "memory", "localisation"} <= set(summary)
    assert set(summary["header"]) == {"micro", "fields"} and summary["classification"]["labelled"] == 1
    assert summary["localisation"] == {"available": False} and summary["tokens"] == {"input": 100, "image": 50, "output": 10}
    assert summary["memory"]["peak_allocated_mib"] == 100.0 and summary["memory"]["peak_reserved_mib"] == 200.0


def test_summary_reports_first_attempt_and_final_validity_separately():
    docs = _docs()[:5]
    records = [
        _record(docs[0]),
        _record(docs[1], attempts=2, first_attempt_valid=False, truncated_attempts=1),
        _record(docs[2], status="invalid", attempts=2, first_attempt_valid=False, failure_code="not_json"),
        _record(docs[3], status="unavailable", attempts=1, first_attempt_valid=False, failure_code="cuda_oom"),
        _record(docs[4], status="ingest_error", attempts=0, first_attempt_valid=False, failure_code="TOO_LARGE"),
    ]
    assert bench.summarise_records(records, docs)["validity"] == {
        "first_attempt_valid": 1, "final_valid": 2, "truncated": 1, "retried": 2,
        "invalid_after_retry": 1, "unavailable": 1, "ingest_error": 1,
    }  # fmt: skip


def test_lines_priced_excludes_documents_without_truth_totals():
    gr = next(d for d in _docs() if d.truth_kind == "gr")
    invoice = next(d for d in _docs() if d.truth_kind == "invoice")
    records = [
        _record(gr, lines={"tp": 0, "fp": 3, "fn": 3, "field_accuracy": 0.0}),
        _record(invoice, lines={"tp": 3, "fp": 0, "fn": 0, "field_accuracy": 1.0}),
    ]
    summary = bench.summarise_records(records, [gr, invoice])
    assert (summary["lines"]["tp"], summary["lines"]["fp"], summary["lines"]["fn"]) == (3, 3, 3)
    assert (summary["lines_priced"]["tp"], summary["lines_priced"]["fp"], summary["lines_priced"]["fn"]) == (3, 0, 0)
    assert summary["lines_priced"]["f1"] == 1.0 and summary["lines_priced"]["documents"] == 1


def test_spilled_documents_are_counted():
    docs = _docs()[:3]
    records = [_record(docs[0]), _record(docs[1], spilled=True), _record(docs[2], spilled=True)]
    assert bench.summarise_records(records, docs)["memory"]["spilled_documents"] == 2


def test_latency_is_per_page_and_warm_excludes_the_cold_document():
    docs = _docs()[:4]
    records = [_record(docs[0], seconds_total=10.0, cold=True, pages=1)] + [_record(d) for d in docs[1:]]
    latency = bench.summarise_records(records, docs)["latency"]
    assert latency["cold_s"] == 10.0 and latency["warm_p50_s"] == 2.0 and latency["warm_p95_s"] == 2.0


# ---- main with an injected runtime ----


def test_main_with_an_injected_runtime_writes_records_and_a_summary(tmp_path):
    runtime = FakeRuntime([OTHER, OTHER])
    code = bench.main(
        ["--model", "fake", "--mode", "zero_shot", "--budget", "M", "--dataset", "synthetic", "--subset", "all",
         "--limit", "2", "--artifacts-dir", str(tmp_path)], runtime=runtime, sampler=lambda: {"temperature_c": 50.0},
    )  # fmt: skip
    assert code == 0
    runs = tmp_path / "runs" / "synthetic-fake-zero_shot-M"
    assert len(list(runs.glob("*.json"))) == 2 and (runs / "telemetry.jsonl").exists()
    summary = json.loads((tmp_path / "summary-synthetic-fake-zero_shot-M-all.json").read_text(encoding="utf-8"))
    assert (summary["documents"], summary["dataset"], summary["split"]) == (2, "synthetic", "validation")
    for key in ("config_hash", "prompt_fingerprint", "model_revision", "library_versions", "git_head", "command", "seeds", "gpu_state", "peak_rss_mib"):
        assert key in summary, key
    expected = bench.config_hash(bench.build_config_parts("fake/model@00000000", bench.prompt_fingerprint([]), BUDGETS["M"], "zero_shot", "synthetic"))
    assert summary["config_hash"] == expected
    assert summary["library_versions"]["torch"].startswith("2.14.1")
