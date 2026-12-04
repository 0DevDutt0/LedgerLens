"""Phase 03 selection and report tables (design D14 and D15 with amendment A1; plan Task 13).

Usage (from the repository root):
  LedgerLens\\Scripts\\python.exe scripts\\summarise_phase03.py                 (ranking from the screening runs)
  LedgerLens\\Scripts\\python.exe scripts\\summarise_phase03.py --stage final   (also reads the fit-probe files)

Reads artifacts/phase03/runs/<dataset>-<model>-<mode>-<budget>/ (the runner's per-document records) and the
saved phase 02 records in artifacts/phase02/runs/. Writes artifacts/phase03/selection.json and
artifacts/phase03/report-tables.md. The phase 02 baselines are re-summarised from their saved per-document
outcomes over exactly the documents each comparison covers; no phase 02 run is repeated. VLM runs and
baselines go through the same summarise_records code. Only validation documents are read.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import re
import sys
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _path in (SCRIPTS_DIR, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_baseline  # noqa: E402
import run_vlm_benchmark as bench  # noqa: E402
import vlm_common  # noqa: E402
from vlm_common import BenchDocument  # noqa: E402

from ledgerlens.domain.values import FieldState  # noqa: E402
from ledgerlens.eval.bootstrap import counts_from_outcomes, micro_f1_from_counts, paired_bootstrap_difference  # noqa: E402
from ledgerlens.vlm.mapping import read_currency  # noqa: E402
from ledgerlens.vlm.parse import VlmParseError, parse_output  # noqa: E402
from ledgerlens.vlm.selection import ConfigScore, choose, partition, rank, score_of, size_billion_of, best_mode_per_model  # noqa: E402

ARTIFACTS = PROJECT_ROOT / "artifacts" / "phase03"
PHASE02_RUNS = PROJECT_ROOT / "artifacts" / "phase02" / "runs"
RUN_NAME = re.compile(r"^(?P<dataset>synthetic|fatura)-(?P<model>.+)-(?P<mode>zero_shot|few_shot)-(?P<budget>[SML])$")


# ---- records ----


def load_records(run_dir: Path, ids: Collection[str] | None = None) -> list[dict]:
    """The complete per-document records of a run folder, sorted by id, optionally limited to some ids."""
    records = []
    for path in Path(run_dir).glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("complete") is not False and "id" in record and "outcomes" in record:
            if ids is None or record["id"] in ids:
                records.append(record)
    return sorted(records, key=lambda record: record["id"])


def phase02_as_records(records: Sequence[dict], documents: Sequence[BenchDocument]) -> list[dict]:
    """Saved phase 02 records in the phase 03 record shape, so the same summarise_records code applies."""
    by_id = {document.id: document for document in documents}
    adapted = []
    for record in records:
        document = by_id[record["id"]]
        failed = record["error"] is not None
        adapted.append(
            {
                "id": record["id"], "status": "ingest_error" if failed else "ok", "attempts": 1,
                "first_attempt_valid": not failed, "failure_code": record["error"], "truncated_attempts": 0,
                "outcomes": record["outcomes"], "lines": record["lines"],
                "kind_truth": record["truth_kind"], "kind_pred": record["predicted_kind"],
                "tokens": {"input": 0, "image": 0, "output": 0}, "seconds_total": record["seconds"], "cold": False,
                "peak_allocated_bytes": 0, "peak_reserved_bytes": 0, "spilled": False, "pages": record["pages"],
                "template": document.template, "scenario_labels": list(document.scenario_labels),
            }
        )  # fmt: skip
    return adapted


# ---- measures ----


def currency_audit(records: Sequence[dict]) -> dict:
    """On documents labelled ambiguous_currency: how often the model returned a definite currency anyway."""
    ambiguous = [r for r in records if "ambiguous_currency" in r.get("scenario_labels", [])]
    definite = no_currency = no_reply = 0
    for record in ambiguous:
        if record["status"] != "ok":
            no_reply += 1
            continue
        try:
            output = parse_output(record["raw_texts"][-1])
        except VlmParseError:
            no_reply += 1
            continue
        if read_currency(output.currency).state is FieldState.PRESENT:
            definite += 1
        else:
            no_currency += 1
    return {"documents": len(ambiguous), "definite_currency": definite, "no_currency": no_currency, "no_valid_reply": no_reply}


def group_micro_f1(records: Sequence[dict], key: Callable[[dict], str]) -> dict[str, float]:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(key(record), []).append(record["outcomes"])
    return {name: micro_f1_from_counts(counts_from_outcomes(outcomes)) for name, outcomes in sorted(groups.items())}


def paired_comparison(records_a: Sequence[dict], records_b: Sequence[dict], resamples: int = 2000) -> dict:
    """Micro-F1 of a and b over the documents both cover, and the paired bootstrap of the difference."""
    by_a = {r["id"]: r for r in records_a}
    by_b = {r["id"]: r for r in records_b}
    ids = sorted(set(by_a) & set(by_b))
    counts_a = counts_from_outcomes([by_a[i]["outcomes"] for i in ids])
    counts_b = counts_from_outcomes([by_b[i]["outcomes"] for i in ids])
    mean, low, high = paired_bootstrap_difference(counts_a, counts_b, resamples=resamples)
    return {
        "documents": len(ids), "f1_a": micro_f1_from_counts(counts_a), "f1_b": micro_f1_from_counts(counts_b),
        "mean_difference": mean, "ci_low": low, "ci_high": high,
    }  # fmt: skip


def _warm_p50(records: Sequence[dict]) -> float:
    warm = sorted(r["seconds_total"] / max(r["pages"], 1) for r in records if not r["cold"])
    return warm[min(len(warm) - 1, int(0.5 * len(warm)))] if warm else 0.0


def build_config_score(
    model: str,
    mode: str,
    budget: str,
    synthetic_records: Sequence[dict],
    fatura_records: Sequence[dict],
    synthetic_docs: Sequence[BenchDocument],
    screening_docs: Sequence[BenchDocument],
    screening_ids: Collection[str],
) -> ConfigScore:
    """The three selection numbers from the screening documents only (design D15 with amendment A1)."""
    synthetic_ids = {d.id for d in synthetic_docs}
    synthetic = [r for r in synthetic_records if r["id"] in synthetic_ids]
    fatura = [r for r in fatura_records if r["id"] in screening_ids]
    reason = None
    if len(synthetic) < len(synthetic_docs) or len(fatura) < len(screening_docs):
        reason = (
            f"incomplete run: {len(synthetic)} of {len(synthetic_docs)} synthetic and "
            f"{len(fatura)} of {len(screening_docs)} FATURA screening documents"
        )
    elif not any(r["status"] == "ok" for r in synthetic + fatura):
        reason = "no valid reply on any document"
    synthetic_summary = bench.summarise_records(synthetic, synthetic_docs) if synthetic else None
    fatura_summary = bench.summarise_records(fatura, screening_docs) if fatura else None
    priced = synthetic_summary["lines_priced"] if synthetic_summary else None
    return ConfigScore(
        model=model,
        size_billion=size_billion_of(model),
        mode=mode,
        budget=budget,
        synthetic_header_f1=synthetic_summary["header"]["micro"]["f1"] if synthetic_summary else 0.0,
        synthetic_priced_line_f1=priced["f1"] if priced else 0.0,
        fatura_header_f1=fatura_summary["header"]["micro"]["f1"] if fatura_summary else 0.0,
        warm_p50_s=_warm_p50(synthetic + fatura),
        ineligible_reason=reason,
    )


# ---- the report ----


def _f(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _comparison_row(system: str, subset: str, summary: dict) -> list:
    micro = summary["header"]["micro"]
    lines = summary["lines"]["f1"] if summary["lines"] else None
    priced = summary["lines_priced"]["f1"] if summary["lines_priced"] else None
    return [
        system, subset, summary["documents"], _f(micro["precision"]), _f(micro["recall"]), _f(micro["f1"]),
        _f(lines), _f(priced), f"{summary['classification']['abstention_rate']:.1%}", _f(summary["latency"]["warm_p50_s"], 2),
    ]  # fmt: skip


def render_report(report: dict) -> str:
    out = ["# Phase 03 report tables (generated; numbers only)", "", f"Generated {report['generated_at_utc']}, stage {report['stage']}.", ""]
    out += ["## Configuration scores (screening documents)", ""]
    out.append(_table(
        ["Model", "Mode", "Budget", "Synthetic header F1", "Synthetic priced-line F1", "FATURA-subset header F1", "Score", "Warm p50 s/page", "First-attempt valid", "Status"],
        [[c["model"], c["mode"], c["budget"], _f(c["synthetic_header_f1"]), _f(c["synthetic_priced_line_f1"]), _f(c["fatura_header_f1"]),
          _f(c["score"]), _f(c["warm_p50_s"], 2), _f(c["first_attempt_valid_rate"]), c["status"]] for c in report["configs"]],
    ))  # fmt: skip
    out += ["", "## Ranking and selection", ""]
    out.append(_table(["Rank", "Model", "Mode", "Budget", "Score", "Note"],
                      [[i + 1, c["model"], c["mode"], c["budget"], _f(c["score"]), c.get("note") or ""] for i, c in enumerate(report["ranking"])]))  # fmt: skip
    out += ["", "Ineligible: " + ("; ".join(f"{c['model']} {c['mode']} ({c['ineligible_reason']})" for c in report["ineligible"]) or "none"), ""]
    out.append(f"Fit probes: {report['probes'] or 'not read at this stage'}")
    out.append(f"Primary: {report['primary']['model'] if report['primary'] else 'not chosen'}; fallback: {report['fallback']['model'] if report['fallback'] else 'not chosen'}")
    if report.get("comparison"):
        out += ["", "## Comparison on the same documents (synthetic results are selection-set numbers and run optimistic)", ""]
        out.append(_table(["System", "Documents", "Count", "Header P", "Header R", "Header F1", "Line F1 (all)", "Priced-line F1", "Abstention", "Warm p50 s/page"], report["comparison"]))
        out += ["", "The OCR and native baselines are the untuned phase 02 system, re-summarised from saved outcomes.", ""]
    if report.get("bootstrap"):
        out += ["## Differences with a paired bootstrap (documents inside a template are correlated, so the interval is too narrow)", ""]
        out.append(_table(["Comparison", "Documents", "F1 A", "F1 B", "Mean difference", "95% interval"],
                          [[b["name"], b["documents"], _f(b["f1_a"]), _f(b["f1_b"]), _f(b["mean_difference"]), f"{_f(b['ci_low'])} to {_f(b['ci_high'])}"] for b in report["bootstrap"]]))  # fmt: skip
    for title, key in (("Header micro-F1 per FATURA template", "per_template"), ("Header micro-F1 per synthetic document kind", "per_kind")):
        if report.get(key):
            out += ["", f"## {title}", ""]
            out.append(_table(["Group", *report[key]["systems"]], [[g, *[_f(report[key]["values"][s].get(g)) for s in report[key]["systems"]]] for g in report[key]["groups"]]))
    out += ["", "## Currency audit (synthetic documents labelled ambiguous_currency)", ""]
    out.append(_table(["Model", "Mode", "Documents", "Definite currency", "No currency", "No valid reply"],
                      [[a["model"], a["mode"], a["documents"], a["definite_currency"], a["no_currency"], a["no_valid_reply"]] for a in report["currency_audit"]]))  # fmt: skip
    out += ["", "## Validity, tokens and memory per configuration (synthetic plus FATURA screening)", ""]
    out.append(_table(["Model", "Mode", "Budget", "Valid first try", "Valid after retry", "Invalid", "Unavailable", "Truncated", "Image tokens", "Output tokens", "Peak reserved MiB", "Spilled"],
                      [[c["model"], c["mode"], c["budget"], c["validity"]["first_attempt_valid"], c["validity"]["final_valid"], c["validity"]["invalid_after_retry"],
                        c["validity"]["unavailable"], c["validity"]["truncated"], c["tokens"]["image"], c["tokens"]["output"], c["memory"]["peak_reserved_mib"], c["memory"]["spilled_documents"]] for c in report["configs"]]))  # fmt: skip
    return "\n".join(out) + "\n"


# ---- the summary ----


def _discover(artifacts_dir: Path) -> dict[tuple[str, str, str], dict[str, Path]]:
    found: dict[tuple[str, str, str], dict[str, Path]] = {}
    for run_dir in sorted((Path(artifacts_dir) / "runs").glob("*")):
        match = RUN_NAME.match(run_dir.name)
        if match and run_dir.is_dir():
            found.setdefault((match["model"], match["mode"], match["budget"]), {})[match["dataset"]] = run_dir
    return found


def _read_probes(artifacts_dir: Path, models: Sequence[str]) -> dict[str, bool]:
    probes = {}
    for model in models:
        path = Path(artifacts_dir) / f"fit-probe-{model}.json"
        if path.exists():
            probes[model] = bool(json.loads(path.read_text(encoding="utf-8")).get("passes"))
    return probes


def run_summary(
    artifacts_dir: Path,
    phase02_dir: Path,
    synthetic_docs: Sequence[BenchDocument],
    fatura_docs: Sequence[BenchDocument],
    screening_ids: Collection[str],
    stage: str = "screening",
    resamples: int = 2000,
) -> dict:
    artifacts_dir, phase02_dir = Path(artifacts_dir), Path(phase02_dir)
    screening_docs = [d for d in fatura_docs if d.id in screening_ids]
    rest_docs = [d for d in fatura_docs if d.id not in screening_ids]
    synthetic_ids = {d.id for d in synthetic_docs}

    scores, details, records_of = [], {}, {}
    for (model, mode, budget), dirs in _discover(artifacts_dir).items():
        if "synthetic" not in dirs or "fatura" not in dirs:
            missing = "synthetic" if "synthetic" not in dirs else "FATURA"
            scores.append(ConfigScore(model, size_billion_of(model), mode, budget, 0.0, 0.0, 0.0, 0.0, f"no {missing} run"))
            continue
        synthetic_records = load_records(dirs["synthetic"], synthetic_ids)
        fatura_records = load_records(dirs["fatura"], {d.id for d in fatura_docs})
        score = build_config_score(model, mode, budget, synthetic_records, fatura_records, synthetic_docs, screening_docs, screening_ids)
        scores.append(score)
        covered = synthetic_records + [r for r in fatura_records if r["id"] in screening_ids]
        by_doc = {d.id: d for d in [*synthetic_docs, *fatura_docs]}
        summary = bench.summarise_records(covered, [by_doc[r["id"]] for r in covered]) if covered else None
        details[(model, mode, budget)] = {
            "first_attempt_valid_rate": (summary["validity"]["first_attempt_valid"] / len(covered)) if covered else 0.0,
            "validity": summary["validity"] if summary else {k: 0 for k in ("first_attempt_valid", "final_valid", "invalid_after_retry", "unavailable", "truncated")},
            "tokens": summary["tokens"] if summary else {"image": 0, "output": 0},
            "memory": summary["memory"] if summary else {"peak_reserved_mib": 0, "spilled_documents": 0},
        }
        records_of[(model, mode, budget)] = (synthetic_records, fatura_records)

    ranking = rank(scores)
    _, ineligible = partition(best_mode_per_model(scores))
    probes = _read_probes(artifacts_dir, [c.model for c in ranking]) if stage == "final" else {}
    primary = fallback = None
    if stage == "final":
        primary, fallback = choose(ranking, lambda config: probes.get(config.model, False))

    def as_dict(config: ConfigScore) -> dict:
        data = dataclasses.asdict(config)
        data["score"] = score_of(config)
        return data

    config_rows = []
    for config in sorted(scores, key=lambda c: (c.model, c.mode, c.budget)):
        extra = details.get((config.model, config.mode, config.budget), {})
        row = as_dict(config)
        row.update(extra)
        row["status"] = config.ineligible_reason or "ok"
        row.setdefault("first_attempt_valid_rate", 0.0)
        row.setdefault("validity", {k: 0 for k in ("first_attempt_valid", "final_valid", "invalid_after_retry", "unavailable", "truncated")})
        row.setdefault("tokens", {"image": 0, "output": 0})
        row.setdefault("memory", {"peak_reserved_mib": 0, "spilled_documents": 0})
        config_rows.append(row)

    selection = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "configs": config_rows,
        "ranking": [as_dict(c) for c in ranking],
        "ineligible": [as_dict(c) for c in ineligible],
        "probes": {c.model: probes.get(c.model, "not run") for c in ranking} if stage == "final" else {},
        "primary": as_dict(primary) if primary else None,
        "fallback": as_dict(fallback) if fallback else None,
        "currency_audit": [],
        "comparison": [],
        "bootstrap": [],
    }
    winner = primary or (ranking[0] if ranking else None)
    for config in ranking:
        synthetic_records, _ = records_of[(config.model, config.mode, config.budget)]
        selection["currency_audit"].append({"model": config.model, "mode": config.mode, **currency_audit(synthetic_records)})

    if winner is not None:
        key = (winner.model, winner.mode, winner.budget)
        winner_synthetic, winner_fatura = records_of[key]
        by_doc = {d.id: d for d in [*synthetic_docs, *fatura_docs]}
        label = f"{winner.model} {winner.mode} {winner.budget}"

        def summary_of(records: Sequence[dict]) -> dict:
            return bench.summarise_records(records, [by_doc[r["id"]] for r in records])

        subsets = [("synthetic (all)", winner_synthetic, synthetic_docs), ("FATURA screening", [r for r in winner_fatura if r["id"] in screening_ids], screening_docs)]
        if rest_docs:
            subsets.append(("FATURA not in screening", [r for r in winner_fatura if r["id"] not in screening_ids], rest_docs))
        subsets.append(("FATURA (all covered)", winner_fatura, fatura_docs))
        baselines = {
            "synthetic (all)": [("native baseline", phase02_dir / "synthetic-native"), ("OCR baseline", phase02_dir / "synthetic-ocr")],
            "FATURA screening": [("OCR baseline", phase02_dir / "fatura-ocr")],
            "FATURA not in screening": [("OCR baseline", phase02_dir / "fatura-ocr")],
            "FATURA (all covered)": [("OCR baseline", phase02_dir / "fatura-ocr")],
        }
        per_template: dict[str, dict[str, float]] = {}
        per_kind: dict[str, dict[str, float]] = {}
        for name, records, documents in subsets:
            if not records:
                continue
            ids = {r["id"] for r in records}
            selection["comparison"].append(_comparison_row(label, name, summary_of(records)))
            for baseline_name, directory in baselines[name]:
                if not directory.exists():
                    continue
                adapted = phase02_as_records(load_records(directory, ids), documents)
                if not adapted:
                    continue
                selection["comparison"].append(_comparison_row(baseline_name, name, bench.summarise_records(adapted, documents)))
                comparison = paired_comparison(records, adapted, resamples=resamples)
                selection["bootstrap"].append({"name": f"{label} vs {baseline_name}, {name}", **comparison})
                if name == "FATURA (all covered)":
                    per_template.setdefault(baseline_name, group_micro_f1(adapted, lambda r: r["template"] or "?"))
                if name == "synthetic (all)":
                    per_kind.setdefault(baseline_name, group_micro_f1(adapted, lambda r: r["kind_truth"]))
        per_template[label] = group_micro_f1(winner_fatura, lambda r: r["template"] or "?")
        per_kind[label] = group_micro_f1(winner_synthetic, lambda r: r["kind_truth"])
        if len(ranking) >= 2:
            runner_up = ranking[1] if ranking[0] is winner else ranking[0]
            other_synthetic, other_fatura = records_of[(runner_up.model, runner_up.mode, runner_up.budget)]
            selection["bootstrap"].append(
                {"name": f"{label} vs {runner_up.model} {runner_up.mode} {runner_up.budget}, synthetic (all)", **paired_comparison(winner_synthetic, other_synthetic, resamples=resamples)}
            )
            selection["bootstrap"].append(
                {"name": f"{label} vs {runner_up.model} {runner_up.mode} {runner_up.budget}, FATURA screening", **paired_comparison([r for r in winner_fatura if r["id"] in screening_ids], [r for r in other_fatura if r["id"] in screening_ids], resamples=resamples)}
            )
        selection["per_template"] = {"systems": list(per_template), "values": per_template, "groups": sorted({g for v in per_template.values() for g in v})}
        selection["per_kind"] = {"systems": list(per_kind), "values": per_kind, "groups": sorted({g for v in per_kind.values() for g in v})}

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "selection.json").write_text(json.dumps(selection, indent=2, default=str), encoding="utf-8")
    (artifacts_dir / "report-tables.md").write_text(render_report(selection), encoding="utf-8")
    return selection


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("screening", "final"), default="screening")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--phase02-runs", type=Path, default=PHASE02_RUNS)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    split = vlm_common.BENCHMARK_SPLIT
    synthetic = vlm_common.load_documents("synthetic", split, split)
    fatura = vlm_common.load_documents("fatura", split, split)
    screening_ids = {row["document_id"] for row in run_baseline._read_index(bench.SCREENING_MANIFEST)}
    selection = run_summary(args.artifacts_dir, args.phase02_runs, synthetic, fatura, screening_ids, args.stage, args.resamples)
    ranked = ", ".join(f"{c['model']} {c['mode']} ({c['score']:.3f})" for c in selection["ranking"]) or "no eligible configuration"
    print(f"wrote {args.artifacts_dir / 'selection.json'} and report-tables.md; ranking: {ranked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
