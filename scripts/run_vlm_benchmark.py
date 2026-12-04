"""Phase 03 benchmark runner (design D12 to D14 and D18, plan Task 12).

Usage (from the repository root):
  LedgerLens\\Scripts\\python.exe scripts\\run_vlm_benchmark.py --dataset synthetic --model qwen3.5-4b --mode zero_shot --budget M --subset all
  LedgerLens\\Scripts\\python.exe scripts\\run_vlm_benchmark.py --dataset fatura --model qwen3.5-4b --mode few_shot --budget M --subset screening

Only the validation split is read; any other split exits with code 2. Truth builders, loaders and the
scorer are the phase 02 ones. A document that does not end in a valid reply (invalid after the retry,
unavailable, or an ingestion error) scores as an empty prediction, as ingestion failures did in phase 02.
Each document's record is written atomically as soon as it finishes; a rerun skips records that parse, are
marked complete and carry the same configuration hash, so a killed run resumes with the same command.
Five unavailable results in a row (out of memory, no CUDA, a runtime error) stop the run with exit code 3;
an invalid reply never does. Outputs go to artifacts/phase03/ (git-ignored):
  runs/<dataset>-<model>-<mode>-<budget>/<document_id>.json and telemetry.jsonl
  summary-<dataset>-<model>-<mode>-<budget>-<subset>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

for _name, _value in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("USE_HUB_KERNELS", "NO"),
):
    os.environ[_name] = _value  # forced before transformers is imported: runs are offline

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _path in (SCRIPTS_DIR, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import psutil  # noqa: E402
import run_baseline  # noqa: E402
import torch  # noqa: E402
import vlm_common  # noqa: E402
from vlm_common import BenchDocument  # noqa: E402

from ledgerlens.eval.scorer import score_header, score_lines, summarise  # noqa: E402
from ledgerlens.ingest.errors import IngestError  # noqa: E402
from ledgerlens.vlm.pins import load_pins  # noqa: E402
from ledgerlens.vlm.prompts import EXEMPLAR_SEED, prompt_fingerprint  # noqa: E402
from ledgerlens.vlm.route import extract_document  # noqa: E402
from ledgerlens.vlm.runtime import BUDGETS, MAX_NEW_TOKENS, MAX_TIME_S, PixelBudget, VlmRuntime, VlmUnavailable  # noqa: E402

ARTIFACTS = PROJECT_ROOT / "artifacts" / "phase03"
PINS_PATH = PROJECT_ROOT / "configs" / "vlm_candidates.json"
MODELS_DIR = PROJECT_ROOT / "models" / "vlm"
SCREENING_MANIFEST = PROJECT_ROOT / "manifests" / "index" / "phase03_fatura_screening.jsonl"
STOP_AFTER = 5
INFRA_REASONS = frozenset({"cuda_oom", "no_cuda", "runtime_error"})
TELEMETRY_EVERY = 25
LIBRARIES = ("torch", "transformers", "huggingface_hub", "peft", "pillow", "pydantic", "numpy", "scipy", "psutil")


@dataclass(frozen=True)
class RunResult:
    code: int
    records: list[dict]
    peak_rss_bytes: int
    executed: int


# ---- configuration, selection, records ----


def build_config_parts(revision: str, fingerprint: str, budget: PixelBudget, mode: str, dataset: str) -> dict:
    """Everything that changes what a run measures. The subset is deliberately not part of it."""
    return {
        "model_revision": revision,
        "prompt_fingerprint": fingerprint,
        "mode": mode,
        "dataset": dataset,
        "budget": {"name": budget.name, "min_pixels": budget.min_pixels, "max_pixels": budget.max_pixels},
        "decoding": {
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_time_s": MAX_TIME_S,
            "seed": 0,
            "enable_thinking": False,
        },
    }


def config_hash(parts: Mapping[str, object]) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def select_documents(dataset: str, subset: str, limit: int | None) -> list[BenchDocument]:
    documents = vlm_common.load_documents(dataset, vlm_common.BENCHMARK_SPLIT, vlm_common.BENCHMARK_SPLIT)
    if dataset == "fatura" and subset != "all":
        screening = {row["document_id"] for row in run_baseline._read_index(SCREENING_MANIFEST)}
        documents = [d for d in documents if (d.id in screening) == (subset == "screening")]
    return documents[:limit] if limit else documents


def record_is_complete(path: Path, expected_hash: str) -> bool:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("complete") is True and data.get("config_hash") == expected_hash


def write_record(path: Path, record: dict) -> None:
    """Write to a temporary file, then replace: a killed process never leaves a partial record."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


# ---- one document ----


def run_document(
    document: BenchDocument,
    runtime,
    exemplars: Sequence,
    work_root: Path,
    data_root: Path,
    chash: str,
    cold: bool,
    device_total_bytes: int | None,
) -> dict:
    work = Path(work_root) / document.id
    status, failure_code, attempts, first_valid = "ingest_error", None, 0, False
    raw_texts: tuple[str, ...] = ()
    generations: tuple = ()
    prediction = run_baseline._empty_prediction(document.id)
    begin = time.perf_counter()
    try:
        result = extract_document(document.source, data_root, work, runtime, exemplars)
        status, failure_code, attempts, first_valid = result.status, result.failure_code, result.attempts, result.first_attempt_valid
        raw_texts, generations = result.raw_texts, result.generations
        if result.status == "ok":
            prediction = result.document
    except IngestError as exc:
        failure_code = exc.code.value
    finally:
        shutil.rmtree(work, ignore_errors=True)
    seconds = time.perf_counter() - begin

    peak_reserved = max((g.peak_reserved_bytes for g in generations), default=0)
    return {
        "id": document.id,
        "config_hash": chash,
        "complete": True,
        "status": status,
        "attempts": attempts,
        "first_attempt_valid": first_valid,
        "failure_code": failure_code,
        "raw_texts": list(raw_texts),
        "truncated_attempts": sum(1 for g in generations if g.truncated),
        "outcomes": score_header(prediction.header, document.truth_header),
        "lines": score_lines(prediction.lines, document.truth_lines) if document.dataset == "synthetic" else None,
        "kind_truth": document.truth_kind,
        "kind_pred": prediction.kind,
        "tokens": {
            "input": sum(g.input_tokens for g in generations),
            "image": sum(g.image_tokens for g in generations),
            "output": sum(g.output_tokens for g in generations),
        },
        "seconds_total": round(seconds, 4),
        "cold": cold,
        "peak_allocated_bytes": max((g.peak_allocated_bytes for g in generations), default=0),
        "peak_reserved_bytes": peak_reserved,
        "spilled": device_total_bytes is not None and peak_reserved > device_total_bytes,
        "pages": document.pages,
        "template": document.template,
        "scenario_labels": list(document.scenario_labels),
    }


# ---- the run ----


def run_benchmark(
    documents: Sequence[BenchDocument],
    runtime,
    runs_dir: Path,
    config_hash_value: str,
    exemplars: Sequence = (),
    sampler: Callable[[], dict] = vlm_common.gpu_sample,
    work_root: Path | None = None,
    data_root: Path = run_baseline.DATA,
    device_total_bytes: int | None = None,
) -> RunResult:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(work_root) if work_root else runs_dir.parent / "work" / runs_dir.name
    work_root.mkdir(parents=True, exist_ok=True)
    telemetry = runs_dir / "telemetry.jsonl"
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    records: list[dict] = []
    executed = 0
    unavailable_in_a_row = 0

    def sample(tag: str) -> None:
        line = {"t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "executed": executed, "tag": tag, **sampler()}
        with telemetry.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")

    sample("start")
    for document in documents:
        path = runs_dir / f"{document.id}.json"
        if record_is_complete(path, config_hash_value):
            records.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        record = run_document(document, runtime, exemplars, work_root, data_root, config_hash_value, executed == 0, device_total_bytes)
        write_record(path, record)
        records.append(record)
        executed += 1
        peak_rss = max(peak_rss, process.memory_info().rss)
        if executed % TELEMETRY_EVERY == 0:
            sample("progress")
        if record["status"] == "unavailable" and record["failure_code"] in INFRA_REASONS:
            unavailable_in_a_row += 1
        else:
            unavailable_in_a_row = 0
        if unavailable_in_a_row >= STOP_AFTER:
            print(f"stopping: {STOP_AFTER} unavailable results in a row ({record['failure_code']})", file=sys.stderr)
            sample("stopped")
            return RunResult(3, records, peak_rss, executed)
    sample("end")
    return RunResult(0, records, peak_rss, executed)


# ---- the summary ----


def _percentile(ordered: Sequence[float], fraction: float) -> float | None:
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))] if ordered else None


def _line_summary(records: Sequence[dict]) -> dict:
    tp = sum(r["lines"]["tp"] for r in records)
    fp = sum(r["lines"]["fp"] for r in records)
    fn = sum(r["lines"]["fn"] for r in records)
    right = sum(round(r["lines"]["field_accuracy"] * r["lines"]["tp"]) for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "documents": len(records), "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        "f1": f1, "field_accuracy": right / tp if tp else 0.0,
    }  # fmt: skip


def summarise_records(records: Sequence[dict], documents: Sequence[BenchDocument]) -> dict:
    by_id = {document.id: document for document in documents}
    line_records = [r for r in records if r["lines"] is not None]
    priced = [r for r in line_records if vlm_common.is_priced_document(by_id[r["id"]])]
    kinds = Counter((r["kind_truth"], r["kind_pred"]) for r in records)
    labelled = [r for r in records if r["kind_pred"] != "unknown"]
    per_page = [(r["seconds_total"] / max(r["pages"], 1), r["cold"]) for r in records]
    warm = sorted(seconds for seconds, cold in per_page if not cold)
    cold_values = [seconds for seconds, cold in per_page if cold]
    return {
        "documents": len(records),
        "header": summarise([r["outcomes"] for r in records]),
        "lines": _line_summary(line_records) if line_records else None,
        "lines_priced": _line_summary(priced) if line_records else None,
        "classification": {
            "labelled": len(labelled),
            "accuracy_on_labelled": sum(r["kind_pred"] == r["kind_truth"] for r in labelled) / len(labelled) if labelled else 0.0,
            "abstention_rate": (len(records) - len(labelled)) / len(records) if records else 0.0,
            "confusion": {f"{truth}->{pred}": count for (truth, pred), count in sorted(kinds.items())},
        },
        "validity": {
            "first_attempt_valid": sum(r["first_attempt_valid"] for r in records),
            "final_valid": sum(r["status"] == "ok" for r in records),
            "truncated": sum(r["truncated_attempts"] for r in records),
            "retried": sum(r["attempts"] >= 2 for r in records),
            "invalid_after_retry": sum(r["status"] == "invalid" for r in records),
            "unavailable": sum(r["status"] == "unavailable" for r in records),
            "ingest_error": sum(r["status"] == "ingest_error" for r in records),
        },
        "tokens": {key: sum(r["tokens"][key] for r in records) for key in ("input", "image", "output")},
        "latency": {
            "cold_s": sum(cold_values) / len(cold_values) if cold_values else None,
            "warm_p50_s": _percentile(warm, 0.50),
            "warm_p95_s": _percentile(warm, 0.95),
        },
        "memory": {
            "peak_allocated_mib": round(max((r["peak_allocated_bytes"] for r in records), default=0) / 2**20, 1),
            "peak_reserved_mib": round(max((r["peak_reserved_bytes"] for r in records), default=0) / 2**20, 1),
            "device_total_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1) if torch.cuda.is_available() else None,
            "spilled_documents": sum(r["spilled"] for r in records),
        },
        "localisation": {"available": False},
    }


# ---- the command ----


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _versions() -> dict:
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def main(argv: Sequence[str] | None = None, runtime=None, sampler: Callable[[], dict] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="candidate name, for example qwen3.5-4b")
    parser.add_argument("--mode", choices=("zero_shot", "few_shot"), required=True)
    parser.add_argument("--budget", choices=sorted(BUDGETS), required=True)
    parser.add_argument("--dataset", choices=("synthetic", "fatura"), required=True)
    parser.add_argument("--subset", choices=("all", "screening", "non_screening"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", default=vlm_common.BENCHMARK_SPLIT)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)

    vlm_common.require_split(args.split, vlm_common.BENCHMARK_SPLIT)
    if args.dataset == "synthetic" and args.subset != "all":
        print("refused: the synthetic set has no screening subset; every synthetic document is in screening", file=sys.stderr)
        return 2
    started = time.perf_counter()
    documents = select_documents(args.dataset, args.subset, args.limit)

    pin = None
    if runtime is None:
        pin = load_pins(PINS_PATH)[args.model]
        runtime = VlmRuntime.load(MODELS_DIR / args.model, BUDGETS[args.budget], pin)
        if isinstance(runtime, VlmUnavailable):
            print(f"FAILED: the model did not load: {runtime.reason}: {runtime.detail}", file=sys.stderr)
            return 3
    exemplars = vlm_common.build_exemplars(args.artifacts_dir / "work" / "exemplars") if args.mode == "few_shot" else ()
    fingerprint = prompt_fingerprint([e.document_id for e in exemplars])
    parts = build_config_parts(pin.revision if pin else runtime.model_revision, fingerprint, BUDGETS[args.budget], args.mode, args.dataset)
    chash = config_hash(parts)

    run_name = f"{args.dataset}-{args.model}-{args.mode}-{args.budget}"
    sampler = sampler or vlm_common.gpu_sample
    device_total = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
    gpu_start = sampler()
    result = run_benchmark(
        documents, runtime, args.artifacts_dir / "runs" / run_name, chash, exemplars, sampler,
        work_root=args.artifacts_dir / "work" / run_name, device_total_bytes=device_total,
    )  # fmt: skip
    if result.code != 0:
        return result.code

    summary = summarise_records(result.records, documents)
    summary.update(
        {
            "dataset": args.dataset,
            "split": vlm_common.BENCHMARK_SPLIT,
            "subset": args.subset,
            "model": args.model,
            "mode": args.mode,
            "budget": args.budget,
            "model_repo": pin.repo_id if pin else None,
            "model_revision": pin.revision if pin else runtime.model_revision,
            "model_files": {item.filename: item.sha256 for item in pin.files} if pin else None,
            "library_versions": _versions(),
            "prompt_fingerprint": fingerprint,
            "exemplar_ids": [e.document_id for e in exemplars],
            "config_hash": chash,
            "config": parts,
            "seeds": {"exemplars": EXEMPLAR_SEED, "generation": 0, "screening_subset": 0},
            "subset_file_sha256": hashlib.sha256(SCREENING_MANIFEST.read_bytes()).hexdigest()
            if args.dataset == "fatura" and args.subset != "all" else None,
            "git_head": _git("rev-parse", "HEAD"),
            "git_dirty_files": len([line for line in _git("status", "--porcelain").splitlines() if line]),
            "gpu_state": {"start": gpu_start, "end": sampler()},
            "peak_rss_mib": round(result.peak_rss_bytes / 2**20, 1),
            "executed_in_this_process": result.executed,
            "wall_seconds": round(time.perf_counter() - started, 2),
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
        }
    )  # fmt: skip
    summary_path = args.artifacts_dir / f"summary-{run_name}-{args.subset}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"wrote {summary_path} ({len(result.records)} documents, {result.executed} executed in this process)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
