"""Development tooling on the train split only (design D11, D12 and D18; plan Task 15).

Usage (from the repository root):
  LedgerLens\\Scripts\\python.exe scripts\\vlm_dev.py try --model qwen3.5-4b --budget M --n 10
  LedgerLens\\Scripts\\python.exe scripts\\vlm_dev.py pixel-test --model qwen3.5-4b
  LedgerLens\\Scripts\\python.exe scripts\\vlm_dev.py timing --model qwen3.5-4b --mode zero_shot --budget M
  LedgerLens\\Scripts\\python.exe scripts\\vlm_dev.py timing-estimate
  LedgerLens\\Scripts\\python.exe scripts\\vlm_dev.py determinism --model qwen3.5-4b --mode zero_shot --budget M

Every document comes from the train split (the vlm_common loaders refuse anything else); the validation
documents are read only by run_vlm_benchmark.py, after the protocol commit.
  try            raw replies, parse status and header outcomes for K train documents (drafting the instruction)
  pixel-test     the pre-registered pixel-budget test: 30 FATURA and 30 synthetic train documents, budgets S, M and L,
                 zero-shot, the frozen instruction; the budget with the fewest image tokens whose mean header F1
                 is within 0.01 of the best is chosen (design D11). Each finished budget is saved under
                 pixel-test-partial/ and skipped on a rerun (delete that folder to start over).
  timing         10 train documents (5 synthetic starting with the two-page invoice, 5 FATURA): cold and warm
                 latency per page, prefill versus decode (a one-token call), tokens, VRAM
  timing-estimate  reads the timing files and applies rule 6: go at 15 GPU hours or less, else stop and ask; it also
                 fails when any measured input reaches the input token cap
  determinism    the same 10 train documents twice; counts byte-identical replies
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

for _name, _value in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("USE_HUB_KERNELS", "NO"),
):
    os.environ[_name] = _value  # forced before transformers is imported

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _path in (SCRIPTS_DIR, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_baseline  # noqa: E402
import run_vlm_benchmark as bench  # noqa: E402
import torch  # noqa: E402
import vlm_common  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402

from ledgerlens.vlm.pins import load_pins  # noqa: E402
from ledgerlens.vlm.prompts import build_messages, instruction_hash  # noqa: E402
from ledgerlens.vlm.route import prepare_pages  # noqa: E402
from ledgerlens.vlm.runtime import BUDGETS, MAX_INPUT_TOKENS, PixelBudget, VlmRuntime, VlmUnavailable  # noqa: E402

ARTIFACTS = PROJECT_ROOT / "artifacts" / "phase03"
PINS_PATH = PROJECT_ROOT / "configs" / "vlm_candidates.json"
MODELS_DIR = PROJECT_ROOT / "models" / "vlm"
BUDGET_ORDER = "SML"
TOLERANCE = 0.01
GO_HOURS = 15.0
PIXEL_TEST_SAMPLE = 30
SEED = 0


# ---- pure rules ----


def expected_image_tokens(width: int, height: int, budget: PixelBudget, factor: int = 32) -> int:
    """Image tokens for a page of this size at this budget (one token covers factor x factor pixels)."""
    resized_height, resized_width = smart_resize(
        height, width, factor=factor, min_pixels=budget.min_pixels, max_pixels=budget.max_pixels
    )
    return (resized_height // factor) * (resized_width // factor)


def choose_budget(mean_f1: Mapping[str, float], mean_tokens: Mapping[str, float], tolerance: float = TOLERANCE) -> str:
    """The budget with the fewest image tokens whose mean header F1 is within `tolerance` of the best (design D11)."""
    best = max(mean_f1.values())
    within = [name for name, f1 in mean_f1.items() if best - f1 <= tolerance + 1e-9]
    return min(within, key=lambda name: (mean_tokens[name], BUDGET_ORDER.index(name)))


def estimate_gpu_hours(
    p50_by_config: Mapping[str, float], screening_pages: int = 417, remaining_full_pages: int = 1400
) -> float:
    """Screening pages for every configuration, plus the remaining full-FATURA pages at the slowest p50 (rule 6)."""
    screening = sum(screening_pages * p50 for p50 in p50_by_config.values())
    return (screening + remaining_full_pages * max(p50_by_config.values())) / 3600


def timing_decision(timings: Mapping[str, dict], go_hours: float = GO_HOURS, input_cap: int = MAX_INPUT_TOKENS) -> dict:
    hours = estimate_gpu_hours({name: t["warm_p50_s_per_page"] for name, t in timings.items()})
    violations = sorted(name for name, t in timings.items() if t["max_input_tokens"] >= input_cap)
    within = hours <= go_hours
    return {
        "estimate_gpu_hours": round(hours, 2),
        "within_budget": within,
        "input_cap_violations": violations,
        "decision": "go" if within and not violations else "stop",
    }


# ---- documents (train split only) ----


def pixel_test_documents(n: int = PIXEL_TEST_SAMPLE) -> dict[str, list]:
    return {
        "fatura": vlm_common.draw_train_sample("fatura", n, SEED),
        "synthetic": vlm_common.draw_train_sample("synthetic", n, SEED),
    }


def timing_documents(n_synthetic: int, n_fatura: int) -> list:
    """The timing and determinism documents: the first two-page invoice, other synthetic documents, then FATURA ones."""
    synthetic: list = []
    if n_synthetic:
        two_page = vlm_common.first_two_page_train_invoice()
        others = [d for d in vlm_common.draw_train_sample("synthetic", n_synthetic + 1, SEED) if d.id != two_page.id]
        synthetic = [two_page, *others[: n_synthetic - 1]]
    return synthetic + (vlm_common.draw_train_sample("fatura", n_fatura, SEED) if n_fatura else [])


# ---- helpers ----


def _load_runtime(model: str, budget: str) -> VlmRuntime:
    pin = load_pins(PINS_PATH)[model]
    runtime = VlmRuntime.load(MODELS_DIR / model, BUDGETS[budget], pin)
    if isinstance(runtime, VlmUnavailable):
        print(f"FAILED: the model did not load: {runtime.reason}: {runtime.detail}", file=sys.stderr)
        raise SystemExit(3)
    return runtime


def _exemplars(mode: str, work: Path) -> tuple:
    return vlm_common.build_exemplars(work / "exemplars") if mode == "few_shot" else ()


def _git_head() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _median(values: Sequence[float]) -> float | None:
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))] if ordered else None


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


# ---- subcommands ----


def cmd_try(args: argparse.Namespace) -> int:
    work = args.artifacts_dir / "work" / "dev"
    exemplars = _exemplars(args.mode, work)
    datasets = ("synthetic", "fatura") if args.dataset == "both" else (args.dataset,)
    documents = [d for name in datasets for d in vlm_common.draw_train_sample(name, args.n, args.seed)]
    runtime = _load_runtime(args.model, args.budget)
    records = []
    for index, document in enumerate(documents):
        record = bench.run_document(document, runtime, exemplars, work, run_baseline.DATA, "dev", index == 0, None)
        records.append(record)
        print(
            f"{document.id}: status {record['status']}, attempts {record['attempts']}, "
            f"first-attempt valid {record['first_attempt_valid']}, failure {record['failure_code']}"
        )
        print("   reply:", (record["raw_texts"][-1][:1200] if record["raw_texts"] else "(none)").replace("\n", " "))
        print("   outcomes:", dict(Counter(record["outcomes"].values())))
    summary = bench.summarise_records(records, documents)
    micro = summary["header"]["micro"]
    print(
        f"valid on the first attempt {summary['validity']['first_attempt_valid']}/{len(records)}; "
        f"header precision {micro['precision']:.3f} recall {micro['recall']:.3f} F1 {micro['f1']:.3f}"
    )
    _write(args.artifacts_dir / "dev" / f"try-{args.model}-{args.mode}-{args.budget}.json", {"records": records, "summary": summary})
    return 0


def save_partial(path: Path, model: str, sample: int, instruction: str, budget: str, result: dict) -> None:
    """One finished budget of the pixel test, kept so that a killed run does not repeat it."""
    _write(path, {"model": model, "sample": sample, "instruction_hash": instruction, "budget": budget, "result": result})


def read_partial(path: Path, model: str, sample: int, instruction: str, budget: str) -> dict | None:
    """The stored result of a finished budget, or None unless it came from the same model, sample, instruction and budget."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # missing, or half written by a killed run
    if not isinstance(stored, dict):
        return None
    same = (stored.get("model"), stored.get("sample"), stored.get("instruction_hash"), stored.get("budget")) == (
        model, sample, instruction, budget
    )  # fmt: skip
    return stored.get("result") if same else None


def cmd_pixel_test(args: argparse.Namespace) -> int:
    work = args.artifacts_dir / "work" / "dev"
    documents = pixel_test_documents(args.sample)
    results: dict[str, dict] = {}
    reused: list[str] = []
    instruction = instruction_hash()
    for name in BUDGET_ORDER:
        partial = args.artifacts_dir / "pixel-test-partial" / f"{name}.json"
        stored = read_partial(partial, args.model, args.sample, instruction, name)
        if stored is not None:
            results[name] = stored
            reused.append(name)
            print(f"budget {name}: reused from an earlier run ({partial.name})")
            continue
        runtime = _load_runtime(args.model, name)
        samples = {}
        for dataset, docs in documents.items():
            records = [
                bench.run_document(d, runtime, (), work, run_baseline.DATA, "dev", index == 0 and dataset == "synthetic", None)
                for index, d in enumerate(docs)
            ]
            samples[dataset] = (records, bench.summarise_records(records, docs))
        attempts = sum(r["attempts"] for records, _ in samples.values() for r in records)
        image_tokens = sum(r["tokens"]["image"] for records, _ in samples.values() for r in records)
        f1 = {d: samples[d][1]["header"]["micro"]["f1"] for d in samples}
        results[name] = {
            "f1_synthetic": f1["synthetic"],
            "f1_fatura": f1["fatura"],
            "mean_f1": (f1["synthetic"] + f1["fatura"]) / 2,
            "mean_image_tokens_per_attempt": image_tokens / attempts if attempts else 0.0,
            "validity": {d: samples[d][1]["validity"] for d in samples},
        }
        save_partial(partial, args.model, args.sample, instruction, name, results[name])
        print(f"budget {name}: mean F1 {results[name]['mean_f1']:.3f}, {results[name]['mean_image_tokens_per_attempt']:.0f} image tokens per attempt")
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
    decision = choose_budget(
        {n: r["mean_f1"] for n, r in results.items()}, {n: r["mean_image_tokens_per_attempt"] for n, r in results.items()}
    )
    _write(
        args.artifacts_dir / "pixel-test.json",
        {
            "model": args.model, "mode": "zero_shot", "instruction_hash": instruction_hash(), "sample": args.sample,
            "sample_requested": args.sample, "seed": SEED, "rule": "fewest image tokens whose mean header F1 is within 0.01 of the best", "results": results,
            "decision": decision, "resumed_budgets": reused, "git_head": _git_head(), "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        },
    )  # fmt: skip
    print(f"decision: budget {decision}")
    return 0


def _timed_documents(args: argparse.Namespace) -> tuple[list, tuple, Path]:
    work = args.artifacts_dir / "work" / "dev"
    return timing_documents(args.synthetic, args.fatura), _exemplars(args.mode, work), work


def cmd_timing(args: argparse.Namespace) -> int:
    documents, exemplars, work = _timed_documents(args)
    runtime = _load_runtime(args.model, args.budget)
    rows = []
    for index, document in enumerate(documents):
        _, pages = prepare_pages(document.source, run_baseline.DATA, work / document.id)
        messages = build_messages(pages, exemplars)
        prefill = runtime.generate(messages, max_new_tokens=1)
        full = runtime.generate(messages)
        if isinstance(prefill, VlmUnavailable) or isinstance(full, VlmUnavailable):
            print(f"{document.id}: unavailable", file=sys.stderr)
            rows.append({"id": document.id, "dataset": document.dataset, "pages": document.pages, "unavailable": True, "cold": index == 0})
            continue
        rows.append(
            {
                "id": document.id, "dataset": document.dataset, "pages": document.pages, "cold": index == 0,
                "input_tokens": full.input_tokens, "image_tokens": full.image_tokens, "output_tokens": full.output_tokens,
                "prefill_s": round(prefill.seconds, 4), "total_s": round(full.seconds, 4),
                "decode_s": round(max(full.seconds - prefill.seconds, 0.0), 4), "peak_reserved_bytes": full.peak_reserved_bytes,
            }
        )  # fmt: skip
        print(f"{document.id}: {full.input_tokens} tokens ({full.image_tokens} image), prefill {prefill.seconds:.2f} s, total {full.seconds:.2f} s, {full.output_tokens} output tokens")
    done = [r for r in rows if not r.get("unavailable")]
    warm = [r for r in done if not r["cold"]]
    per_page = [r["total_s"] / max(r["pages"], 1) for r in warm]
    timing = {
        "model": args.model, "mode": args.mode, "budget": args.budget, "documents": rows,
        "cold_s": done[0]["prefill_s"] if done and done[0]["cold"] else None,
        "warm_p50_s_per_page": _percentile(per_page, 0.50), "warm_p95_s_per_page": _percentile(per_page, 0.95),
        "prefill_median_s": _median([r["prefill_s"] for r in warm]), "decode_median_s": _median([r["decode_s"] for r in warm]),
        "max_input_tokens": max((r["input_tokens"] for r in done), default=0),
        "peak_reserved_bytes": max((r["peak_reserved_bytes"] for r in done), default=0),
        "instruction_hash": instruction_hash(), "gpu_state": vlm_common.gpu_sample(), "git_head": _git_head(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }  # fmt: skip
    _write(args.artifacts_dir / f"timing-{args.model}-{args.mode}-{args.budget}.json", timing)
    print(f"warm p50 {timing['warm_p50_s_per_page']} s per page, max input {timing['max_input_tokens']} tokens")
    return 0


def cmd_timing_estimate(args: argparse.Namespace) -> int:
    timings = {}
    for path in sorted(args.artifacts_dir.glob("timing-*.json")):
        if path.name == "timing-estimate.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("warm_p50_s_per_page") is not None:
            timings[path.stem.removeprefix("timing-")] = data
    if not timings:
        print("FAILED: no timing files with a warm p50", file=sys.stderr)
        return 1
    decision = timing_decision(timings)
    decision["configs"] = {name: {"warm_p50_s_per_page": t["warm_p50_s_per_page"], "max_input_tokens": t["max_input_tokens"]} for name, t in timings.items()}
    _write(args.artifacts_dir / "timing-estimate.json", decision)
    print(f"estimate {decision['estimate_gpu_hours']} GPU hours (go at {GO_HOURS:g} or less); input cap violations: {decision['input_cap_violations'] or 'none'}; decision: {decision['decision']}")
    return 0 if decision["decision"] == "go" else 1


def cmd_determinism(args: argparse.Namespace) -> int:
    documents, exemplars, work = _timed_documents(args)
    runtime = _load_runtime(args.model, args.budget)
    identical, differing = 0, []
    for document in documents:
        _, pages = prepare_pages(document.source, run_baseline.DATA, work / document.id)
        messages = build_messages(pages, exemplars)
        first, second = runtime.generate(messages), runtime.generate(messages)
        if not isinstance(first, VlmUnavailable) and not isinstance(second, VlmUnavailable) and first.text == second.text:
            identical += 1
        else:
            differing.append(document.id)
    result = {"model": args.model, "mode": args.mode, "budget": args.budget, "documents": len(documents), "identical": identical, "differing": differing, "git_head": _git_head()}
    _write(args.artifacts_dir / f"determinism-{args.model}-{args.mode}-{args.budget}.json", result)
    print(f"{identical} of {len(documents)} documents gave byte-identical replies on two runs")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, budget: bool = True, mode: bool = True) -> None:
        p.add_argument("--model", required=True)
        if budget:
            p.add_argument("--budget", choices=sorted(BUDGETS), required=True)
        if mode:
            p.add_argument("--mode", choices=("zero_shot", "few_shot"), default="zero_shot")
        p.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)

    p_try = sub.add_parser("try")
    common(p_try)
    p_try.add_argument("--n", type=int, default=10)
    p_try.add_argument("--dataset", choices=("synthetic", "fatura", "both"), default="both")
    p_try.add_argument("--seed", type=int, default=SEED)
    p_try.set_defaults(func=cmd_try)

    p_pixel = sub.add_parser("pixel-test")
    common(p_pixel, budget=False, mode=False)
    p_pixel.add_argument("--sample", type=int, default=PIXEL_TEST_SAMPLE, help="documents per dataset; the registered test uses 30")
    p_pixel.set_defaults(func=cmd_pixel_test)

    for name, func in (("timing", cmd_timing), ("determinism", cmd_determinism)):
        p = sub.add_parser(name)
        common(p)
        p.add_argument("--synthetic", type=int, default=5)
        p.add_argument("--fatura", type=int, default=5)
        p.set_defaults(func=func)

    p_estimate = sub.add_parser("timing-estimate")
    p_estimate.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS)
    p_estimate.set_defaults(func=cmd_timing_estimate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
