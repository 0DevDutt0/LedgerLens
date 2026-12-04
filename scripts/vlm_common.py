"""Shared support for the phase 03 scripts: split guards, document loaders, GPU sampling (plan Task 10).

Two splits are permitted and nothing else: the benchmark runner reads the validation split, and the
development scripts (prompt drafting, pixel test, timing, fit probe) read the train split. require_split
refuses any other split and also refuses an `allowed` value outside those two, so a caller cannot authorise
another split by naming it. Validation documents and truth come from the phase 02 loader and truth builders
(imported from run_baseline, never copied); train documents have the same layout, so the same builders apply.

Loading is in two steps because truth is the expensive part: cheap index rows first, then BenchDocument
objects built only for the rows a caller needs. Sampling thirty documents builds thirty, not seven thousand.
"""

from __future__ import annotations

import random
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _path in (SCRIPTS_DIR, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import psutil  # noqa: E402
import run_baseline  # noqa: E402

from ledgerlens.domain.documents import GroundTruthDocument, Header  # noqa: E402

BENCHMARK_SPLIT = "validation"
DEV_SPLIT = "train"
PERMITTED_SPLITS = (BENCHMARK_SPLIT, DEV_SPLIT)
SYNTHETIC_TRAIN_INDEX = PROJECT_ROOT / "manifests" / "index" / "dev_synthetic_train.jsonl"
SYNTHETIC_TRAIN_ROOT = run_baseline.DATA / "synthetic" / "train"
FATURA_CONVERTED_ROOT = run_baseline.DATA / "interim" / "fatura" / "converted"


@dataclass(frozen=True)
class BenchDocument:
    id: str
    dataset: str
    source: Path
    truth_header: Header
    truth_lines: tuple
    truth_kind: str
    pages: int
    template: str | None
    annotations: Path | None
    scenario_labels: tuple[str, ...]


def require_split(split: str, allowed: str) -> None:
    """Exit with code 2 unless `allowed` is a permitted split and `split` equals it."""
    if allowed not in PERMITTED_SPLITS or split != allowed:
        print(f"refused: split '{split}' is not the permitted split '{allowed}'", file=sys.stderr)
        raise SystemExit(2)


def _synthetic_rows(split: str) -> list[dict]:
    """Cheap rows (no truth read): id, source, truth path, annotations path, and kind and page count when indexed."""
    if split == BENCHMARK_SPLIT:
        return [
            {"id": r["id"], "source": r["source"], "truth": r["truth"], "annotations": r["annotations"]}
            for r in run_baseline.load_documents("synthetic", split, None)
        ]
    rows = []
    for row in run_baseline._read_index(SYNTHETIC_TRAIN_INDEX):
        folder = SYNTHETIC_TRAIN_ROOT / row["transaction_id"] / row["document_id"]
        rows.append(
            {
                "id": row["document_id"],
                "source": folder / "document.pdf",
                "truth": folder / "ground_truth.json",
                "annotations": folder / "annotations.json",
                "kind": row["document_kind"],
                "pages": row["page_count"],
            }
        )
    return sorted(rows, key=lambda r: r["id"])


def _build_synthetic(row: dict) -> BenchDocument:
    header, lines, kind, pages = run_baseline.synthetic_truth(row["truth"])
    labels = GroundTruthDocument.model_validate_json(row["truth"].read_text(encoding="utf-8")).scenario_labels
    return BenchDocument(
        row["id"], "synthetic", row["source"], header, tuple(lines), kind, pages, None, row["annotations"], tuple(labels)
    )


def _fatura_rows(split: str) -> list[dict]:
    rows = [
        {"id": r["document_id"], "template": r["transaction_id"]}
        for r in run_baseline._read_index(run_baseline.FATURA_INDEX)
        if r["split"] == split
    ]
    return sorted(rows, key=lambda r: r["id"])


def _build_fatura(row: dict, split: str) -> BenchDocument:
    truth = FATURA_CONVERTED_ROOT / split / row["template"] / row["id"] / "fatura.json"
    return BenchDocument(
        row["id"],
        "fatura",
        run_baseline.FATURA_IMAGES / f"{row['id']}.jpg",
        run_baseline.fatura_truth_header(truth),
        (),
        "invoice",
        1,
        row["template"],
        None,
        (),
    )


@lru_cache(maxsize=4)
def _all_documents(dataset: str, split: str) -> tuple[BenchDocument, ...]:
    if dataset == "synthetic":
        return tuple(_build_synthetic(row) for row in _synthetic_rows(split))
    return tuple(_build_fatura(row, split) for row in _fatura_rows(split))


def load_documents(dataset: Literal["synthetic", "fatura"], split: str, allowed: str) -> list[BenchDocument]:
    """The documents of one permitted split, sorted by id. Exits with code 2 for any other split."""
    require_split(split, allowed)
    return list(_all_documents(dataset, split))


def draw_train_sample(dataset: str, n: int, seed: int = 0) -> list[BenchDocument]:
    """n train documents drawn with a fixed seed; truth is built only for the drawn ones."""
    rows = _synthetic_rows(DEV_SPLIT) if dataset == "synthetic" else _fatura_rows(DEV_SPLIT)
    picked = sorted(random.Random(seed).sample(rows, n), key=lambda r: r["id"])
    if dataset == "synthetic":
        return [_build_synthetic(row) for row in picked]
    return [_build_fatura(row, DEV_SPLIT) for row in picked]


def first_two_page_train_invoice() -> BenchDocument:
    row = next(r for r in _synthetic_rows(DEV_SPLIT) if r["kind"] == "invoice" and r["pages"] == 2)
    return _build_synthetic(row)


def is_priced_document(doc: BenchDocument) -> bool:
    """True when the truth has lines and every line carries a line total (amendment A1: the priced-line F1)."""
    return bool(doc.truth_lines) and all(line.line_total is not None for line in doc.truth_lines)


def gpu_sample() -> dict:
    """nvidia-smi temperature, power draw, SM clock and memory used, plus the AC power state."""
    battery = psutil.sensors_battery()
    sample: dict = {"ac_power": None if battery is None else battery.power_plugged}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        temperature, power, clock, used = (value.strip() for value in out.splitlines()[0].split(","))
        sample.update(
            temperature_c=float(temperature), power_w=float(power), sm_clock_mhz=float(clock), memory_used_mib=float(used)
        )
    except Exception as exc:  # a sampling failure must not stop a run
        sample["error"] = type(exc).__name__
    return sample


def build_exemplars(work_root: Path) -> tuple:
    """The three few-shot exemplars (design D8), their pages rendered through the phase 02 ingestion path."""
    from ledgerlens.domain.annotations import AnnotationDocument
    from ledgerlens.vlm.prompts import Exemplar, gold_json, select_exemplar_ids
    from ledgerlens.vlm.route import prepare_pages

    rows = run_baseline._read_index(SYNTHETIC_TRAIN_INDEX)
    by_id = {row["document_id"]: row for row in rows}

    def folder_of(row: dict) -> Path:
        return SYNTHETIC_TRAIN_ROOT / row["transaction_id"] / row["document_id"]

    def line_count_of(row: dict) -> int:
        truth = (folder_of(row) / "ground_truth.json").read_text(encoding="utf-8")
        return len(GroundTruthDocument.model_validate_json(truth).lines)

    exemplars = []
    for document_id in select_exemplar_ids(rows, line_count_of):
        row = by_id[document_id]
        folder = folder_of(row)
        _, pages = prepare_pages(folder / "document.pdf", run_baseline.DATA, Path(work_root) / document_id)
        annotations = AnnotationDocument.model_validate_json((folder / "annotations.json").read_text(encoding="utf-8"))
        exemplars.append(Exemplar(document_id, row["document_kind"], pages, gold_json(annotations, row["document_kind"])))
    return tuple(exemplars)
