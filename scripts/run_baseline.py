"""Phase 02 baseline runs over the validation split (design D12; CONTRACTS C4).

Usage (from the repository root):
  LedgerLens/Scripts/python.exe scripts/run_baseline.py --dataset synthetic --route native [--limit N]
  LedgerLens/Scripts/python.exe scripts/run_baseline.py --dataset synthetic --route ocr [--limit N]
  LedgerLens/Scripts/python.exe scripts/run_baseline.py --dataset fatura --route ocr [--limit N]

Only the validation split is read. Any other split exits with code 2. A document that fails
ingestion counts as an empty prediction, so the failure is penalised in the scores. FATURA has no
line-item labels and no currency labels. Its header scores cover only the fields with labels, and
unlabelled fields are unscored, not NULL.

Outputs: artifacts/phase02/runs/<dataset>-<route>/<document_id>.json (per document) and
artifacts/phase02/summary-<dataset>-<route>.json (the summary).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import psutil  # noqa: E402

from ledgerlens.domain.annotations import AnnotationDocument  # noqa: E402
from ledgerlens.domain.documents import GroundTruthDocument, Header  # noqa: E402
from ledgerlens.domain.geometry import invert_chain  # noqa: E402
from ledgerlens.domain.values import FieldState, FieldValue  # noqa: E402
from ledgerlens.eval.localisation import IOU_THRESHOLD, iou  # noqa: E402
from ledgerlens.eval.scorer import score_header, score_lines, summarise  # noqa: E402
from ledgerlens.extract.dates import parse_date  # noqa: E402
from ledgerlens.extract.money import parse_money  # noqa: E402
from ledgerlens.extract.schema import ExtractedDocument  # noqa: E402
from ledgerlens.ingest.errors import IngestError  # noqa: E402
from ledgerlens.ocr.engine import ENGINE_REVISION, LineOcr  # noqa: E402
from ledgerlens.ocr.pins import MODEL_PINS  # noqa: E402
from ledgerlens.pipeline import process_document  # noqa: E402

DATA = PROJECT_ROOT / "data"
ARTIFACTS = PROJECT_ROOT / "artifacts" / "phase02"
MODEL_DIR = PROJECT_ROOT / "models" / "rapidocr"
SYNTHETIC_INDEX = DATA / "synthetic" / "validation" / "index.jsonl"
FATURA_INDEX = PROJECT_ROOT / "manifests" / "index" / "fatura_dev_index.jsonl"
FATURA_IMAGES = DATA / "interim" / "fatura" / "invoices_dataset_final" / "images"
FATURA_CONVERTED = DATA / "interim" / "fatura" / "converted" / "validation"
HEADER_FIELDS = tuple(Header.model_fields)
MONEY_FIELDS = frozenset({"subtotal", "tax_total", "total"})
DATE_FIELDS = frozenset({"document_date", "due_date"})
ALLOWED_SPLIT = "validation"


def _read_index(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_documents(dataset: str, split: str, limit: int | None) -> list[dict]:
    documents: list[dict] = []
    if dataset == "synthetic":
        for row in _read_index(SYNTHETIC_INDEX):
            if row["split"] != split:
                continue
            folder = DATA / "synthetic" / "validation" / row["transaction_id"] / row["document_id"]
            documents.append(
                {
                    "id": row["document_id"],
                    "source": folder / "document.pdf",
                    "truth": folder / "ground_truth.json",
                    "annotations": folder / "annotations.json",
                }
            )
    else:
        for row in _read_index(FATURA_INDEX):
            if row["split"] != split:
                continue
            documents.append(
                {
                    "id": row["document_id"],
                    "source": FATURA_IMAGES / f"{row['document_id']}.jpg",
                    "truth": FATURA_CONVERTED / row["transaction_id"] / row["document_id"] / "fatura.json",
                    "annotations": None,
                }
            )
    documents.sort(key=lambda item: item["id"])
    return documents[:limit] if limit else documents


PRINTED_DATE_FORMATS = ("%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%d %B %Y")


# Printed invoice-number labels found in FATURA truth text that carry no ':' or '#' separator.
# The list is closed; "INVOICE #" is handled by the separator rule below.
PRINTED_NUMBER_LABEL = re.compile(r"^(?:invoice\s+number|invoice\s+id)\s+", re.IGNORECASE)


def _printed_value(raw: str) -> str:
    """The value after a printed label: drop a known label phrase, then take the text after the last ':' or '#'."""
    text = PRINTED_NUMBER_LABEL.sub("", raw.strip())
    parts = re.split(r"[:#]", text)
    return parts[-1].strip() if len(parts) > 1 else text.strip()


def _fatura_value(field: str, raw: str) -> FieldValue:
    text = _printed_value(raw)
    if field in DATE_FIELDS:
        for fmt in PRINTED_DATE_FORMATS:
            try:
                return FieldValue(state=FieldState.PRESENT, raw=text,
                                  normalized=dt.datetime.strptime(text, fmt).date())
            except ValueError:
                continue
        return parse_date(text)
    if field in MONEY_FIELDS:
        embedded = [code for code in ("USD", "EUR", "GBP", "TRY") if code in text.split() or code in text]
        return parse_money(text, embedded[0]) if embedded else FieldValue(state=FieldState.UNKNOWN, raw=text)
    return FieldValue(state=FieldState.PRESENT, raw=text, normalized=text)


def fatura_truth_header(path: Path) -> Header:
    data = json.loads(path.read_text(encoding="utf-8"))
    raws: dict[str, list[str]] = {field: [] for field in HEADER_FIELDS}
    for region in data["regions"]:
        field = region.get("canonical_field")
        if field in raws and region.get("raw_text"):
            raws[field].append(region["raw_text"])
    values: dict[str, FieldValue] = {}
    for field in HEADER_FIELDS:
        if field == "currency" or not raws[field]:
            values[field] = FieldValue(state=FieldState.UNKNOWN)
        elif len(set(raws[field])) == 1:
            values[field] = _fatura_value(field, raws[field][0])
        else:
            values[field] = FieldValue(state=FieldState.AMBIGUOUS, raw="; ".join(raws[field]))
    return Header(**values)


def synthetic_truth(path: Path) -> tuple[Header, tuple, str, int]:
    doc = GroundTruthDocument.model_validate_json(path.read_text(encoding="utf-8"))
    return doc.header, doc.lines, doc.document_kind, doc.page_count


def _empty_prediction(document_id: str) -> ExtractedDocument:
    from ledgerlens.extract.schema import Provenance

    return ExtractedDocument(
        document_sha256="0" * 64,
        route="none",
        kind="unknown",
        header=Header(),
        lines=(),
        provenance=Provenance(engine_revision=None, dpi=150, created_at=dt.datetime.now(dt.timezone.utc)),
    )


def _localised(pred: ExtractedDocument, outcomes: dict[str, str], annotations: AnnotationDocument | None) -> dict:
    if annotations is None:
        return {"tested": 0, "localised": 0}
    boxes = {}
    for field in annotations.fields:
        if field.box is not None and field.page_index is not None:
            boxes.setdefault(field.name, field)
    tested = localised = 0
    for field, outcome in outcomes.items():
        if outcome != "correct" or field not in boxes:
            continue
        value = getattr(pred.header, field)
        if not value.evidence:
            continue
        evidence = value.evidence[0]
        annotated = boxes[field]
        if evidence.page_index != annotated.page_index:
            continue
        if evidence.page_index >= len(annotations.pages):
            continue
        page_size = annotations.pages[evidence.page_index]
        box = evidence.box
        if evidence.transform_chain:
            box = invert_chain(box, evidence.transform_chain, page_size.width_px, page_size.height_px)
        tested += 1
        if iou(box, annotated.box) >= IOU_THRESHOLD:
            localised += 1
    return {"tested": tested, "localised": localised}


def _git_head() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("synthetic", "fatura"), required=True)
    parser.add_argument("--route", choices=("native", "ocr"), required=True)
    parser.add_argument("--split", default=ALLOWED_SPLIT)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.split != ALLOWED_SPLIT:
        print(f"refused: split '{args.split}' is not the validation split", file=sys.stderr)
        return 2
    if args.dataset == "fatura" and args.route == "native":
        print("refused: FATURA inputs are images, so only the ocr route applies", file=sys.stderr)
        return 2

    run_name = f"{args.dataset}-{args.route}"
    runs_dir = ARTIFACTS / "runs" / run_name
    work_root = ARTIFACTS / "work" / run_name
    runs_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    ocr = LineOcr(MODEL_DIR) if args.route == "ocr" else None
    documents = load_documents(args.dataset, args.split, args.limit)
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    outcome_list: list[dict] = []
    line_totals = {"tp": 0, "fp": 0, "fn": 0, "fields_right": 0}
    kinds: Counter = Counter()
    labelled = correct_labelled = abstained = 0
    localisation = {"tested": 0, "localised": 0}
    per_page: list[float] = []
    failures = 0
    started = time.perf_counter()

    for index, document in enumerate(documents, start=1):
        if args.dataset == "synthetic":
            truth_header, truth_lines, truth_kind, pages = synthetic_truth(document["truth"])
        else:
            truth_header, truth_lines, truth_kind, pages = fatura_truth_header(document["truth"]), (), "invoice", 1
        work = work_root / document["id"]
        error = None
        begin = time.perf_counter()
        try:
            prediction = process_document(document["source"], DATA, work, args.route, ocr=ocr)
        except IngestError as exc:
            error = exc.code.value
            prediction = _empty_prediction(document["id"])
        except Exception as exc:  # recorded by type only; no file content is written
            error = type(exc).__name__
            prediction = _empty_prediction(document["id"])
        finally:
            shutil.rmtree(work, ignore_errors=True)
        seconds = time.perf_counter() - begin
        failures += error is not None
        per_page.append(seconds / max(pages, 1))
        peak_rss = max(peak_rss, process.memory_info().rss)

        outcomes = score_header(prediction.header, truth_header)
        outcome_list.append(outcomes)
        lines_result = None
        if args.dataset == "synthetic":
            lines_result = score_lines(prediction.lines, truth_lines)
            line_totals["tp"] += lines_result["tp"]
            line_totals["fp"] += lines_result["fp"]
            line_totals["fn"] += lines_result["fn"]
            line_totals["fields_right"] += round(lines_result["field_accuracy"] * lines_result["tp"])
        kinds[(truth_kind, prediction.kind)] += 1
        if prediction.kind == "unknown":
            abstained += 1
        else:
            labelled += 1
            correct_labelled += prediction.kind == truth_kind
        annotations = None
        if document["annotations"] is not None and document["annotations"].exists():
            annotations = AnnotationDocument.model_validate_json(document["annotations"].read_text(encoding="utf-8"))
        local = _localised(prediction, outcomes, annotations)
        localisation["tested"] += local["tested"]
        localisation["localised"] += local["localised"]

        record = {
            "id": document["id"],
            "truth_kind": truth_kind,
            "predicted_kind": prediction.kind,
            "route": prediction.route,
            "engine_revision": prediction.provenance.engine_revision,
            "transform_chain": [t.kind for t in prediction.provenance.transform_chain],
            "outcomes": outcomes,
            "lines": lines_result,
            "localisation": local,
            "seconds": round(seconds, 4),
            "pages": pages,
            "error": error,
        }
        (runs_dir / f"{document['id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        if index % 25 == 0:
            print(f"{index}/{len(documents)} documents", flush=True)

    header = summarise(outcome_list)
    tp, fp, fn = line_totals["tp"], line_totals["fp"], line_totals["fn"]
    line_precision = tp / (tp + fp) if tp + fp else 0.0
    line_recall = tp / (tp + fn) if tp + fn else 0.0
    line_f1 = 2 * line_precision * line_recall / (line_precision + line_recall) if line_precision + line_recall else 0.0
    ordered = sorted(per_page)

    def _percentile(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))] if ordered else 0.0

    summary = {
        "dataset": args.dataset,
        "route": args.route,
        "split": args.split,
        "documents": len(documents),
        "failures": failures,
        "header": header,
        "lines": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": line_precision, "recall": line_recall, "f1": line_f1,
            "field_accuracy": line_totals["fields_right"] / tp if tp else 0.0,
        } if args.dataset == "synthetic" else None,
        "classification": {
            "labelled": labelled,
            "accuracy_on_labelled": correct_labelled / labelled if labelled else 0.0,
            "abstention_rate": abstained / len(documents) if documents else 0.0,
            "confusion": {f"{truth}->{pred}": count for (truth, pred), count in sorted(kinds.items())},
        },
        "localisation": {
            "tested": localisation["tested"],
            "localised": localisation["localised"],
            "rate": localisation["localised"] / localisation["tested"] if localisation["tested"] else None,
            "iou_threshold": IOU_THRESHOLD,
        } if args.dataset == "synthetic" else None,
        "latency_per_page_seconds": {"p50": _percentile(0.50), "p95": _percentile(0.95)},
        "wall_seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mib": round(peak_rss / (1024 * 1024), 1),
        "engine_revision": ENGINE_REVISION if ocr is not None else None,
        "model_sha256": {pin.filename: pin.sha256 for pin in MODEL_PINS} if ocr is not None else None,
        "git_head": _git_head(),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "scoring_note": (
            "FATURA: header fields without a region label and the currency are unscored; "
            "no line metrics; no localisation."
        ) if args.dataset == "fatura" else "Synthetic: complete ground truth; NULL is an explicit absence.",
    }
    summary_path = ARTIFACTS / f"summary-{run_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"wrote {summary_path} ({len(documents)} documents, {failures} failures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
