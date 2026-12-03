"""Deskew ablation on validation invoices, under the pre-registered rule (design D12).

Procedure: take the first 30 invoices of the synthetic validation split, sorted by document_id. Render
each page at 150 dpi. Build two inputs per page: clean, and rotated 2 degrees counter-clockwise. Run
OCR with deskew off and with deskew on (the skew estimate turns the page back). Score mean line F1
against the ground truth.

Rule (fixed before this run): deskew is enabled only if mean line F1 on the rotated inputs rises by
at least 0.01 and mean line F1 on the clean inputs falls by at most 0.005.

Outputs: artifacts/phase02/ablation-deskew.json. Nothing here is committed or tuned.

Usage: LedgerLens/Scripts/python.exe scripts/run_ablation.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import pypdfium2 as pdfium  # noqa: E402
from PIL import Image  # noqa: E402

from ledgerlens.domain.documents import GroundTruthDocument  # noqa: E402
from ledgerlens.domain.values import FieldState  # noqa: E402
from ledgerlens.eval.scorer import score_lines  # noqa: E402
from ledgerlens.extract.header import EvidenceContext, extract_header  # noqa: E402
from ledgerlens.extract.lines import extract_lines  # noqa: E402
from ledgerlens.ingest.limits import DPI  # noqa: E402
from ledgerlens.ingest.preprocess import estimate_skew_degrees  # noqa: E402
from ledgerlens.ocr.engine import LineOcr  # noqa: E402

DATA = PROJECT_ROOT / "data"
ARTIFACTS = PROJECT_ROOT / "artifacts" / "phase02"
MODEL_DIR = PROJECT_ROOT / "models" / "rapidocr"
SYNTHETIC_INDEX = DATA / "synthetic" / "validation" / "index.jsonl"
SAMPLE_SIZE = 30
ROTATION_DEG = 2.0
MIN_GAIN_ROTATED = 0.01
MAX_LOSS_CLEAN = 0.005
PLACEHOLDER_SHA = "0" * 64


def _invoices() -> list[dict]:
    rows = [json.loads(line) for line in SYNTHETIC_INDEX.read_text(encoding="utf-8").splitlines() if line.strip()]
    invoices = [row for row in rows if row["split"] == "validation" and row["document_kind"] == "invoice"]
    invoices.sort(key=lambda row: row["document_id"])
    return invoices[:SAMPLE_SIZE]


def _pages(pdf_path: Path) -> list[Image.Image]:
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        return [document[index].render(scale=DPI / 72).to_pil().convert("RGB") for index in range(len(document))]
    finally:
        document.close()


def _f1(scores: dict) -> float:
    tp, fp, fn = scores["tp"], scores["fp"], scores["fn"]
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def _lines_for(pages: list[Image.Image], ocr: LineOcr, deskew: bool, rotate: bool) -> list:
    context = EvidenceContext(document_sha256=PLACEHOLDER_SHA, route="ocr",
                              created_at=dt.datetime.now(dt.timezone.utc), model_revision=None)
    tokens = []
    for index, page in enumerate(pages):
        image = page.rotate(ROTATION_DEG, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255)) if rotate else page
        if deskew:
            skew = estimate_skew_degrees(np.asarray(image.convert("L")))
            image = image.rotate(-skew, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))
        tokens.extend(ocr.recognize_words(image, page_index=index))
    header = extract_header(tokens, "invoice", context)
    currency = header.currency.normalized if header.currency.state is FieldState.PRESENT else None
    return list(extract_lines(tokens, context, currency))


def main() -> int:
    ocr = LineOcr(MODEL_DIR)
    per_document: list[dict] = []
    series: dict[str, list[float]] = {"clean_off": [], "clean_on": [], "rotated_off": [], "rotated_on": []}
    for row in _invoices():
        folder = DATA / "synthetic" / "validation" / row["transaction_id"] / row["document_id"]
        truth = GroundTruthDocument.model_validate_json((folder / "ground_truth.json").read_text(encoding="utf-8"))
        pages = _pages(folder / "document.pdf")
        entry = {"id": row["document_id"], "pages": len(pages)}
        for label, rotate, deskew in (
            ("clean_off", False, False),
            ("clean_on", False, True),
            ("rotated_off", True, False),
            ("rotated_on", True, True),
        ):
            predicted = _lines_for(pages, ocr, deskew=deskew, rotate=rotate)
            score = score_lines(predicted, list(truth.lines))
            entry[label] = {**score, "f1": _f1(score)}
            series[label].append(_f1(score))
        per_document.append(entry)
        print(f"{row['document_id']}: " + " ".join(f"{k}={entry[k]['f1']:.3f}" for k in series), flush=True)

    means = {label: sum(values) / len(values) for label, values in series.items()}
    gain_rotated = means["rotated_on"] - means["rotated_off"]
    loss_clean = means["clean_off"] - means["clean_on"]
    enable = gain_rotated >= MIN_GAIN_ROTATED and loss_clean <= MAX_LOSS_CLEAN
    decision = "enabled" if enable else "disabled: no measured gain"
    result = {
        "documents": len(per_document),
        "rotation_degrees": ROTATION_DEG,
        "mean_line_f1": means,
        "rotated_gain": gain_rotated,
        "clean_loss": loss_clean,
        "rule": {"min_gain_rotated": MIN_GAIN_ROTATED, "max_loss_clean": MAX_LOSS_CLEAN},
        "decision": decision,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "per_document": per_document,
    }
    out = ARTIFACTS / "ablation-deskew.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"decision: {decision} (rotated gain {gain_rotated:.4f}, clean loss {loss_clean:.4f})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
