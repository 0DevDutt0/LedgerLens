# Phase 02 design: safe ingestion and OCR baselines

Date: 2026-12-03. Phase file: `planning/phases/02-ingestion-and-baselines.md`.
Approval: the user instructed on 2026-12-03 to proceed through each phase without confirmation and to choose the best option. Every decision below is the implementer's choice, recorded so it can be corrected. Nothing here is a user-approved scope change.

## 1. Intent

Turn untrusted invoice files (PDF and page images) into canonical, evidence-backed extractions, and measure how far a licensed CPU OCR baseline and a native-text baseline get on fixed validation data. The measurements must be honest: they are the first numbers a recruiter or reviewer will check, and an overstated baseline would undermine the whole project.

## 2. Scope

In scope (phase exit gate, verbatim intent):
- Real native-text and CPU OCR inference on sample invoices.
- Baseline metrics from actual validation runs (never the locked test, never calibration).
- Documented scoring with test cases; safe-ingestion tests pass.
- GPU OCR benchmark, or a documented unsupported or deferred result (no pretend CUDA).

Out of scope: HTTP API and jobs (phase 10), VLM baselines (phase 03), training of any model (phases 04 and 05), the locked test (phase 13).

## 3. Constraints

- CONTRACTS C2: canonical typed schemas; explicit states (null, unknown, ambiguous, invalid, unsupported); no zero substitution; evidence carries document hash, page index, raw text, normalized value, boxes, coordinate convention, extraction route; no fabricated boxes.
- CONTRACTS C4: pin model and data revisions, licences, seeds and environment; define metrics before testing; no tuning on the locked test; keep raw artifacts and a reproducible summary.
- CONTRACTS C6: treat documents as untrusted; signature and MIME checks; size, page, pixel and time limits; safe paths and temp files; isolated parsing with the actual boundary described; no remote model code; no false sandbox claim.
- CLAUDE.md: model downloads allowed after resource and licence checks; offline after setup; no external inference or telemetry; Decimal money; no private documents in git.
- Hardware: RTX 5090 Laptop (sm_120) with torch 2.14.1+cu130 verified in phase 00. Installed packages must not replace torch.

## 4. Approaches considered for CPU OCR

| Option | Licence evidence checked | Result |
|---|---|---|
| docTR (PyTorch) | Code Apache-2.0 (repository LICENSE). PyPI metadata accepts `torch>=2.11,<3`. Default checkpoints (`fast_base`, `crnn_vgg16_bn`) download from `doctr-static.mindee.com`; no licence is stated for those weights anywhere in the package. | Rejected for now. The weights licence is unverified, and the project requires a licence check before any model download. |
| RapidOCR 3.10.0 + onnxruntime (CPU), PP-OCRv6 small detector and recogniser, PP-OCRv4 mobile angle classifier | Code Apache-2.0 (repository LICENSE). Model licence table: every registered model is Apache-2.0 and derives from PaddleOCR; the upstream Hugging Face card for `PaddlePaddle/PP-OCRv6_small_det_onnx` declares `license: apache-2.0`. SHA-256 values are pinned in the registry and match the licence table. Install is pip-only, with no admin rights and no torch in its dependency path. | **Chosen.** |
| Tesseract (system binary) | Not verified against current docs. | Not chosen: a separate Windows program install, possibly with admin rights, sits outside the venv. |
| PaddleOCR (full toolkit) | Code Apache-2.0 (README). Model licence not stated on the models list page. | Not chosen: a heavy paddlepaddle stack with unverified sm_120 support, adding complexity without an advantage for this baseline. |

The GPU benchmark is handled separately (decision D13).

## 5. Decisions

- **D1 OCR engine:** RapidOCR `rapidocr==3.10.0` with `onnxruntime` (CPU). Models: `PP-OCRv6_det_small.onnx` (detection), `PP-OCRv6_rec_small.onnx` (recognition), `ch_ppocr_mobile_v2.0_cls_mobile.onnx` (text-line angle classifier). Each file's SHA-256 is pinned from the RapidOCR registry and checked before the model is loaded. The model files live in `models/rapidocr/`, which is git-ignored, and are never committed.
- **D2 Native PDF route:** `pypdfium2` (licence BSD-3-Clause or Apache-2.0, no dependencies). It reads characters and their boxes with `get_charbox` and `get_text_bounded`, and renders pages at 150 dpi.
- **D3 Coordinates:** `px_topleft_v1`, measured in pixels of the 150 dpi page raster (origin top-left, y down). A PDF point (x, y) with page height H becomes (x·150/72, (H−y)·150/72). Rasters from the synthetic set are 150 dpi, so both routes share one grid. FATURA images use their own pixel grid and record that in the transform chain. Boxes are stored as `BoundingBox`; transforms reuse `geometry.Transform` (rotate90/180/270, scale, crop).
- **D4 Ingestion checks:** magic-byte signature detection (`%PDF-`, PNG, JPEG), with the claimed extension ignored for routing. Limits: file size ≤ 20 MiB; pages ≤ 8; pixels per page ≤ 25 million; rendered page ≤ 3000×4000 px; per-document wall time ≤ 60 s. Zero-byte files are rejected. Pillow's decompression-bomb guard stays enabled. Controlled error codes: `UNSUPPORTED_TYPE`, `TOO_LARGE`, `TOO_MANY_PAGES`, `TOO_MANY_PIXELS`, `PARSE_FAILED`, `TIMEOUT`, `EMPTY_FILE`, `PATH_REJECTED`.
- **D5 Safe paths and originals:** inputs must resolve to regular files inside the allowed input root. Symlinks and reparse points are rejected. The original bytes are hashed (SHA-256) and never modified. Each job works in its own temporary directory, removed in a `finally` block.
- **D6 Isolation boundary (described honestly):** parsing and rendering run in a child Python process (`python -I -m ledgerlens.ingest.worker`) started with a timeout. Output is JSON on stdout with a size cap. The child is killed on timeout. This is process-level separation. It is not an operating-system sandbox, and it does not restrict file access beyond the job directory. Memory is capped by the pixel and page limits, not by an OS job object.
- **D7 OCR route:** the page raster (150 dpi, rendered from the PDF, or the supplied PNG or JPEG) goes to RapidOCR. Each detected text line becomes a token whose evidence box is the line's bounding quadrilateral converted to an axis-aligned box. Word-level evidence is not claimed.
- **D8 Preprocessing:** orientation uses the text-line angle classifier (0° and 180°). 90° and 270° pages are not corrected in the baseline; this is recorded as a limitation. Deskew is implemented as a projection-profile estimator, and is enabled only if the pre-registered rule in D12 is met. An arbitrary-angle transform is not in the `geometry.Transform` vocabulary. Enabling deskew therefore needs a versioned geometry extension, and that extension is not made unless the ablation justifies it.
- **D9 Classifier:** deterministic keyword rules over the page text for three classes (`invoice`, `po`, `gr`). Each class has a fixed keyword list and weight. A document is labelled only when the top score is ≥ 2 and leads the runner-up by ≥ 1. Otherwise the output is `unknown`, which is an abstention. No trained model is used.
- **D10 Extraction:** label-anchored rules over tokens. A value is the nearest token to the right of its label on the same line, or the first token below it in the same column band. Output uses the phase 01 types: `FieldValue` with `FieldState`, `Money` with an explicit exponent, and ISO dates. More than one distinct candidate gives AMBIGUOUS. A parse failure gives INVALID with the raw text kept. No match gives NULL. Dates whose day and month are both ≤ 12 and parse under both DD/MM and MM/DD give AMBIGUOUS. Line items come from the table header row: columns are assigned by x-position, rows are grouped by y-centre, and the line identifiers are sequential (`L001`, ...).
- **D11 Scorer:** normalisation is fixed before the run. Text: NFKC, casefold, whitespace collapsed. Identifiers: alphanumerics only, upper-cased. Money: Decimal, compared at its exponent and currency. Dates: ISO equality. Line alignment: Hungarian assignment (`scipy.optimize.linear_sum_assignment`) on a similarity matrix built from description similarity and amount agreement, with a fixed acceptance threshold.
- **D12 Pre-registered rules (written before any run):**
  - Deskew is enabled only if it improves mean line-level F1 on the rotated ablation subset by at least 0.01 and lowers clean-subset F1 by no more than 0.005.
  - Metrics are those listed in section 6, computed on the validation manifest only.
- **D13 GPU:** `onnxruntime-gpu` is not installed in phase 02. Its CUDA execution provider has not been verified against the installed CUDA 13.0 torch stack or sm_120. The GPU OCR benchmark is therefore a documented deferral to phase 03, where GPU runtimes are measured for VLMs. The phase 02 receipt records this exactly, with no CUDA claim.
- **D14 Dependencies:** pin `rapidocr==3.10.0`, `onnxruntime`, `pypdfium2==5.15.2`, `scipy`, `psutil`, `pyyaml` (required by RapidOCR, for the registry). Regenerate `requirements.lock` with uv under the phase 01 procedure, using the current venv freeze as a constraint, and check that the torch lines are unchanged.

## 6. Data and metrics

Data (validation split only):
- Synthetic: `data/synthetic/validation/index.jsonl` and the per-document folders (202 documents, 69 invoices, 15 two-page documents). Each document has a PDF with a text layer, page PNGs at 150 dpi, `ground_truth.json` and `annotations.json`.
- FATURA: the validation split of the converted dataset (1,600 documents, image input, header labels only; no line-item labels).
- Forbidden: `data/synthetic/calibration`, the sealed locked test under `E:\ledgerlens-sealed`, and any path that contains `ledgerlens-sealed` or `locked_test`. A test enforces this for every phase 02 script.

Metrics (defined before running):
- Header fields: per-field and micro precision, recall and F1. Categories: correct, wrong value, missing (ground truth present, prediction NULL or UNKNOWN), flagged (prediction AMBIGUOUS, INVALID or UNSUPPORTED), extra (ground truth NULL, prediction PRESENT).
- Whole-document exact match on header fields.
- Classification: accuracy on non-abstained documents, abstention rate, and confusion counts.
- Lines: detection precision, recall and F1 after Hungarian alignment; field accuracy on matched lines.
- Localisation (synthetic only): share of correct PRESENT fields whose predicted box has IoU ≥ 0.5 with the annotated box.
- Performance: per-page latency (p50 and p95), throughput, peak resident memory, CPU model, and the engine and model hashes.

## 7. Gate mapping

| Exit-gate item | Evidence |
|---|---|
| Real CPU OCR inference on sample invoices | `scripts/run_baseline.py` runs RapidOCR on the 69 synthetic invoices and the FATURA validation documents. Logs under `artifacts/phase02/`. |
| Baseline metrics from validation runs | JSON summaries under `artifacts/phase02/`, plus `docs/evaluation/phase02-baseline.md` (numbers only, no document content). |
| Documented scoring and test cases | `docs/evaluation/phase02-scoring.md`, with hand-calculated fixtures in `tests/phase02/`. |
| Safe ingestion tests | `tests/phase02/test_ingest_*.py`: malformed files, bounds, timeouts, symlinks, empty files, a pixel bomb, and a bad signature. |
| GPU benchmark or documented deferral | Deferral per D13, recorded in the receipt. |

## 8. Risks and checks

- The pinned install must keep `torch==2.14.1+cu130`. Check with `pip freeze` before and after, and check `torch.cuda.is_available()` and `get_arch_list()` again.
- RapidOCR could try to download models when a path is missing. The adapter refuses to start unless each model file exists and its SHA-256 matches. Downloads happen once, during setup, under this check.
- Native and OCR evidence must agree on the grid. A round-trip test covers PDF points, pixels and back.
- Rules tuned on synthetic labels can overfit. The FATURA results are reported separately, and the synthetic results are never presented as real-world accuracy.

## 9. Files

New: `src/ledgerlens/ingest/` (signature, limits, errors, worker, runner, pdf_text, render, preprocess), `src/ledgerlens/ocr/` (engine, pins), `src/ledgerlens/classify/rules.py`, `src/ledgerlens/extract/` (schema, money, dates, header, lines), `src/ledgerlens/eval/` (normalize, scorer, localisation), `scripts/run_baseline.py`, `scripts/fetch_ocr_models.py`, `tests/phase02/`, `docs/evaluation/phase02-scoring.md`, `docs/evaluation/phase02-baseline.md`, `planning/receipts/02.md`.
Modified: `requirements.in`, `requirements.lock`, `.gitignore` (adds `models/`), `planning/STATE.md`.
