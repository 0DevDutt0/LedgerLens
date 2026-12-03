# Phase 02 Implementation Plan: Safe Ingestion and OCR Baselines

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task. Execution is native and inline (no subagents). The user waived confirmation on 2026-12-03. No commits or pushes. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a safe ingestion layer, native-text and CPU OCR extraction, rule-based classification and extraction into the phase 01 types, and a scorer. Then measure baselines on the validation split only.

**Architecture:** Untrusted files are checked and rasterised in a child Python process with a timeout. Native PDF text and RapidOCR lines become tokens on one `px_topleft_v1` grid at 150 dpi. Deterministic rules classify and extract header and line fields. A scorer compares the output with ground truth under fixed normalisation rules.

**Tech Stack:** Python 3.12 (project venv `LedgerLens\`), pydantic 2 (strict models), pypdfium2 5.15.2 (PDF text and rendering), Pillow 13.0.0, RapidOCR 3.10.0 with onnxruntime (CPU), numpy 2.5.4, scipy (Hungarian assignment), psutil (memory), pytest 9.2.0, hypothesis 6.170.27, reportlab 5.1.3 (test PDFs).

**Spec:** `docs/superpowers/specs/2026-12-03-ledgerlens-phase-02-design.md` (decisions D1 to D14). Phase file: `planning/phases/02-ingestion-and-baselines.md`.

## Global Constraints

- `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130` stay installed. `pip check` must be clean after every install.
- Coordinate convention `px_topleft_v1`. Render DPI 150. PDF point scale is `150/72`.
- Limits: file size ≤ 20971520 bytes; pages ≤ 8; pixels per page ≤ 25000000; rendered page ≤ 3000 × 4000 px; wall time ≤ 60 s per document; worker stdout ≤ 4194304 bytes.
- Money is `Decimal` with an explicit exponent. Absent is `NULL`, never zero.
- Only the three pinned ONNX model files load, each checked by SHA-256 first. No network during tests or inference.
- Validation split only. Never `data/synthetic/calibration`, never the sealed locked test, never a path containing `ledgerlens-sealed` or `locked_test`.
- No commits, no pushes. Each task ends with a checkpoint (`git status --short` shows only the listed paths), not a commit.
- Scoring rules and metric definitions are written to `docs/evaluation/phase02-scoring.md` (Task 13) before any baseline run (Task 14).

## Review Focus

1. Pages or pixels beyond the limits (a 9-page PDF; a PNG header declaring 30000 × 30000) must give a controlled error without decoding into memory. Test: Task 4.
2. Truncated or corrupt files must give `PARSE_FAILED`, and the error must not carry file bytes or a traceback. Test: Task 4.
3. Label confusion (`Subtotal` read as `Total`; a summary row read as a line item) must not put a value in the wrong field. Test: Task 11.
4. Day/month-ambiguous dates (`03/12/2026`) must give `AMBIGUOUS`, never a silent guess. Test: Task 10.
5. Blank or text-free pages must give classifier `unknown` and `NULL` fields, not zeros or invented values. Test: Tasks 9 and 12.

## File Structure

- `src/ledgerlens/ingest/errors.py`: `IngestCode` enum and `IngestError`.
- `src/ledgerlens/ingest/limits.py`: the limit constants from Global Constraints.
- `src/ledgerlens/ingest/signature.py`: content-based kind detection.
- `src/ledgerlens/ingest/paths.py`: safe input resolution.
- `src/ledgerlens/ingest/runner.py`: isolated child-process execution with timeout and output cap.
- `src/ledgerlens/ingest/worker.py`: child-process entry point; writes JSON to stdout.
- `src/ledgerlens/ingest/render.py`: PDF page rasters and image intake.
- `src/ledgerlens/ingest/coords.py`: PDF-point ↔ pixel conversion and box helpers.
- `src/ledgerlens/ingest/pdf_text.py`: native text lines with boxes.
- `src/ledgerlens/ingest/preprocess.py`: 180° orientation transform and skew estimate.
- `src/ledgerlens/ocr/pins.py`: model pins and SHA-256 verification.
- `src/ledgerlens/ocr/engine.py`: RapidOCR adapter returning `OcrLine` objects.
- `src/ledgerlens/classify/rules.py`: keyword classifier with abstention.
- `src/ledgerlens/extract/schema.py`: `ExtractedLine`, `ExtractedDocument`, `Provenance`.
- `src/ledgerlens/extract/money.py`, `dates.py`: value parsers returning `FieldValue`.
- `src/ledgerlens/extract/tokens.py`: `Token` type shared by native and OCR routes.
- `src/ledgerlens/extract/labels.py`: fixed label vocabulary.
- `src/ledgerlens/extract/header.py`, `lines.py`: header and table extraction.
- `src/ledgerlens/pipeline.py`: document processing from path to `ExtractedDocument`.
- `src/ledgerlens/eval/normalize.py`, `scorer.py`, `localisation.py`: normalisation, scoring, IoU.
- `scripts/fetch_ocr_models.py`: one-time download of the pinned models, with verification.
- `scripts/run_ablation.py`, `scripts/run_baseline.py`: evaluation runs (validation split only).
- `tests/phase02/`: one test module per task, named in each task.

## Tasks

### Task 1: Dependencies, pins and model artifacts

**Files:**
- Create: `src/ledgerlens/ocr/pins.py`, `scripts/fetch_ocr_models.py`, `tests/phase02/test_pins.py`, `docs/evaluation/phase02-model-licences.md`
- Modify: `requirements.in`, `requirements.lock` (regenerated), `.gitignore` (add `models/`)

**Interfaces:**
- Produces: `ModelPin(role: Literal["det","rec","cls"], filename: str, sha256: str, source_url: str)` (frozen dataclass); `MODEL_PINS: tuple[ModelPin, ...]` (three entries); `verify_model_file(path: Path, expected_sha256: str) -> None`, raising `ModelIntegrityError(ValueError)` on mismatch; the pins are `PP-OCRv6_det_small.onnx` (det), `PP-OCRv6_rec_small.onnx` (rec), `ch_ppocr_mobile_v2.0_cls_mobile.onnx` (cls), with SHA-256 values from the RapidOCR registry `python/rapidocr/default_models.yaml`, lines 370, 441 and 451 (`090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f`, `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884`, `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c`).

- [ ] **Step 1: Check the licence chain for every file the engine loads.** Fetch the registry again and read the recognition `dict_url` entry for `multi_PP-OCRv6_rec_small`. The RapidOCR notice excludes dictionaries and fonts, so record the dictionary's upstream source and licence in `docs/evaluation/phase02-model-licences.md`. Check that the three SHA-256 values still match the registry. If the dictionary is not from the Apache-2.0 PaddleOCR repository, stop and report it as a blocker.

- [ ] **Step 2: Write the failing test** in `tests/phase02/test_pins.py`:

```python
import pytest
from ledgerlens.ocr.pins import MODEL_PINS, ModelIntegrityError, verify_model_file

def test_three_pins_with_registry_hashes():
    assert [p.role for p in MODEL_PINS] == ["det", "rec", "cls"]
    assert all(len(p.sha256) == 64 for p in MODEL_PINS)

def test_mismatch_is_refused(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not the model")
    with pytest.raises(ModelIntegrityError):
        verify_model_file(model, "0" * 64)

def test_match_passes(tmp_path):
    import hashlib
    model = tmp_path / "m.onnx"
    model.write_bytes(b"abc")
    verify_model_file(model, hashlib.sha256(b"abc").hexdigest())
```

- [ ] **Step 3: Run it and see it fail.** Run: `LedgerLens/Scripts/python.exe -m pytest tests/phase02/test_pins.py -q`. Expected: FAIL (ImportError).

- [ ] **Step 4: Implement `pins.py`** with the dataclass, the three pins and `verify_model_file` (SHA-256 over the file in 1 MiB chunks, lowercase compare).

- [ ] **Step 5: Run the test and see it pass.** Expected: `3 passed`.

- [ ] **Step 6: Install the new packages under the current freeze.** Save the freeze: `LedgerLens/Scripts/python.exe -m pip freeze > artifacts/phase02/pip-freeze-before.txt`. Then run `LedgerLens/Scripts/python.exe -m pip install "rapidocr==3.10.0" onnxruntime "pypdfium2==5.15.2" scipy psutil -c artifacts/phase02/pip-freeze-before.txt`. The constraint file keeps torch and the phase 00 and 01 pins unchanged.

- [ ] **Step 7: Verify the environment.** Run `LedgerLens/Scripts/python.exe -m pip check` (expect `No broken requirements found.`). Run `LedgerLens/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), 'sm_120' in torch.cuda.get_arch_list())"` (expect `2.14.1+cu130 True True`). Save `pip freeze` to `artifacts/phase02/pip-freeze-after.txt` and check with `diff` that only additions appear.

- [ ] **Step 8: Record the installed API names.** Read the installed RapidOCR config (the package's `config.yaml`) and the `RapidOCR` class signature, and write the model-path and provider keys to `artifacts/phase02/rapidocr-config-keys.txt`. Read the installed pypdfium2 for `PdfDocument`, `render`, `to_pil`, `get_textpage`, `count_chars`, `get_charbox`, `get_text_range`, and write their signatures to `artifacts/phase02/pypdfium2-api.txt`. Later tasks use only these names.

- [ ] **Step 9: Add a one-time fetch script and run it.** `scripts/fetch_ocr_models.py` downloads each `MODEL_PINS.source_url` to `models/rapidocr/<filename>` through a temporary file, verifies with `verify_model_file`, then renames it into place. Run it once. Expected: three files, each verified.

- [ ] **Step 10: Checkpoint.** `git status --short` should list only the files above, plus `.gitignore` and the requirements files.

### Task 2: Ingestion errors, limits and signature

**Files:**
- Create: `src/ledgerlens/ingest/__init__.py`, `errors.py`, `limits.py`, `signature.py`
- Test: `tests/phase02/test_ingest_signature.py`

**Interfaces:**
- Produces: `class IngestCode(str, Enum)` with the values `UNSUPPORTED_TYPE`, `TOO_LARGE`, `TOO_MANY_PAGES`, `TOO_MANY_PIXELS`, `PARSE_FAILED`, `TIMEOUT`, `EMPTY_FILE`, `PATH_REJECTED`; `class IngestError(Exception)` with `code: IngestCode` and `detail: str` (fixed text only, never file bytes); `detect_kind(data: bytes) -> Literal["pdf","png","jpeg"]`; `check_size(size: int) -> None`; constants `MAX_FILE_BYTES`, `MAX_PAGES`, `MAX_PIXELS_PER_PAGE`, `MAX_RENDER_WIDTH`, `MAX_RENDER_HEIGHT`, `DOCUMENT_TIMEOUT_S`, `MAX_WORKER_STDOUT_BYTES`, `DPI` with the values in Global Constraints.

- [ ] **Step 1: Write the failing test**

```python
import pytest
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import MAX_FILE_BYTES
from ledgerlens.ingest.signature import check_size, detect_kind

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff" + b"\x00" * 16
PDF = b"%PDF-1.7\n" + b"\x00" * 16

def test_kind_comes_from_content():
    assert detect_kind(PNG) == "png"
    assert detect_kind(JPEG) == "jpeg"
    assert detect_kind(PDF) == "pdf"

def test_empty_and_unknown_are_rejected():
    with pytest.raises(IngestError) as empty:
        detect_kind(b"")
    assert empty.value.code is IngestCode.EMPTY_FILE
    with pytest.raises(IngestError) as unknown:
        detect_kind(b"MZ\x90\x00")
    assert unknown.value.code is IngestCode.UNSUPPORTED_TYPE

def test_size_limit_is_exact():
    assert MAX_FILE_BYTES == 20 * 1024 * 1024
    check_size(MAX_FILE_BYTES)
    with pytest.raises(IngestError) as too_big:
        check_size(MAX_FILE_BYTES + 1)
    assert too_big.value.code is IngestCode.TOO_LARGE
```

- [ ] **Step 2: Run it and see it fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement.** The PDF signature is `%PDF-` found within the first 1024 bytes (the spec allows leading junk). PNG is `\x89PNG\r\n\x1a\n` at offset 0. JPEG is `\xff\xd8\xff` at offset 0. `detect_kind` raises `EMPTY_FILE` for empty input and `UNSUPPORTED_TYPE` otherwise.

- [ ] **Step 4: Run the test and see it pass.** Expected: `3 passed`.

- [ ] **Step 5: Checkpoint.**

### Task 3: Safe input paths and the isolated runner

**Files:**
- Create: `src/ledgerlens/ingest/paths.py`, `src/ledgerlens/ingest/runner.py`
- Test: `tests/phase02/test_ingest_paths_runner.py`

**Interfaces:**
- Produces: `resolve_input(path: str | Path, allowed_root: Path) -> Path`, raising `PATH_REJECTED` for a missing path, a directory, a path outside `allowed_root` after `resolve()`, or any symlink or reparse point on the path.
- Produces: `run_isolated(job_file: Path, *, timeout_s: float = DOCUMENT_TIMEOUT_S, argv: list[str] | None = None, src_dir: Path | None = None) -> dict`. The default `argv` is `[sys.executable, "-I", "-c", BOOTSTRAP, str(job_file), str(src_dir)]`, where `BOOTSTRAP` inserts `sys.argv[2]` into `sys.path` and calls `ledgerlens.ingest.worker.main(Path(sys.argv[1]))`. It raises `TIMEOUT` on timeout and `PARSE_FAILED` for a non-zero exit, output that is not a JSON object, or stdout over `MAX_WORKER_STDOUT_BYTES`. The child environment is minimal (`SYSTEMROOT`, `TEMP`, `TMP`, `PATH`), and `cwd` is `job_file.parent`.

- [ ] **Step 1: Write the failing tests**

```python
import os, sys, time
import pytest
from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.paths import resolve_input
from ledgerlens.ingest.runner import run_isolated

def test_outside_root_is_rejected(tmp_path):
    root = tmp_path / "in"; root.mkdir()
    outside = tmp_path / "secret.pdf"; outside.write_bytes(b"%PDF-")
    with pytest.raises(IngestError) as e:
        resolve_input(root / ".." / "secret.pdf", root)
    assert e.value.code is IngestCode.PATH_REJECTED

def test_directory_is_rejected(tmp_path):
    with pytest.raises(IngestError):
        resolve_input(tmp_path, tmp_path)

def test_symlink_is_rejected_when_the_os_allows_it(tmp_path):
    target = tmp_path / "a.pdf"; target.write_bytes(b"%PDF-")
    link = tmp_path / "link.pdf"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlink creation is not permitted on this account")
    with pytest.raises(IngestError) as e:
        resolve_input(link, tmp_path)
    assert e.value.code is IngestCode.PATH_REJECTED

def test_timeout_kills_the_child(tmp_path):
    job = tmp_path / "job.json"; job.write_text("{}")
    start = time.monotonic()
    with pytest.raises(IngestError) as e:
        run_isolated(job, timeout_s=0.5, argv=[sys.executable, "-c", "import time; time.sleep(10)"])
    assert e.value.code is IngestCode.TIMEOUT and time.monotonic() - start < 5

def test_stdout_cap_and_exit_status(tmp_path):
    job = tmp_path / "job.json"; job.write_text("{}")
    with pytest.raises(IngestError) as big:
        run_isolated(job, argv=[sys.executable, "-c", "import sys; sys.stdout.write('x' * 5000000)"])
    assert big.value.code is IngestCode.PARSE_FAILED
    with pytest.raises(IngestError) as exited:
        run_isolated(job, argv=[sys.executable, "-c", "import sys; sys.exit(3)"])
    assert exited.value.code is IngestCode.PARSE_FAILED and "3" in exited.value.detail

def test_returns_parsed_json(tmp_path):
    job = tmp_path / "job.json"; job.write_text("{}")
    assert run_isolated(job, argv=[sys.executable, "-c", "print('{\"ok\": true}')"]) == {"ok": True}
```

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement.** Use `subprocess.run(..., capture_output=True, timeout=timeout_s, cwd=job_file.parent, env=minimal_env, check=False)`. On `TimeoutExpired`, raise `TIMEOUT`. Check the stdout size before parsing. Document in the module docstring that the cap is applied after capture, so the timeout is what bounds run time. Describe the boundary honestly: process-level separation, not an OS sandbox.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass, or the symlink test is skipped with the stated reason.

- [ ] **Step 5: Checkpoint.**

### Task 4: Worker intake: images and PDF page rasters

**Files:**
- Create: `src/ledgerlens/ingest/render.py`, `src/ledgerlens/ingest/worker.py`
- Test: `tests/phase02/test_ingest_worker.py`

**Interfaces:**
- Produces: `PageRaster(index: int, width_px: int, height_px: int, png: Path)` (frozen dataclass); `render_pdf(path: Path, dpi: int, out_dir: Path) -> list[PageRaster]`; `load_image(path: Path, out_dir: Path) -> list[PageRaster]`.
- Produces: `main(job_file: Path) -> int`. The job JSON is `{"source": "<copied original>", "kind": "pdf" | "png" | "jpeg", "job_dir": "<dir>", "dpi": 150}`. It writes one JSON object to stdout: `{"ok": true, "kind": ..., "pages": [{"index", "width_px", "height_px", "png"}]}` on success, or `{"ok": false, "code": "<IngestCode value>"}`. It returns 0 on success and 2 on a controlled error.
- Limits: a PDF with more than 8 pages gives `TOO_MANY_PAGES`. Width times height above 25000000, or a rendered page above 3000 × 4000, gives `TOO_MANY_PIXELS`. Images are sized with `Image.open(...).size` before any `load()`, and `Image.MAX_IMAGE_PIXELS` stays at the Pillow default. Any parse failure gives `PARSE_FAILED`.

- [ ] **Step 1: Write the failing tests.** Create the PDFs with reportlab in `tmp_path`, and the PNGs with Pillow.

```python
import json
from ledgerlens.ingest.errors import IngestCode
from ledgerlens.ingest.worker import main

def test_png_reports_size(tmp_path):
    result = run_job(tmp_path, make_png(300, 200), "png")
    assert result["pages"][0]["width_px"] == 300 and result["pages"][0]["height_px"] == 200

def test_a4_pdf_renders_at_150_dpi(tmp_path):
    result = run_job(tmp_path, make_pdf(pages=1), "pdf")
    assert abs(result["pages"][0]["width_px"] - round(595.27 * 150 / 72)) <= 1
    assert abs(result["pages"][0]["height_px"] - round(841.89 * 150 / 72)) <= 1

def test_nine_pages_is_rejected(tmp_path):
    assert run_job(tmp_path, make_pdf(pages=9), "pdf")["code"] == IngestCode.TOO_MANY_PAGES.value

def test_pixel_bomb_is_rejected_before_decoding(tmp_path):
    bomb = png_header_only(30000, 30000)           # IHDR declares 30000 x 30000, no pixel data
    result = run_job(tmp_path, bomb, "png")
    assert result["code"] == IngestCode.TOO_MANY_PIXELS.value
    assert not list(tmp_path.glob("page-*.png"))

def test_truncated_inputs_are_parse_failures_without_bytes(tmp_path):
    for data, kind in ((make_png(300, 200)[:40], "png"), (b"%PDF-1.4\n%garbage", "pdf")):
        result = run_job(tmp_path, data, kind)
        assert result["code"] == IngestCode.PARSE_FAILED.value
        assert "garbage" not in json.dumps(result) and "PNG" not in json.dumps(result)
```

Create `tests/phase02/conftest.py` with these helpers: `run_job`, `make_png`, `make_pdf`, `png_header_only`, `make_text_pdf(tmp_path, lines)`, `make_invoice_pdf`, `make_invoice_png`, and the constant `MODEL_DIR = Path("models/rapidocr")`. `run_job` writes the source and job files, calls `main`, and returns the parsed stdout JSON plus the return code under `"rc"`. Tasks 6, 8 and 12 reuse these helpers.

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement.** Use `pdfium.PdfDocument(path)`, `len(pdf)`, and `pdf[i].render(scale=dpi / 72).to_pil()`, with the names from `artifacts/phase02/pypdfium2-api.txt`. Save each page as `page-<i>.png` in `job_dir`. Use `convert("RGB")` on image input. Catch any exception from the parsers and map it to `PARSE_FAILED`, keeping the message out of the output.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 5: Coordinate conversion and transform round trips

**Files:**
- Create: `src/ledgerlens/ingest/coords.py`
- Test: `tests/phase02/test_coords.py`

**Interfaces:**
- Produces: `pdf_point_to_px(x: float, y: float, page_height_pt: float, dpi: int = 150) -> tuple[float, float]` returning `(x * dpi / 72, (page_height_pt - y) * dpi / 72)`; `px_point_to_pdf(x_px, y_px, page_height_pt, dpi=150) -> tuple[float, float]` as its inverse; `pdf_box_to_px(x0, y0, x1, y1, page_height_pt, dpi=150) -> BoundingBox`; `quad_to_box(quad: Sequence[tuple[float, float]]) -> BoundingBox` (axis-aligned envelope of an OCR quadrilateral).
- Uses `geometry.apply_chain` and `geometry.invert_chain` from `ledgerlens.domain.geometry` for orientation changes. Read their signatures in the file before using them.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from hypothesis import given, strategies as st
from ledgerlens.ingest.coords import pdf_point_to_px, px_point_to_pdf

def test_a4_origin_and_corner():
    x, y = pdf_point_to_px(72.0, 841.89 - 72.0, 841.89, dpi=150)
    assert (round(x, 6), round(y, 6)) == (150.0, 150.0)

@given(
    x=st.floats(0, 2000), y=st.floats(0, 3000), h=st.floats(100, 3000),
    dpi=st.sampled_from([72, 150, 300]),
)
def test_round_trip(x, y, h, dpi):
    px = pdf_point_to_px(x, y, h, dpi)
    back = px_point_to_pdf(*px, h, dpi)
    assert back[0] == pytest.approx(x, abs=1e-6) and back[1] == pytest.approx(y, abs=1e-6)
```

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the four functions as stated, with no rounding inside them.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 6: Native text tokens from the PDF text layer

**Files:**
- Create: `src/ledgerlens/ingest/pdf_text.py`
- Test: `tests/phase02/test_native_text.py`

**Interfaces:**
- Produces: `NativeLine(text: str, box: BoundingBox)` (frozen dataclass, box in `px_topleft_v1` at 150 dpi); `native_lines(pdf_path: Path, page_index: int, dpi: int = 150) -> list[NativeLine]`.
- Words are split where the horizontal gap between characters exceeds 0.3 times the mean character width. Lines are grouped when their vertical overlap exceeds half of the smaller height. Lines are returned top to bottom.

- [ ] **Step 1: Write the failing tests.** Build a reportlab PDF with `Invoice No: INV-100234` at `(72, 700)` and `Total: 1,250.00 USD` at `(72, 600)`.

```python
def test_two_lines_in_reading_order(tmp_path):
    lines = native_lines(make_text_pdf(tmp_path, [(72, 700, "Invoice No: INV-100234"), (72, 600, "Total: 1,250.00 USD")]), 0)
    assert [l.text for l in lines] == ["Invoice No: INV-100234", "Total: 1,250.00 USD"]
    assert lines[0].box.y0 < lines[1].box.y0

def test_boxes_stay_on_the_page_raster(tmp_path):
    lines = native_lines(make_text_pdf(tmp_path, [(72, 700, "Invoice No: INV-100234")]), 0)
    box = lines[0].box
    assert 0 <= box.x0 < box.x1 <= round(595.27 * 150 / 72) and 0 <= box.y0 < box.y1 <= round(841.89 * 150 / 72)

def test_text_free_page_gives_no_lines(tmp_path):
    assert native_lines(make_text_pdf(tmp_path, []), 0) == []
```

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** with `pdf[page_index].get_textpage()`, `count_chars()`, `get_charbox(i)`, and `get_text_range(...)`, using the names recorded in `artifacts/phase02/pypdfium2-api.txt`. Convert each character box with `pdf_box_to_px` from Task 5.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 7: Orientation transform and skew estimate

**Files:**
- Create: `src/ledgerlens/ingest/preprocess.py`
- Test: `tests/phase02/test_preprocess.py`

**Interfaces:**
- Produces: `orientation_chain(is_upside_down: bool, width: int, height: int) -> tuple[Transform, ...]`, returning `(Transform(kind="rotate180"),)` when true and `()` otherwise; `estimate_skew_degrees(gray: np.ndarray) -> float`, which searches angles from −5.0 to +5.0 in steps of 0.1 and maximises the variance of the row-sum profile of the binarised image.
- Deskew is not part of the baseline unless the rule in Task 14 enables it. Its code exists only for that ablation.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from PIL import Image, ImageDraw
from ledgerlens.ingest.preprocess import estimate_skew_degrees, orientation_chain

def stripes(angle: float) -> np.ndarray:
    img = Image.new("L", (800, 600), 255)
    draw = ImageDraw.Draw(img)
    for y in range(100, 500, 40):
        draw.rectangle((100, y, 700, y + 10), fill=0)
    return np.array(img.rotate(angle, resample=Image.BILINEAR, fillcolor=255))

def test_straight_page_has_no_skew():
    assert abs(estimate_skew_degrees(stripes(0.0))) < 0.2

def test_two_degree_skew_is_recovered():
    assert abs(estimate_skew_degrees(stripes(2.0)) - 2.0) < 0.3

def test_upside_down_page_gets_a_rotate180_transform():
    assert [t.kind for t in orientation_chain(True, 800, 600)] == ["rotate180"]
    assert orientation_chain(False, 800, 600) == ()
```

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the two functions. Use the sign convention of Pillow's `rotate` in the estimator, and check it with the 2-degree test.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 8: OCR engine adapter with integrity check and real inference

**Files:**
- Create: `src/ledgerlens/ocr/engine.py`
- Test: `tests/phase02/test_ocr_engine.py`

**Interfaces:**
- Produces: `OcrLine(text: str, score: float, box: BoundingBox, quad: tuple[tuple[float, float], ...])` (frozen dataclass); `class LineOcr` with `__init__(self, model_dir: Path, pins: tuple[ModelPin, ...] = MODEL_PINS)`, which calls `verify_model_file` for every pin before it builds the engine. It builds RapidOCR with the explicit model-path and CPU-provider keys recorded in `artifacts/phase02/rapidocr-config-keys.txt`. Also `recognize(self, image: PIL.Image.Image) -> list[OcrLine]` and `engine_revision: str` = `"rapidocr-3.10.0+ppocrv6-small-det-rec+ppocrv4-cls"`.
- The `box` is `quad_to_box(quad)` from Task 5, and boxes are in the input image's pixel grid.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from PIL import Image, ImageDraw, ImageFont
from ledgerlens.ocr.pins import MODEL_PINS, ModelIntegrityError
from ledgerlens.ocr.engine import LineOcr

def test_refuses_to_load_a_wrong_model(tmp_path):
    for pin in MODEL_PINS:
        (tmp_path / pin.filename).write_bytes(b"wrong")
    with pytest.raises(ModelIntegrityError):
        LineOcr(tmp_path)

def test_reads_known_text_on_cpu(tmp_path):
    font = ImageFont.truetype("assets/fonts/liberation/LiberationSans-Regular.ttf", 36)
    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((40, 60), "INVOICE 12345", fill="black", font=font)
    lines = LineOcr(MODEL_DIR).recognize(img)
    text = " ".join(l.text for l in lines).lower()
    assert "invoice" in text and "12345" in text
    for l in lines:
        assert 0 <= l.box.x0 < l.box.x1 <= 900 and 0 <= l.box.y0 < l.box.y1 <= 200
        assert 0.0 <= l.score <= 1.0

def test_blank_page_gives_no_real_text():
    lines = LineOcr(MODEL_DIR).recognize(Image.new("RGB", (400, 300), "white"))
    assert all(len(l.text.strip()) <= 1 for l in lines)
```

`MODEL_DIR` is `Path("models/rapidocr")`. Check the font filename in `assets/fonts/liberation/` first, and use the file that exists. The first test should construct its own `tmp_path` model directory with wrong bytes, and the other two use `MODEL_DIR`.

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the adapter with the config keys from `artifacts/phase02/rapidocr-config-keys.txt`. Convert the PIL image to a numpy array in RGB before calling the engine. Map the engine's quadrilaterals to `OcrLine`. Keep the result order from the engine.

- [ ] **Step 4: Run them and see them pass.** Expected: the wrong-model test passes at once, and the two inference tests pass with real CPU inference. Save the output in `artifacts/phase02/ocr-smoke.txt`, with timestamp and exit code.

- [ ] **Step 5: Checkpoint.**

### Task 9: Classifier with abstention

**Files:**
- Create: `src/ledgerlens/classify/rules.py`
- Test: `tests/phase02/test_classify.py`

**Interfaces:**
- Produces: `ClassResult(label: Literal["invoice","po","gr","unknown"], scores: dict[str, int])` (frozen dataclass); `classify(text: str) -> ClassResult`.
- Keyword lists (case-insensitive, whitespace collapsed; a score is the number of distinct keywords present as substrings):
  - `invoice`: `invoice`, `invoice no`, `invoice number`, `amount due`, `bill to`
  - `po`: `purchase order`, `po number`, `po no`, `ship to`, `buyer`
  - `gr`: `goods receipt`, `gr number`, `gr no`, `received by`, `receipt`
- Decision: the label is the top class only when its score is at least 2 and it leads the runner-up by at least 1. Otherwise the label is `unknown`, which is an abstention.

- [ ] **Step 1: Write the failing tests**

```python
from ledgerlens.classify.rules import classify

def test_invoice_text_is_labelled():
    assert classify("INVOICE\nInvoice No 77\nAmount due 10.00").label == "invoice"

def test_purchase_order_text_is_labelled():
    assert classify("PURCHASE ORDER\nPO Number 9\nShip to: Depot").label == "po"

def test_goods_receipt_text_is_labelled():
    assert classify("GOODS RECEIPT\nGR No 4\nReceived by: J").label == "gr"

def test_one_keyword_abstains():
    assert classify("Invoice").label == "unknown"

def test_tie_abstains():
    assert classify("Invoice No 1. Purchase order PO No 2.").label == "unknown"

def test_blank_text_abstains_with_zero_scores():
    result = classify("   ")
    assert result.label == "unknown" and set(result.scores.values()) == {0}
```

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the lists and the decision rule exactly as written.

- [ ] **Step 4: Run them and see them pass.** Expected: `6 passed`.

- [ ] **Step 5: Checkpoint.**

### Task 10: Extraction schema and value parsers

**Files:**
- Create: `src/ledgerlens/extract/schema.py`, `money.py`, `dates.py`, `tokens.py`
- Test: `tests/phase02/test_parsers.py`

**Interfaces:**
- Produces: `Token(text: str, box: BoundingBox, page_index: int, source: Literal["native_text","ocr"], score: float | None)` (frozen).
- Produces: `parse_money(raw: str, currency: str) -> FieldValue` and `parse_date(raw: str) -> FieldValue`. Both return a phase 01 `FieldValue`; `raw` is kept on every non-NULL result.
- Produces: `ExtractedLine` with `line_ref` (pattern `^L[0-9]{3}$`), `sku`, `description`, `quantity`, `unit`, `unit_price`, `tax_rate_percent`, `line_total`, `tax_amount`, each a `FieldValue`. `unit_price`, `line_total` and `tax_amount` hold `Money`. `quantity` and `tax_rate_percent` hold the canonical decimal string as `normalized`, because phase 01 `FieldValue.normalized` does not accept `Decimal`; the scorer converts them with `Decimal(...)`. `sku`, `description` and `unit` hold `str`. `ExtractedDocument` with `document_sha256` (64 hex), `route` (`native_text`, `ocr`, or `none`), `kind` (`invoice`, `po`, `gr`, `unknown`), `header: Header`, `lines: tuple[ExtractedLine, ...]` (at most 50), and `provenance: Provenance`. `Provenance` has `engine_revision: str | None`, `dpi: int`, `created_at` (UTC, timezone aware), and `transform_chain: tuple[Transform, ...]`. All models use `ConfigDict(extra="forbid", frozen=True, strict=True)`.
- Currency exponents: `USD`, `EUR`, `GBP`, `TRY` have exponent 2. Any other currency gives `UNSUPPORTED`.
- Date formats are the three emitted by `_format_date` in `src/ledgerlens/synthetic/layout.py`. Read that function before writing the parser, and cover exactly those three styles. Slash dates are ambiguous when both readings are valid and differ.

- [ ] **Step 1: Write the failing tests**

```python
from datetime import date
from decimal import Decimal
from ledgerlens.extract.money import parse_money
from ledgerlens.extract.dates import parse_date
from ledgerlens.domain.values import FieldState, Money

def test_money_forms():
    assert parse_money("1,250.00", "USD").normalized == Money(amount=Decimal("1250.00"), currency="USD", exponent=2)
    assert parse_money("1.250,00", "EUR").normalized.amount == Decimal("1250.00")
    assert parse_money("1,250", "USD").normalized.amount == Decimal("1250.00")
    assert parse_money("12.5", "USD").normalized.amount == Decimal("12.50")

def test_money_states():
    assert parse_money("abc", "USD").state is FieldState.INVALID
    assert parse_money("", "USD").state is FieldState.NULL
    assert parse_money("1.00", "XYZ").state is FieldState.UNSUPPORTED

def test_dates():
    assert parse_date("2026-12-03").normalized == date(2026, 12, 3)
    assert parse_date("13/12/2026").normalized == date(2026, 12, 13)
    assert parse_date("03/12/2026").state is FieldState.AMBIGUOUS
    assert parse_date("31/02/2026").state is FieldState.INVALID
```

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement.** For money, the decimal separator is the last `.` or `,` followed by exactly two digits. A single separator followed by three digits is a thousands separator. Remove all other separators. A value with one decimal digit is padded to two. A value with no decimal part gets `.00`. For dates, a slash date gives two readings (DD/MM and MM/DD); if both are valid and differ, return `AMBIGUOUS`; if one is valid, return it; if neither is valid, return `INVALID`.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 11: Header and line extraction

**Files:**
- Create: `src/ledgerlens/extract/labels.py`, `header.py`, `lines.py`
- Test: `tests/phase02/test_extract_header_lines.py`

**Interfaces:**
- Produces: `extract_header(tokens: Sequence[Token], kind: DocumentKind) -> Header` and `extract_lines(tokens: Sequence[Token]) -> tuple[ExtractedLine, ...]`.
- `labels.py` holds the fixed vocabulary. Label phrases match case-insensitively on word boundaries. Each field's candidates are listed in the table below.

| Field | Label phrases |
|---|---|
| `document_number` | `invoice no`, `invoice number`, `invoice #`, `document no`, `document number`, `gr number`, `gr no`, and `po number` only when `kind` is `po` or `gr` |
| `po_reference` | `po number`, `po no`, `po reference`, `purchase order`, and `po number` only when `kind` is `invoice` |
| `document_date` | `invoice date`, `order date`, `receipt date`, `issue date` |
| `due_date` | `due date`, `payment due` |
| `currency` | `currency` |
| `subtotal` | `subtotal`, `sub total` |
| `tax_total` | `tax total`, `total tax`, `vat total`, `sales tax` |
| `total` | `total`, `total due`, `amount due`, `grand total` |
| `supplier_name` | `supplier`, `vendor`, `seller` |
| `supplier_tax_id` | `tax id`, `vat number`, `vat no` |

- Rules: a label's value is the nearest token to its right on the same line, or the first token below it inside the same column band. If a field has two candidates with different parsed values, the state is `AMBIGUOUS`. A candidate on a line that contains `sub` or `tax` is never a `total` candidate. A label that appears with no value gives `NULL`. `labels.py` does not use the synthetic generator's templates.
- Line table: the header row has at least two of `description`, `item`, `qty`, `quantity`, `unit`, `price`, `amount`, `sku`, `tax`. A row whose text contains `subtotal`, `total`, `tax`, `vat` or `balance` ends the table. Rows are grouped by vertical centre within half the median token height. Columns come from header x-centres. Line references are `L001`, `L002`, and so on.

- [ ] **Step 1: Write the failing tests** using hand-made token fixtures with known boxes.

```python
from decimal import Decimal
from ledgerlens.domain.values import FieldState
from ledgerlens.extract.header import extract_header
from ledgerlens.extract.lines import extract_lines

def test_subtotal_is_not_total():
    # "Subtotal" 1,000.00 on the row above "Total" 1,100.00; "Currency" "USD" on its own row.
    tokens = [tok("Subtotal", 300, 700, 380, 712), tok("1,000.00", 450, 700, 500, 712),
              tok("Total", 300, 720, 340, 732), tok("1,100.00", 450, 720, 500, 732),
              tok("Currency", 10, 40, 60, 52), tok("USD", 70, 40, 100, 52)]
    h = extract_header(tokens, "invoice")
    assert h.total.state is FieldState.PRESENT and h.total.normalized.amount == Decimal("1100.00")
    assert h.subtotal.normalized.amount == Decimal("1000.00")

def test_two_totals_with_different_values_are_ambiguous():
    tokens = [tok("Total", 300, 720, 340, 732), tok("1,100.00", 450, 720, 500, 732),
              tok("Total", 300, 760, 340, 772), tok("1,150.00", 450, 760, 500, 772)]
    assert extract_header(tokens, "invoice").total.state is FieldState.AMBIGUOUS

def test_summary_rows_are_not_lines():
    # Header row at y=300: Description, Qty, Unit, Price, Amount. Item rows at y=320 (Widget, qty 2, 10.00, 20.00)
    # and y=340 (Gadget, qty 1, 5.00, 5.00). Summary row at y=360: "Subtotal" 25.00.
    tokens = table_tokens()  # the fixture above, built with tok()
    lines = extract_lines(tokens)
    assert len(lines) == 2
    assert lines[0].description.normalized == "Widget" and lines[0].quantity.normalized == "2"
    assert lines[1].line_ref == "L002"

def test_po_number_on_invoice_is_po_reference():
    h = extract_header([tok("PO Number:", 10, 40, 80, 52), tok("PO-77", 100, 40, 140, 52)], "invoice")
    assert h.po_reference.normalized == "PO-77" and h.document_number.state is FieldState.NULL

def test_missing_label_gives_null():
    h = extract_header([tok("Invoice", 10, 10, 50, 22), tok("Total", 300, 720, 340, 732)], "invoice")
    assert h.due_date.state is FieldState.NULL
```

`tok(text, x0, y0, x1, y1)` builds a `Token` with `source="native_text"`, `score=None`, `page_index=0`, and a `BoundingBox` of those coordinates. `table_tokens()` returns the Task 11 table fixture as a list of `tok` calls: the header row, two item rows, and the `Subtotal` row, all as described in the comments.

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the vocabulary, the value rules and the table reader as described.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 12: Document pipeline

**Files:**
- Create: `src/ledgerlens/pipeline.py`
- Test: `tests/phase02/test_pipeline.py`

**Interfaces:**
- Produces: `process_document(path: Path, allowed_root: Path, work_dir: Path, route: Literal["native", "ocr"], ocr: LineOcr | None = None) -> ExtractedDocument`.
- The steps are: `resolve_input`; copy the original to `work_dir` and hash the original bytes; `run_isolated` with a job file (Task 4 contract); tokens from `native_lines` (route `native`, PDF only) or `LineOcr.recognize` on each page PNG (route `ocr`); `classify` on the joined text; `extract_header` and `extract_lines`; assemble `ExtractedDocument` with `Provenance`. If the native route is asked for an image, it raises `IngestError(UNSUPPORTED_TYPE)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_native_route_extracts_a_generated_invoice(tmp_path):
    doc = process_document(make_invoice_pdf(tmp_path), tmp_path, tmp_path / "work", "native")
    assert doc.kind == "invoice"
    assert doc.header.document_number.normalized == "INV-100234"
    assert doc.header.total.normalized.amount == Decimal("1250.00")

def test_blank_pdf_is_unknown_with_null_fields(tmp_path):
    doc = process_document(make_text_pdf(tmp_path, []), tmp_path, tmp_path / "work", "native")
    assert doc.kind == "unknown"
    assert doc.header.total.state is FieldState.NULL and doc.lines == ()

def test_ocr_route_reads_the_invoice_number(tmp_path):
    doc = process_document(make_invoice_png(tmp_path), tmp_path, tmp_path / "work", "ocr", ocr=LineOcr(MODEL_DIR))
    assert norm_identifier(doc.header.document_number.normalized) == "INV100234"
```

`make_invoice_pdf` writes a reportlab invoice with these lines: `INVOICE`, `Invoice No: INV-100234`, `Invoice Date: 2026-12-01`, `Due Date: 2026-12-31`, `Total: 1,250.00 USD`. `make_invoice_png` renders the same page at 150 dpi with pypdfium2. Do not change the assertions if OCR misreads a value. Record the failure in the baseline and report it.

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the pipeline with the interfaces above. Store the copied original and the page PNGs under `work_dir`.

- [ ] **Step 4: Run them and see them pass.** Expected: the native tests pass. The OCR test passes if the OCR reads the number. If it does not, the expected result is a documented OCR limitation, not a loosened assertion.

- [ ] **Step 5: Checkpoint.**

### Task 13: Scoring, normalisation, localisation and the scoring document

**Files:**
- Create: `src/ledgerlens/eval/normalize.py`, `scorer.py`, `localisation.py`, `docs/evaluation/phase02-scoring.md`
- Test: `tests/phase02/test_scorer.py`

**Interfaces:**
- Produces: `norm_text(s: str) -> str` (NFKC, casefold, whitespace collapsed, stripped); `norm_identifier(s: str) -> str` (NFKC, casefold, `[a-z0-9]` only); `score_header(pred: Header, gt: Header) -> dict[str, str]` (per-field outcome: `correct`, `wrong`, `missing`, `flagged`, `extra`, `both_absent`); `summarise(outcomes_list) -> dict` (per-field counts, and `micro` with `precision`, `recall`, `f1`); `score_lines(pred: Sequence[ExtractedLine], gt: Sequence[LineItem]) -> dict` with keys `tp`, `fp`, `fn` and `field_accuracy` (the share of matched pairs whose description, quantity and line total are all equal); `iou(a: BoundingBox, b: BoundingBox) -> float`.
- Outcome rules: a PRESENT ground truth with a matching PRESENT prediction is `correct`. A PRESENT ground truth with a different PRESENT prediction is `wrong`. A PRESENT ground truth with a NULL or UNKNOWN prediction is `missing`. A PRESENT ground truth with an AMBIGUOUS, INVALID or UNSUPPORTED prediction is `flagged`. A NULL ground truth with a PRESENT prediction is `extra`. A NULL ground truth with a non-PRESENT prediction is `both_absent`.
- Micro metrics: precision is `correct / (correct + wrong + extra)`, and recall is `correct / (correct + wrong + missing + flagged)`. Each is 0 when its denominator is 0. F1 is the harmonic mean.
- Line alignment: similarity is `0.5 * SequenceMatcher(norm_text(desc_pred), norm_text(desc_gt)).ratio() + 0.5 * amount_match`, where `amount_match` is 1 when the line totals are equal and 0 otherwise. Build the matrix and solve with `scipy.optimize.linear_sum_assignment` on `-similarity`. Accept a pair only when similarity is at least 0.75.
- IoU is the intersection area over the union area of two boxes.

- [ ] **Step 1: Write the failing tests** with hand-calculated values.

```python
def _pres(value):
    return FieldValue(state=FieldState.PRESENT, raw=str(value), normalized=value)

def test_hand_calculated_header_counts():
    usd_100 = Money(amount=Decimal("100.00"), currency="USD", exponent=2)
    gt = Header(document_number=_pres("INV-1"), total=_pres(usd_100), due_date=_pres(date(2026, 1, 2)))
    pred = Header(document_number=_pres("inv 1"), total=_pres(usd_100), currency=_pres("USD"))
    outcomes = score_header(pred, gt)
    assert outcomes["document_number"] == "correct" and outcomes["total"] == "correct"
    assert outcomes["due_date"] == "missing" and outcomes["currency"] == "extra"
    micro = summarise([outcomes])["micro"]          # correct 2, missing 1, extra 1
    assert micro["precision"] == pytest.approx(2 / 3) and micro["recall"] == pytest.approx(2 / 3)

def test_iou_of_half_overlap():
    assert iou(BoundingBox(x0=0, y0=0, x1=10, y1=10), BoundingBox(x0=5, y0=0, x1=15, y1=10)) == pytest.approx(1 / 3)

def test_lines_align_regardless_of_order():
    # GT: "Widget" total 20.00 USD (L001), "Gadget" total 5.00 USD (L002). Prediction: the same two lines, swapped.
    result = score_lines(pred_swapped, gt_two_lines)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0) and result["field_accuracy"] == 1.0

def test_low_similarity_is_not_matched():
    # GT: "Widget" total 20.00 USD. Prediction: "Zzz" total 1.00 USD.
    result = score_lines(pred_unrelated, gt_widget)
    assert (result["tp"], result["fp"], result["fn"]) == (0, 1, 1)
```

The fixtures are built as objects from the stated values: `gt_header` and `pred_header` are `Header` objects, and the line fixtures are `LineItem` and `ExtractedLine` objects with priced fields (`unit_price`, `line_total` and `tax_amount` set together, tax 0.00). `matched_accuracy` is the exact field-accuracy dictionary the scorer returns for two exact matches; the test asserts the keys the scorer defines in Task 13 and no others.

- [ ] **Step 2: Run them and see them fail.** Expected: FAIL (ImportError).

- [ ] **Step 3: Implement** the modules. Write `docs/evaluation/phase02-scoring.md` from the rules above, before the baseline run. It must hold: the normalisation rules, the outcome table, the metric formulas, the alignment rule and threshold, the IoU threshold of 0.5 for localisation, and the statement that the rules were fixed before any baseline run.

- [ ] **Step 4: Run them and see them pass.** Expected: all pass.

- [ ] **Step 5: Checkpoint.**

### Task 14: Ablation, baseline runs and the validation-only guard

**Files:**
- Create: `scripts/run_ablation.py`, `scripts/run_baseline.py`, `tests/phase02/test_validation_only.py`
- Output (not committed): `artifacts/phase02/`, `docs/evaluation/phase02-baseline.md` (numbers only)

**Interfaces:**
- `run_baseline.py --dataset {synthetic,fatura} --route {native,ocr} [--limit N]` reads only index rows with `split == "validation"`, and exits with code 2 on any other split. It writes one JSON per document to `artifacts/phase02/runs/<dataset>-<route>/` and a summary to `artifacts/phase02/summary-<dataset>-<route>.json`. The summary holds the metrics from Task 13, latency p50 and p95 per page, peak resident memory from psutil, the engine revision, the model SHA-256 values, the git HEAD, the UTC timestamp and the command line.
- `run_ablation.py` builds 30 validation invoices, chosen as the first 30 invoice documents when sorted by `document_id`. It creates a rotated copy of each page at ±2 degrees and runs OCR with deskew off and on. It computes mean line-level F1 on the clean set and on the rotated set, applies the rule below, and writes `artifacts/phase02/ablation-deskew.json` and the decision text.
- Pre-registered rule (D12): deskew is enabled only if mean line F1 on the rotated set rises by at least 0.01 and clean-set F1 falls by no more than 0.005. Otherwise deskew stays off and the decision text says `disabled: no measured gain`.

- [ ] **Step 1: Write the failing guard test**

```python
import pathlib, subprocess, sys

SEALED_TERMS = ("ledgerlens-sealed", "locked_test")
PHASE02_FILES = [
    pathlib.Path("scripts/run_baseline.py"),
    pathlib.Path("scripts/run_ablation.py"),
    pathlib.Path("src/ledgerlens/pipeline.py"),
    *[p for pkg in ("ingest", "ocr", "classify", "extract", "eval") for p in pathlib.Path("src/ledgerlens", pkg).rglob("*.py")],
]

def test_phase02_code_never_references_the_sealed_location():
    for path in PHASE02_FILES:
        text = path.read_text(encoding="utf-8")
        assert not any(term in text for term in SEALED_TERMS), path

def test_baseline_refuses_non_validation_splits():
    result = subprocess.run(
        [sys.executable, "scripts/run_baseline.py", "--dataset", "synthetic", "--route", "native", "--split", "calibration"],
        capture_output=True,
    )
    assert result.returncode == 2
```

The sealed-location terms are checked for phase 02 code only. The split name `calibration` is allowed in the refusal logic, and the second test checks that refusal.

- [ ] **Step 2: Run the guard test and see it fail.** Expected: FAIL (the scripts do not exist yet).

- [ ] **Step 3: Implement the two scripts.** The validation index is `data/synthetic/validation/index.jsonl`. The FATURA validation rows come from `manifests/index/fatura_dev_index.jsonl`, with `split == "validation"` checked, and the files come from the converted directory under `data/interim/fatura/converted`. Read the exact path keys from the first line of each index before coding the loader, and record them in the summary.

- [ ] **Step 4: Run the guard test and see it pass.** Expected: `2 passed`.

- [ ] **Step 5: Run the ablation.** Run `LedgerLens/Scripts/python.exe scripts/run_ablation.py`. Expected: `artifacts/phase02/ablation-deskew.json` exists with the decision. If the rule enables deskew, stop and record the decision. Implementing an arbitrary-angle transform is then a separate geometry change, to be planned before the baseline runs.

- [ ] **Step 6: Run the baselines.** Run the four combinations: synthetic native, synthetic OCR, FATURA OCR (native is not applicable to images), and FATURA native only if its archive includes PDFs. Expected: four summaries, each with a timestamp, an exit code and the metrics. Write `docs/evaluation/phase02-baseline.md` from the summaries, with numbers only and no document text.

- [ ] **Step 7: Checkpoint.**

### Task 15: Gate evidence, receipt and state

**Files:**
- Create: `planning/receipts/02.md`
- Modify: `planning/STATE.md`

- [ ] **Step 1: Run the fresh suite and save the exit code.** Run `LedgerLens/Scripts/python.exe -m pytest tests/phase00 tests/phase01 tests/phase02 -q`, capturing the exit code in the log as `PYTEST_EXIT=<n>` with start and end timestamps, to `artifacts/phase02/pytest-gate.txt`.

- [ ] **Step 2: Record the GPU decision.** Run `LedgerLens/Scripts/python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` and save the output. Record in the receipt: the RapidOCR GPU path (`onnxruntime-gpu`) is not installed and not verified against this stack, so the GPU OCR benchmark is a documented deferral to phase 03 (D13). Do not write a CUDA result for OCR.

- [ ] **Step 3: Write the receipt** in the HANDOFF template, with each exit-gate item as a row (command, exit code, evidence path, PASS, FAIL or NOT_RUN). Each item needs fresh evidence from this session. Mark the phase PASS only when every mandatory row has fresh evidence. Otherwise mark it PARTIAL and write the exact next step.

- [ ] **Step 4: Update `planning/STATE.md`** with the phase status, completed gates, receipt path, evidence paths, the deferrals, and the next exact action. If PASS, advance the active phase to 03 and leave phase 03 unstarted.

- [ ] **Step 5: Checkpoint.** Run `git status --short` and check that it lists only the expected paths. Do not commit.

## Self-Review Notes

- Spec coverage: D1 (Tasks 1, 8), D2 (Tasks 4, 6), D3 (Tasks 5, 6), D4 (Tasks 2, 4), D5 (Tasks 3, 12), D6 (Tasks 3, 4), D7 (Tasks 8, 12), D8 (Tasks 7, 14), D9 (Task 9), D10 (Tasks 10, 11), D11 (Task 13), D12 (Task 14), D13 (Task 15), D14 (Task 1). The metrics in spec section 6 are in Tasks 13 and 14. The gate items in spec section 7 are in Tasks 8, 12, 13, 14 and 15.
- Type consistency: `Token`, `OcrLine`, `NativeLine`, `PageRaster`, `ExtractedLine`, `ExtractedDocument` and `Provenance` are each defined once, in the task that owns them, and used by name in later tasks.
- The `DocumentKind` used in Task 11 comes from `ledgerlens.domain.documents`, which already defines it.
- Review Focus items are each tied to a named test (Tasks 4, 10, 11, 9 and 12).
