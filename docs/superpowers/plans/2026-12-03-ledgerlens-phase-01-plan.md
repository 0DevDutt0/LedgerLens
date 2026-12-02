# LedgerLens Phase 01 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline, per the project CLAUDE.md; no subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the canonical schemas, licensed development data, reproducible generator and split manifests, duplicate and leakage checks, and a sealed locked test, with receipt `planning/receipts/01.md`.

**Architecture:** `src/ledgerlens/` holds a pure domain layer (Pydantic v2 schemas, geometry), a dataset layer (registry, splits, duplicates, manifests, FATURA conversion) and a synthetic generator with one layout model rendered twice (Pillow raster, reportlab text-layer PDF). Tests live in `tests/phase01/`.

**Tech Stack:** Python 3.12.10 venv `LedgerLens\`; Pydantic 2.14.4; Pillow 13.0.0; reportlab 5.1.3; Hypothesis 6.170.27; pytest 9.2.0; uv for the lock.

**Spec:** `docs/superpowers/specs/2026-12-03-ledgerlens-phase-01-design.md` (approved 2026-12-03). Conflicts resolve against the spec.

## Global Constraints

- Interpreter for every command: `E:\project\LedgerLens\LedgerLens\Scripts\python.exe`. Environment: `PIP_CACHE_DIR=E:\cache\pip`, `HF_HOME=E:\cache\hf`, offline defaults (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `USE_HUB_KERNELS=NO`).
- Pins: `pydantic==2.14.4`, `pillow==13.0.0`, `reportlab==5.1.3`, plus the phase 00 set. No other new packages.
- Downloads approved: FATURA2.zip (690,717,658 bytes, Zenodo 10371464) and the Liberation fonts (SIL OFL 1.1). No other downloads.
- No commits, no pushes, no fetches. `data/`, `artifacts/` and sealed material stay out of git. Generated data is CC BY 4.0 (user answer). FATURA is CC BY 4.0 and needs attribution on its card.
- Money is `Decimal` only. Null is never replaced by zero. Every `ledgerlens` module imports nothing from HTTP, DB or model code (C1).
- Sealed material lives only in `E:\ledgerlens-sealed\`. Dev code and scripts may not reference that path, except `scripts/generate_locked_test.py` (tested).
- Synthetic names come from word lists in code, with no real companies or people.
- Context7 is called for each library's API before coding (pydantic, pillow, reportlab), as the user's CLAUDE.md requires.
- A PASS needs fresh command output in `artifacts/phase01/`. Mocks only in unit tests.

## Review Focus

1. A null field turned into zero or "" → schema rejects (test: `NULL` with a value fails).
2. A group split across two splits → leakage test fails.
3. Generator output changes between runs → determinism test fails (same seed, same SHA-256 for JSON, PNG and PDF).
4. A box outside its page, or with zero area → geometry test fails.
5. A near copy with one changed pixel lands in another split → duplicate test fails.

---

### Task 1: Approved pins and fonts

**Files:** `requirements.in`, `requirements.lock`, `assets/fonts/liberation/` (TTF, LICENSE, SHA256SUMS.txt).

- [ ] **Step 1:** add `pydantic==2.14.4`, `pillow==13.0.0`, `reportlab==5.1.3` to `requirements.in`.
- [ ] **Step 2:** `& '...\python.exe' -m pip install 'reportlab==5.1.3' 'pydantic==2.14.4' 'pillow==13.0.0'`. Expected: exit 0; pydantic and pillow already present at these versions.
- [ ] **Step 3: fonts.** Download the latest `liberation-fonts-ttf-*.tar.gz` release asset from https://github.com/liberationfonts/liberation-fonts/releases. Extract to `assets/fonts/liberation/` (Sans, Serif and Mono Regular and Bold, plus LICENSE). Write `SHA256SUMS.txt`. Expected: the OFL text is in LICENSE.
- [ ] **Step 4: lock.** Freeze the venv (`pip freeze > artifacts\phase01\pip-freeze-01.txt`), then recompile `requirements.lock` with the phase 00 uv command and this freeze as the constraint. Expected: exit 0; the three new pins have hashes.
- [ ] **Step 5:** `pip check` clean.

### Task 2: Value schemas (TDD)

**Files:**
- Create: `src/ledgerlens/__init__.py`, `src/ledgerlens/domain/__init__.py`, `src/ledgerlens/domain/values.py`
- Create: `tests/phase01/test_values_schema.py`
- Modify: `tests/conftest.py` (insert `src/` into `sys.path`)

**Interfaces:**

```python
class FieldState(str, Enum):      # PRESENT, NULL, UNKNOWN, AMBIGUOUS, INVALID, UNSUPPORTED
class Money(BaseModel):           # amount: Decimal; currency: str (^[A-Z]{3}$); exponent: int (2 for USD, EUR, GBP)
class FieldValue(BaseModel):      # state: FieldState; raw: str | None (max 500); normalized: Decimal | str | date | None;
                                  # evidence: tuple[Evidence, ...] (max 16); verification: "unverified" | "verified" | "rejected"
```

- [ ] **Step 1: write the failing tests**
  - Accept `PRESENT` with a normalized value.
  - Reject `PRESENT` with `normalized=None`.
  - Reject `NULL` (or `UNKNOWN`, `AMBIGUOUS`, `INVALID`, `UNSUPPORTED`) with a non-null `normalized`. This is the zero-substitution rule.
  - Reject any extra field (`extra="forbid"`).
  - Reject `raw` longer than 500 characters.
  - `Money("10.005", "USD")` is rejected, and `Money("10.00", "USD")` and `Money("0.00", "USD")` are accepted.
  - A Hypothesis property: any state other than PRESENT with a non-null value fails.
- [ ] **Step 2: run and confirm RED.** `pytest tests\phase01\test_values_schema.py -q` must fail on import.
- [ ] **Step 3: implement** `values.py` (Pydantic v2: `ConfigDict(extra="forbid", frozen=True, strict=True)`), following the Context7 pydantic docs.
- [ ] **Step 4: run and confirm GREEN.**

### Task 3: Geometry and annotation schema v1 (TDD)

**Files:** Create `src/ledgerlens/domain/geometry.py`, `src/ledgerlens/domain/annotations.py`; tests `tests/phase01/test_geometry.py`, `tests/phase01/test_annotations.py`.

**Interfaces:**

```python
class BoundingBox(BaseModel):     # x0, y0, x1, y1: float; finite; 0 <= x0 < x1; 0 <= y0 < y1
class Transform(BaseModel):       # kind: "rotate90"|"rotate180"|"rotate270"|"scale"|"crop"; params: tuple[float, ...] (max 4)
def apply_chain(box, chain, page_w, page_h) -> tuple[BoundingBox, float, float]
def invert_chain(box, chain, page_w, page_h) -> tuple[BoundingBox, float, float]
class AnnotationDocument(BaseModel):   # schema_version: Literal[1]; page_dpi: Literal[150]; pages: tuple[PageSize, ...] (max 8);
                                       # fields: tuple[AnnotatedField, ...] (max 500); each field has FieldValue and a box per page
```

- [ ] **Step 1: failing tests**
  - Zero-area or inverted boxes are rejected. Boxes outside the page are rejected by `AnnotationDocument`.
  - Hypothesis: for random boxes inside a page, `invert_chain(apply_chain(box))` returns the original within 1 px, for chains of rotate90 and scale.
  - `schema_version=2` is rejected.
  - The DPI is fixed at 150.
- [ ] **Step 2: run, confirm RED.** **Step 3: implement. Step 4: confirm GREEN.**

### Task 4: Source and licence registry (TDD)

**Files:** Create `configs/data_sources.json`, `src/ledgerlens/datasets/__init__.py`, `src/ledgerlens/datasets/registry.py`; tests `tests/phase01/test_registry.py`.

Initial entries:
- `synthetic-ledgerlens`: `source_kind` synthetic, licence `CC-BY-4.0` (user answer), status `used`.
- `fatura-v2`: Zenodo 10371464, `source_kind` third_party_synthetic, licence `cc-by-4.0`, bytes 690717658, status `pending_download` (SHA-256 filled in Task 8).
- `docile`: status `deferred`, licence `UNVERIFIED`.
- `sroie-2019`: status `excluded`.

- [ ] **Step 1: failing tests:** a `used` source without licence or SHA-256 fails; `deferred` and `excluded` need no checksum; FATURA's licence must be `cc-by-4.0`; any `source_kind` outside the allowed set fails.
- [ ] **Step 2: RED. Step 3: implement `registry.py` (`load_registry(path) -> Registry`, `validate(registry) -> list[str]`). Step 4: GREEN.**

### Task 5: Synthetic generator (TDD, determinism first)

**Files:**
- Create: `src/ledgerlens/synthetic/{__init__.py,rng.py,vendors.py,layout.py,scenarios.py,generator.py,render_raster.py,render_pdf.py}`, `scripts/generate_synthetic.py`
- Create: `tests/phase01/test_generator_determinism.py`, `test_scenarios.py`, `test_render_outputs.py`

**Interfaces:**

```python
def derive_seed(global_seed: str, split: str, index: int) -> int      # first 8 bytes of SHA-256, as int
def generate_transaction(seed: int, split: str, scenarios: frozenset[str]) -> Transaction
    # Transaction: po, grs (0-2), invoices (1-2), each a GroundTruthDocument with header, lines, scenario_labels, group_keys
def render_pages(doc: GroundTruthDocument) -> list[PageLayout]       # PageLayout: size 1275x1650 px at 150 dpi; text runs with boxes
def render_png(page: PageLayout) -> bytes                             # Pillow, deterministic
def render_jpeg(page: PageLayout) -> bytes                            # Pillow, fixed quality and subsampling
def render_pdf(doc: GroundTruthDocument) -> bytes                     # reportlab Canvas(invariant=1), text layer
```

Scenario labels (D5): `valid`, `partial_receipt`, `multiple_receipts`, `multiple_invoices`, `duplicate_invoice`, `overbilling`, `price_mismatch`, `total_error`, `tax_error`, `missing_po_reference`, `currency_mismatch`, `ambiguous_currency`, `unsupported_credit_note`.

- [ ] **Step 1: determinism first.** Test: the same `(seed, split, scenarios)` run twice gives identical JSON bytes, PNG bytes and PDF bytes (compare SHA-256). A different seed gives different hashes.
- [ ] **Step 2: arithmetic.** Each line total equals qty × unit price, quantized to the currency exponent. Subtotal is the sum of lines. Total equals subtotal plus tax, unless `total_error` or `tax_error` is in the labels.
- [ ] **Step 3: scenario injection.** For each label, generate the transaction with and without the label from the same seed. The diff shows exactly the intended change, and nothing else.
- [ ] **Step 4: references.** Every GR and invoice points to an existing PO, except in `missing_po_reference`.
- [ ] **Step 5: RED, implement, GREEN.** Save outputs to `artifacts/phase01/`.

### Task 6: Splits and duplicates (TDD)

**Files:** Create `src/ledgerlens/datasets/splits.py`, `src/ledgerlens/datasets/dupes.py`; tests `tests/phase01/test_splits.py`, `test_duplicates.py`.

**Interfaces:**

```python
def assign_split(group_key: str, seed: str, proportions: Mapping[str, float]) -> str   # SHA-256(seed|group_key) mod 1.0 against cumulative proportions
def build_splits(docs: Sequence[DocMeta], seed: str, proportions) -> dict[str, str]    # doc_id -> split; merges near-duplicate groups first
def exact_duplicates(sha256_by_doc: Mapping[str, str]) -> list[list[str]]
def dhash(png_bytes: bytes) -> int                                                     # 9x8 grayscale difference hash, 64 bits
def near_duplicate(a: int, b: int, max_hamming: int = 4) -> bool
def shingle_jaccard(text_a: str, text_b: str, k: int = 3) -> float                    # normalized word shingles
```

- [ ] **Step 1: failing tests:** no group spans two splits; a derivative with `parent_id` inherits its parent's split; the locked pool is disjoint from dev groups; a PNG with one changed pixel has dHash distance ≤ 4 and merges; an unrelated pair has distance > 4; exact duplicates are found by SHA-256; Jaccard ≥ 0.9 for near-identical text.
- [ ] **Step 2: RED. Step 3: implement. Step 4: GREEN.**

### Task 7: Development synthetic data and manifest

**Files:** `scripts/generate_synthetic.py` (run), `scripts/build_manifests.py`, `manifests/dev_synthetic.json` (committed), `data/synthetic/dev/` (ignored).

- [ ] **Step 1:** generate `train` 1,200, `validation` 200, `calibration` 150 documents with `--global-seed` recorded in the manifest. Expected: counts match.
- [ ] **Step 2:** build `manifests/dev_synthetic.json`: per-file SHA-256 and bytes, counts per split and per scenario, the seed (the dev seed is not secret, so it is recorded in full), and the generator version = SHA-256 of the `src/ledgerlens/synthetic` tree.
- [ ] **Step 3:** re-hash a random 5% sample of files against the manifest. Expected: 0 mismatches.
- [ ] **Step 4:** write the dataset card `docs/datasets/synthetic-ledgerlens.md` (licence CC BY 4.0, synthetic, fictional names, scenarios, counts, limitations).

### Task 8: FATURA acquisition and conversion (approved download)

**Files:** `scripts/fetch_fatura.py`, `src/ledgerlens/datasets/fatura.py`, `configs/fatura_label_map.json`, `manifests/fatura_dev.json`, `docs/datasets/fatura.md`; tests `tests/phase01/test_fatura_conversion.py`.

- [ ] **Step 1: download.** Fetch `https://zenodo.org/api/records/10371464/files/FATURA2.zip/content` to `data\raw\fatura\` (ignored). Expected: size exactly 690717658 bytes. Record SHA-256 in `configs/data_sources.json`.
- [ ] **Step 2: safe extraction.** Extract to `data\interim\fatura\`. Reject absolute paths and `..` (C6). Cap total uncompressed size at 3 GB and file count at 50,000. Record the measured extracted size.
- [ ] **Step 3: language check (evidence).** Read the JSON annotation text values. Count English invoice keywords (invoice, total, date, amount, tax, subtotal, due, item, quantity). Record the counts. If the evidence fails, FATURA is excluded and the plan goes to Task 9 with the synthetic set alone, which needs a user ruling.
- [ ] **Step 4: label map.** Read the 24 object classes from the annotations. Write `configs/fatura_label_map.json`: each class maps to a canonical field or `unsupported`. Test: the map is complete and every class is listed.
- [ ] **Step 5: conversion (TDD).** `fatura.py` converts one annotation file to `AnnotationDocument` (schema v1). Tests: boxes lie inside their page; the count of annotated objects equals the source count; no zero-area boxes; unmapped classes become `unsupported`.
- [ ] **Step 6:** write `manifests/fatura_dev.json` (archive SHA-256, per-template counts, the label map hash) and `docs/datasets/fatura.md` with CC BY 4.0 attribution and the synthetic statement.

### Task 9: Sealed locked test

**Files:** `scripts/generate_locked_test.py`, `manifests/locked_test.json` (committed), `docs/evaluation/locked-test-access.md`, `E:\ledgerlens-sealed\` (outside the repo, not committed).

- [ ] **Step 1: seed.** Create `E:\ledgerlens-sealed\seed.txt` from `secrets.token_hex(32)`. Commit only SHA-256(seed) as the commitment.
- [ ] **Step 2: generate** 300 locked-test documents to `E:\ledgerlens-sealed\locked\`, using a vendor pool disjoint from dev. Mark the files read-only (`attrib +R`).
- [ ] **Step 3: manifest.** `manifests/locked_test.json` holds the seed commitment, the per-file SHA-256, the counts, the generator version and the vendor-pool hash. It holds no seed and no file path into the sealed folder.
- [ ] **Step 4: access procedure.** Write `docs/evaluation/locked-test-access.md`: only phase 13 may open the set; each access is logged with date, commit, reason and receipt; no tuning on it; the set is retired and reported if compromised.
- [ ] **Step 5: leakage test.** Grep `src/`, `scripts/` and `tests/` for `ledgerlens-sealed`. Only `scripts/generate_locked_test.py` and this test file may match. Test: the locked-test groups are disjoint from every dev manifest.

### Task 10: Validation, regression and receipt

- [ ] **Step 1:** `scripts/validate_dataset.py` runs every check: manifest re-hash, split integrity, schema validation of all ground-truth JSON, geometry, duplicates on dev sets.
- [ ] **Step 2:** `pytest tests\phase00 tests\phase01 -v` → save to `artifacts\phase01\pytest-phase01.txt`. Expected: all pass.
- [ ] **Step 3:** re-run the phase 00 doctor (exit 0) as a regression check. `pip check` clean.
- [ ] **Step 4:** write `planning/receipts/01.md` (gate checks with commands, exit codes and evidence; PASS only with fresh evidence; deferrals; rulings; licences; sealed status with the commitment hash; reproduction commands). Update `planning/STATE.md`. Stop for review. Do not start phase 02.

## Self-Review

- Spec coverage: schemas (§4) → Tasks 2–3; generator (§5) → Task 5; registry and FATURA (§6) → Tasks 4 and 8; splits and leakage (§7) → Task 6; sealed test (§8) → Task 9; tests (§9) → each task; estimates (§10) → Tasks 7–8 measurements; approvals (§11) → Task 1 (pins), Task 8 (download), Task 5 (CC BY 4.0 card).
- Type consistency: `FieldValue`, `AnnotationDocument`, `BoundingBox`, `Transform`, `derive_seed`, `assign_split` and `dhash` are each defined once and used with the same names.
- No placeholders: every step names its files, its tests or its command.
