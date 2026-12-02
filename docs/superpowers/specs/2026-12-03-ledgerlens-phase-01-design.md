# LedgerLens Phase 01 — Canonical Schemas and Datasets (Design)

**Status: APPROVED by the user on 2026-12-03 ("Approve as drafted"), with four answers recorded in §11:** downloads approved (FATURA2.zip and Liberation fonts); pins approved (reportlab 5.1.3, pydantic 2.14.4, pillow 13.0.0 direct); licence for generated data CC BY 4.0. The plan needs its own review before implementation.

- Date: 2026-12-03 (local +05:30). Phase 00 is PASS (`planning/receipts/00.md`).
- Governing text: CLAUDE.md (hard rules), `planning/phases/01-contracts-and-data.md`, CONTRACTS C1 (scope), C2 (schema and evidence), C4 (splits, leakage, contamination, locked test).

## 1. Intent

Create the canonical data layer that every later phase depends on: versioned schemas for documents, extraction results and annotations; reproducible licensed development data; split manifests that cannot leak; and a sealed locked test. No real documents are used. All data is either project-generated synthetic or third-party synthetic under a recorded licence.

## 2. Requirements (from the phase file and contracts)

- Schemas: domain document, extraction and evidence schemas, plus the annotation format (schema version, transforms, null semantics). Strict, bounded, typed (C2).
- Datasets: acquisition, checksum, conversion and validation scripts. A source and licence registry. Manifests. No restricted redistribution.
- Generator: deterministic, fictional, linked invoice, PO and GR documents. Varied layouts. Exact ground truth. Valid and invalid scenarios (partial and multiple receipts or invoices, duplicates, overbilling, price, total and tax errors, missing reference, currency problems).
- Splits: grouped by template, vendor, family or transaction. Exact and near-duplicate checks. Augmentations stay in the source split. Training, validation, calibration and a sealed locked test kept apart.
- Tests (TDD): schema, generator determinism, split integrity, annotation geometry.
- Exit gate: reproducible generator and split manifests with seed and hash; dataset cards and licences; passing schema, geometry, duplicate and leakage tests; final test frozen with its access procedure recorded; usable licensed development data; no fabricated real-document data.

## 3. Approaches and decisions

Each decision is marked **Mine** (my call; you can veto) or **Yours** (you must answer).

| # | Decision | Approaches considered | Pick and why | Kind |
|---|---|---|---|---|
| D1 | Development data sources | (a) Synthetic only. (b) Synthetic plus FATURA (CC BY 4.0) | **(b).** The gate asks for licensed development data. FATURA has real annotated boxes on 50 layouts, so it tests geometry against external labels. (a) would avoid a 0.69 GB download. | **Yours** (download, see §11) |
| D2 | Renderer | (a) Pillow raster only. (b) Pillow raster and reportlab text-layer PDF from one layout model | **(b).** Phase 02 needs a native-text route. Raster-only PDFs have no text layer to test it against. Both renderers draw the same layout, so one set of ground-truth boxes applies to every output. | Mine (reportlab pin is **Yours**) |
| D3 | Schema library | Pydantic v2 (strict, frozen, extra-forbid) or dataclasses with hand-written validation | **Pydantic v2.** C1 names it. Validation is declarative, so it is easier to test. | Mine |
| D4 | Fonts | Liberation Sans, Serif and Mono (SIL OFL 1.1) or system fonts | **Liberation (OFL 1.1).** Embedding is allowed, and the licence is primary-sourced. Windows fonts would not be redistributable. | Mine |
| D5 | Scope of scenarios | Full C1 list or a subset | **Full list**, as the phase requires. Each scenario is a label, not an outcome, so policy stays in phase 07. | Mine |
| D6 | Coordinate convention | Normalized or pixel coordinates | **Pixel coordinates**, origin top-left, y down, per page at a declared DPI (150), with the page size stored. Transforms (rotation, scale, crop) are recorded as a chain, and inverses are tested. | Mine |
| D7 | Null semantics | Single null or explicit states | **Explicit states** per C2: `present`, `null`, `unknown`, `ambiguous`, `invalid`, `unsupported`, `verified`. No zero substitution. | Mine |
| D8 | Split grouping | Per document or per group | **Per group.** Groups are the vendor (covers template family and layout) and the transaction chain (PO, GR and invoice linked by reference). A group never crosses splits. | Mine |
| D9 | Near duplicates | Exact hash only, or also perceptual and text similarity | **All three.** Exact SHA-256 of bytes. dHash (64-bit, Pillow) on rendered pages, Hamming distance ≤ 4 merges groups. Normalized word-shingle Jaccard ≥ 0.9 on text. Thresholds are set and tested on constructed pairs. | Mine |
| D10 | Locked test | Seal the files now or only freeze the definition | **Freeze the definition now, and seal the files out of the repo.** The manifest commits to per-file SHA-256, counts, the generator version and a commitment to the seed (SHA-256 of the seed). The seed and files live at `E:\ledgerlens-sealed\`, outside git. Dev code may not read that path. | Mine |

## 4. Schemas (domain layer, `src/ledgerlens/domain/`)

- **Money:** `Decimal` amount, ISO 4217 currency code, and a declared exponent per currency (2 for USD, EUR, GBP). Precision rules belong to phase 07 (C3); phase 01 only defines the type.
- **FieldValue[T]:** `state` (D7), `raw` text as it appeared, `normalized` value (Decimal for money, ISO date, string for IDs), `evidence` (zero or more evidence records), and `verification` (`unverified`, `verified` or `rejected`).
- **Evidence:** `document_sha256`, `page_index` (0-based), `box` `[x0, y0, x1, y1]` in pixels, `coordinate_convention` (`px_topleft_v1`), `transform_chain` (ordered, invertible), `extraction_route` (`ground_truth`, `native_text`, `ocr`, `vlm`), `model_revision` (nullable), `created_at` (UTC).
- **Ground-truth document:** `document_kind` (`invoice`, `po`, `gr`), header fields (C2), line items, `scenario_labels` (from D5), `group_keys` (vendor, transaction chain), `source_kind` (`synthetic`, `third_party_synthetic` or `real`), `annotation_schema_version` = `1`.
- Bounds: every string and list has a maximum length or size. Unknown fields are rejected. Schema changes come with version bumps and tests.

## 5. Generator (`src/ledgerlens/synthetic/`)

- **Layout IR → two renderers.** The layout model describes page regions and text runs with coordinates. Pillow renders PNG and JPEG. reportlab renders a text-layer PDF with `invariant=True`, so output bytes are reproducible.
- **Determinism:** document seed = SHA-256(`global_seed | split | doc_index`), and `random.Random(seed)` drives all choices. The same seed and code version give identical output bytes, which the tests check.
- **Linked records:** each transaction creates a PO, then 0–2 GRs, then 1–2 invoices, with consistent references. Scenario injection (D5) changes one thing per labelled error.
- **Output counts (development):** 1,200 train, 200 validation, 150 calibration. Locked test: 300 (sealed). Between 20% and 30% of documents are multi-page (1 to 2 pages). Currencies: USD, EUR and GBP, with explicit codes. Ambiguous-currency documents are labelled and not auto-cleared (C1).

## 6. Third-party data and the registry

- **FATURA** (Zenodo 10371464, v2; DOI 10.5281/zenodo.10371464). Licence `cc-by-4.0` on the record. File `FATURA2.zip`, 690,717,658 bytes. Contents: 10,000 white and 10,000 coloured background JPG images, and 3 × 10,000 JSON annotation files in original, COCO and Hugging Face formats. 50 templates × 200 images. 24 annotated object classes. Metadata language `eng`, which must be checked on sample images. It is synthetic. Its own evaluation split is random within a template, so we do not reuse it (D8 groups by template).
- **DocILE:** code MIT. Dataset licence and access unverified. **Deferred.**
- **ICDAR 2019 SROIE:** receipts (outside C1). Conflicting third-party licence labels. **Excluded.**
- **Registry:** `configs/data_sources.json` lists each source with licence, URL, DOI, expected size, SHA-256 (filled after download) and `source_kind`. A test fails if any source lacks a licence or checksum.
- **Conversion of FATURA labels:** the 24 classes map to canonical fields through a table written after download. Unmapped classes become `unsupported`, not dropped. The mapping is recorded in the dataset card.

## 7. Splits and leakage (`src/ledgerlens/datasets/`)

- Group key = vendor and transaction chain (synthetic) or template (FATURA). Groups are assigned to splits by SHA-256(`seed | group_key`) modulo the target proportions. A deterministic assignment plus a stored manifest makes the split reproducible.
- Augmentations (rotation, scan noise, colour shift) inherit their parent's group and split. A test checks that every derivative's `parent_id` lives in the same split.
- Near-duplicate groups merge before assignment, so a near copy cannot land in another split.
- Locked test uses a disjoint vendor pool, and its groups are never in dev manifests. A test checks this.
- Manifests record counts, per-split hashes, the seed commitment and the generator version.

## 8. Sealed locked test and access procedure

- Generated once from a separate seed, after the generator version is frozen for phase 01. The manifest (`manifests/locked_test.json`) is committed. It holds the seed commitment, per-file SHA-256, counts and the generator version.
- Files and seed: `E:\ledgerlens-sealed\` (outside the repo). Read-only attributes.
- Access: `docs/evaluation/locked-test-access.md` says only phase 13 evaluation may read the set. Each access is recorded with date, commit and reason. A test checks that no dev module imports the sealed path.
- If a generator change is needed later, the locked test is regenerated under a new version and the old one is retired and reported (C4).

## 9. Tests (TDD, `tests/phase01/`)

1. Schema: accepts valid states; rejects extra fields, unbounded strings or lists, and money with wrong precision. Property tests with Hypothesis.
2. Geometry: boxes stay inside the page; `x0 < x1` and `y0 < y1`; transform chains round-trip within 1 px.
3. Generator determinism: the same seed gives identical hashes across two runs; different seeds differ.
4. Split integrity: no group crosses splits; augmentations inherit; the locked test is disjoint.
5. Duplicates: exact (SHA-256) and near (dHash distance and text Jaccard) on constructed pairs.
6. Leakage: dev code cannot import or open the sealed path.
7. Registry: every source has licence, URL and checksum.
8. FATURA conversion (after download): label mapping is complete, unmapped classes are recorded as `unsupported`, and the bounding boxes lie inside their pages.

## 10. Estimates and risks

- **Downloads (after approval):** FATURA2.zip 0.69 GB. Liberation fonts (size measured at download). reportlab 5.1.3 wheel 2.0 MB.
- **Disk:** synthetic set about 0.8 GB (estimate: 150–400 KB per page, about 1,850 documents). FATURA extracted size not measured (roughly 1–2 GB; to be measured). E: has about 509 GiB free.
- **Time:** generation and tests are minutes. The risk is the FATURA label mapping.
- **Risks:**
  1. FATURA language may not be English. Check sample images before using the set. If it is not English, it is excluded and the synthetic set carries the gate.
  2. FATURA's 24 classes may not cover line items. Then the external set serves header and geometry tests only.
  3. Pillow or reportlab output bytes may change across versions. The pins fix the versions.
  4. Pydantic is currently a transitive dependency (2.14.4). It will be pinned directly.

## 11. Approvals needed (yours)

1. **Design:** approve this document, or name changes (D1–D10).
2. **Download:** FATURA2.zip (0.69 GB) and the Liberation fonts (about 1 MB). Or choose synthetic only.
3. **New pins:** `reportlab==5.1.3` (BSD) for text-layer PDFs, and direct pins `pydantic==2.14.4` and `pillow==13.0.0`. Or drop reportlab and accept no native-text route yet.
4. **Licence for generated data:** the project-generated synthetic data needs one for its dataset card (for example CC BY 4.0, or CC0, or decide later).

## 12. Left to the builder after approval

1. Write the plan at `docs/superpowers/plans/2026-12-03-ledgerlens-phase-01-plan.md` with exact files, tests and commands, and get it reviewed.
2. Implement under TDD in this order: schemas, geometry, generator (determinism first), splits and duplicates, registry, FATURA conversion, sealed test.
3. Record receipt `planning/receipts/01.md`, update STATE, and stop for review. Do not start phase 02.
