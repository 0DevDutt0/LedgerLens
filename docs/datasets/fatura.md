# Dataset card: FATURA v2 (third party, synthetic invoices)

**Status:** used as development data (phase 01). **Real documents: none.** The source is synthetic.

- **Source:** Zenodo record 10371464 (v2), DOI `10.5281/zenodo.10371464`. Archive `FATURA2.zip`, 690,717,658 bytes, SHA-256 `984e3812b8b7c632e668a2dd92afab5ae44631face24efe53e543910e5fca474`.
- **Licence:** CC BY 4.0, as recorded on the Zenodo record (`cc-by-4.0`). Attribution is required: cite the Zenodo record (DOI above) and the paper "FATURA: A Multi-Layout Invoice Image Dataset for Document Analysis and Understanding" (arXiv 2311.11856).
- **Acquired:** 2026-12-03 by `scripts/fetch_fatura.py` (approved download). Extracted to `data/interim/fatura/` (git-ignored).
- **Converted by:** `scripts/convert_fatura.py` and `src/ledgerlens/datasets/fatura.py`. Manifest `manifests/fatura_dev.json`. Index `manifests/index/fatura_dev_index.jsonl` (hashes only).

## What the source contains

- 10,000 white-background JPG images, 595 × 841 px (A4 in points, 72 dpi). These are the only images used here.
- 10,000 coloured-background JPG images. Not used; the same annotations apply to them.
- Annotation files in three formats. This adapter reads the **original** format. The COCO and layoutlm formats were used only to cross-check the coordinates.
- 50 templates, 200 instances per template, generated (synthetic).

## How the coordinates were converted

- FATURA boxes are PDF-style points with the y axis pointing up. The two corner points come in no fixed order.
- The adapter normalises the corners and flips y to the top-left convention `px_topleft_v1`, in native 72-dpi pixels. Nothing is rescaled, so each box maps one-to-one onto the provided image.
- Cross-check: for the TABLE region of `Template1_Instance0`, the flipped centre y divided by the page height is 0.6731, which matches the COCO annotation's normalised centre y (0.67314). Checked on one region only.
- Boxes that extend past the page edge are clipped, and each clipped region is marked `clipped: true`. In total 77 regions were clipped. No box lay wholly outside the page, so none was dropped.

## Labels: what was kept

The Zenodo description says 24 classes. The annotation files contain **35** distinct keys, which include seven GST rate variants. `configs/fatura_label_map.json` covers all 35.

| Status | Count of classes | Examples | Region count |
|---|---|---|---|
| mapped to a phase 01 header field | 9 | `SELLER_NAME`→`supplier_name`, `NUMBER`→`document_number`, `DATE`→`document_date`, `DUE_DATE`→`due_date`, `PO_NUMBER`→`po_reference`, `SUB_TOTAL`→`subtotal`, `TAX`→`tax_total`, `TOTAL`→`total`, `GSTIN_SELLER`→`supplier_tax_id` | 52,195 |
| container (no value) | 2 | `TABLE` (line-item region), `INVOICE_INFO` | 10,000 |
| unsupported (kept as regions, not as fields) | 24 | seller contact, buyer, notes and terms, payment details, discount, GST tax lines | 62,399 |

Regions that carry text keep it as raw text, truncated to 500 characters if longer (none were). Container regions such as the table carry no text.

**Limits of the labels:**
- The line-item table is a single box with no per-line text, so FATURA cannot evaluate line items.
- Values are raw strings. No normalised values (parsed dates, amounts) are in the source, so none are invented here.
- GST tax lines are marked unsupported. This project makes no tax assumptions (C3).

## Language

- Every converted text is ASCII (share 1.0).
- The text contains English invoice vocabulary, for example "invoice" (24,940 hits), "total" (18,876), "date" (16,743), "due" (9,825) and "email" (14,000).
- Evidence is the text labels. Sample images were **not** inspected by eye in this phase.

## Splits

- The split unit is the **template** (50 templates). Each template is assigned to exactly one split, by hashing the template name with the seed `fatura-dev-2026-12-03`. No template crosses splits.
- Train: 7,600 documents (38 templates). Validation: 1,600 (8 templates). Calibration: 800 (4 templates).
- Duplicate checks (`scripts/check_fatura_duplicates.py`): 0 byte-identical images. Near duplicates (dHash ≤ 4 AND text Jaccard ≥ 0.9): 0 within splits and 0 across splits. The image test alone matches 672,995 candidate pairs, because these pages share a background, so the text test is required.
- The authors' own split files (`strat1_*.csv`, `Strat2_Split.txt`) are **not** used. `strat1` is random within each template, which would let near-copies of a template appear in more than one split. In `Strat2`, the dev and test sets are the same templates, so they cannot test generalisation to new templates.

## Intended use and limits

- Development data for geometry, field-location and pipeline tests in phases 02 to 06. Not for the locked test.
- Synthetic invoices: they do not measure real-world accuracy. No claim about real invoices may be drawn from them.
- Limited to the 50 generated templates and English text.
- The FATURA locked test is not used. The project locked test is the sealed synthetic set (see `docs/evaluation/locked-test-access.md`).

## Reproduce

```
python scripts\fetch_fatura.py
python scripts\convert_fatura.py
```

The conversion checks every file against its index (`verify_index_files`). The result is in the manifest field `integrity_problems`, which is 0 for all three splits.
