# Phase 02 baseline (numbers only)

Status: the synthetic native and OCR baselines are complete and were rerun on the final code with identical results. The final FATURA OCR run (v3) is complete: 1,600 documents, 0 failures. No document text appears in this file.

## What was run

- Code: branch `phase-02-ingestion-baselines`, commit `810185c` (11:47), plus the changes listed in `planning/receipts/02.md`. Those changes were uncommitted while the runs were made and were committed afterwards, in the Phase 02 record commit. `src/` is unchanged since `810185c`. SHA-256 of the code that produced the runs: `scripts/run_baseline.py` e413c5cf…, `tests/phase02/helpers.py` 121d9951…. The summaries record HEAD `810185c`, which does not identify those changes; the hashes do.
- OCR engine: RapidOCR 3.10.0 on onnxruntime 1.32.0, CPU execution provider only. Models: `PP-OCRv6_det_small.onnx`, `PP-OCRv6_rec_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx`, each checked by SHA-256 before loading (`ledgerlens/ocr/pins.py`).
- Native route: pypdfium2 text layer of the PDF.
- Split: validation only. The calibration split and the sealed locked test were not read.
- Synthetic validation: 202 documents (69 invoices, 65 purchase orders, 68 goods receipts; 15 documents have two pages). Index `manifests/index/dev_synthetic_validation.jsonl`, SHA-256 `21d5d91da39b149dae71b821c3d09b915202574ed2b20d1bd1064d84264b4f6` (the runner read an identical file).
- FATURA validation: 1,600 document images, header labels only. Index `manifests/index/fatura_dev_index.jsonl`, SHA-256 `14281f95984d69c80b00c95ca7b1251953c83c2a77bc91aec890d8f00a69b21e`.
- Commands: `scripts/run_baseline.py --dataset synthetic --route native`, `--dataset synthetic --route ocr`, `--dataset fatura --route ocr`; OCR check `scripts/ocr_smoke.py`. Summaries: `artifacts/phase02/summary-*.json`.

## Synthetic validation (202 documents, 0 failures)

| Measure | Native | OCR |
|---|---|---|
| Header micro precision / recall / F1 | 0.882 / 0.336 / 0.487 | 0.820 / 0.290 / 0.428 |
| Header outcomes: correct / wrong / missing / flagged / extra | 517 / 4 / 1017 / 0 / 65 | 446 / 36 / 1016 / 40 / 62 |
| Line precision / recall / F1 (369 matched, 249 extra, 234 missing) | 0.597 / 0.612 / 0.604 | 0.597 / 0.612 / 0.604 |
| Line field accuracy (matched pairs with description, quantity and total equal) | 0.816 | 0.786 |
| Classification: labelled documents / accuracy among them / abstention | 68 / 100% / 66.3% | 68 / 100% / 66.3% |
| Localisation (correct fields with an annotated box, IoU ≥ 0.5) | 517 of 517 | 446 of 446 |
| Latency per page: p50 / p95 | 0.28 s / 0.29 s | 4.17 s / 4.76 s |
| Wall time / peak resident memory | 57 s / 109 MiB | 906 s / 204 MiB |

The native and OCR results are identical to the first runs (`summary-synthetic-native-run1.json`, `summary-synthetic-ocr-run1.json`). The OCR rerun overlapped a short 3-document inspection, so its timings are not a clean measurement; the first OCR run gave 4.05 s and 4.78 s per page and 888 s wall time.

Classification confusion (truth → predicted), identical for both routes: goods receipt → goods receipt 68; invoice → unknown 69; purchase order → unknown 65.

### Header outcomes per field (counts over 202 documents)

| Field | Native | OCR |
|---|---|---|
| supplier_name | missing 202 | missing 202 |
| supplier_tax_id | missing 202 | missing 202 |
| document_number | missing 202 | missing 202 |
| document_date | missing 202 | missing 202 |
| due_date | missing 69; both absent 133 | missing 69; both absent 133 |
| po_reference | correct 131; extra 65; both absent 6 | correct 98; wrong 33; extra 62; both absent 9 |
| currency | correct 128; both absent 68 | correct 128; both absent 68 |
| subtotal | correct 129; wrong 2; missing 3; both absent 68 | correct 129; wrong 2; missing 3; both absent 68 |
| tax_total | missing 134; both absent 68 | missing 134; both absent 68 |
| total | correct 129; wrong 2; missing 3; both absent 68 | correct 91; wrong 1; missing 2; flagged 40; both absent 68 |

## Deskew ablation (30 validation invoices, pre-registered rule)

Mean line F1 over the 30 invoices, with and without deskew, on clean pages and on pages turned 2 degrees counter-clockwise:

| Input | Deskew off | Deskew on |
|---|---|---|
| Clean | 0.740 | 0.740 |
| Turned 2 degrees | 0.000 | 0.740 |

Rule: enable only if the turned-page gain is at least 0.01 and the clean-page loss is at most 0.005. Gain 0.740, loss 0.000. Decision: enabled. Artifact: `artifacts/phase02/ablation-deskew.json`.

## Observed failure modes (synthetic)

- Fields without a vocabulary label are never extracted: supplier name, supplier tax ID and document number (the synthetic label is "Number"), document date ("Date") and tax total ("Tax"). Their recall is 0 on this set.
- The title "PURCHASE ORDER" is read as a `po_reference` label. The value below it is taken, which creates 65 extra values (native) and 62 (OCR).
- OCR misreads identifiers (33 wrong `po_reference` values) and totals (40 flagged, 1 wrong).
- The keyword classifier abstains on invoices and purchase orders. Goods receipts are labelled correctly.
- Before deskew, a 2-degree turn stopped line extraction on every invoice in the ablation sample.

## FATURA (validation, 1,600 documents)

### Three runs and why

- v1 (`summary-fatura-ocr-gt-v1.json`, `runs/fatura-ocr-gt-v1`): the truth builder kept printed labels with a `:` or `#` separator in the value (for example "Date: 03-Jan-1994") and could not read month-name dates. Superseded (R31).
- v2 (`summary-fatura-ocr-gt-v2.json`, `runs/fatura-ocr-gt-v2`): separators fixed. Two printed labels without a separator ("Invoice number", "INVOICE ID") remained in 1,081 document-number truth values, so correct numbers were scored wrong. Superseded (R32).
- v3 (`summary-fatura-ocr.json`, `runs/fatura-ocr`): the final truth builder. The extractor (`src/`) is unchanged since `810185c` and was the same in all three runs.

### Truth coverage (real builder audit, `artifacts/phase02/fatura-gt-audit.txt`)

| Header field | Documents with a truth region | Scored (truth present) | Unscored: region present, value unparsed | Unscored: no region |
|---|---|---|---|---|
| document_number | 1,600 | 1,600 | 0 | 0 |
| document_date | 1,600 | 1,600 | 0 | 0 |
| due_date | 1,000 | 1,000 | 0 | 600 |
| supplier_name | 1,200 | 1,200 | 0 | 400 |
| total | 800 | 519 | 281 (printed with "$" only) | 800 (200 also have an `AMOUNT_DUE` region; for the other 600 no `AMOUNT_DUE` region was found; other unmapped classes were not examined) |
| subtotal | 800 | 528 | 272 (printed with "$" only) | 800 |
| tax_total | 200 | 124 | 76 (printed with "$" only) | 1,400 |
| supplier_tax_id, po_reference | 0 (GSTIN annotations, 400, are unmapped; no FATURA class for po_reference) | 0 | 0 | 1,600 |
| currency | not scored (R30) | 0 | 0 | 1,600 |

Reading the table: a value printed with a bare "$" has no determinable currency, so the truth builder leaves it unknown and unscored (R33). The label map does not map `AMOUNT_DUE` to total (R34). So the FATURA money metrics cover only documents that print a currency code and carry the field's region. On one "$" document checked, the extractor returned the total as unknown with a null currency. That check covers one document only.

### Results (v3, validation split)

Source: `artifacts/phase02/summary-fatura-ocr.json` (exit 0, written 15:25). Engine `rapidocr-3.10.0+ppocrv6-small-det-rec+ppocrv4-cls` on the CPU provider. Only the document-number row differs from v2 (correct 415 to 866; wrong 571 to 120).

| Measure | Value |
|---|---|
| Header micro precision / recall / F1 | 0.918 / 0.205 / 0.335 |
| Header outcomes: correct / wrong / missing / flagged / extra | 1,347 / 120 / 3,100 / 2,004 / 0 |
| Unscored (truth absent or unparsed) | 9,429 |
| Classification: labelled documents / accuracy among them / abstention | 1,057 / 100% / 33.9% (every FATURA document is an invoice; 543 abstained) |
| Latency per page: p50 / p95 | 2.67 s / 3.04 s |
| Wall time / peak resident memory | 4,361 s / 212 MiB |

Precision and recall are over labelled fields only. Absent truth is unscored, not null, so "extra" is structurally 0 and the precision cannot register false positives on documents without a truth region. FATURA has no line-item labels, so no line metrics and no localisation are reported.

Per field (counts over the 1,600 documents):

| Field | Correct | Wrong | Missing | Flagged | Unscored |
|---|---|---|---|---|---|
| document_number | 866 | 120 | 424 | 190 | 0 |
| document_date | 0 | 0 | 786 | 814 | 0 |
| due_date | 0 | 0 | 1 | 999 | 600 |
| supplier_name | 0 | 0 | 1,200 | 0 | 400 |
| subtotal | 0 | 0 | 528 | 0 | 1,072 |
| total | 481 | 0 | 37 | 1 | 1,081 |
| tax_total | 0 | 0 | 124 | 0 | 1,476 |
| supplier_tax_id, po_reference, currency | 0 | 0 | 0 | 0 | 1,600 each |

Failure modes. Counts come from the per-document records. The printed label of each truth region comes from its raw text, over all 1,600 documents, with no OCR. The checks behind each mechanism are stated under it.

1. Vocabulary gaps (missing). The date vocabulary has `invoice date`, `order date`, `receipt date` and `issue date`, not a bare `Date`: all 786 documents with a bare `Date` label are missing. The document-number vocabulary has no `INVOICE ID`: 423 of the 538 documents with that label are missing (the other 115 are item 3). The subtotal vocabulary (`subtotal`, `sub total`) does not match the printed `SUB_TOTAL`: all 528 scored documents are missing. Checked on one document: OCR reads the label as the single token `SUB_TOTAL:`, and the extractor's candidate collection returns no subtotal candidate. The tax vocabulary (`tax total`, `total tax`, `vat total`, `sales tax`) does not match the printed `TAX:VAT (x%)`: all 124 scored documents are missing. This was not checked on a document. Seller name: no candidate on any of the 1,200 documents with a seller-name truth region, although the vocabulary has `supplier`, `vendor` and `seller`. On the one document checked, the name is printed on its own line with no label.
2. Month-name dates are read and marked invalid (flagged). `Invoice Date` (814 documents) and `Due Date` (999) match the vocabulary, and the date parser marks `dd-Mon-yyyy` values invalid (unit check on `03-Jan-1994` and `23-Dec-2015`). Flagged is the conservative outcome; these values are not wrong.
3. Running text read as a value (wrong). The phrase `invoice number` inside a payment-terms sentence of the template produced a value that is a fragment of that sentence, not an identifier. In all six sampled wrong document numbers the value was that same fragment. The 120 wrong values are 115 `INVOICE ID` documents and 5 `INVOICE #` documents. The extractor does not reject a candidate that does not look like an identifier.
4. Ambiguous document numbers (flagged, 190). When the real label row and the same payment-terms sentence both match, the two candidates differ and the value is marked ambiguous. On the one flagged document checked, one candidate was the label value and the other was the sentence fragment.

Totals: 481 correct and no wrong values. The 37 missing and 1 flagged totals were not analysed.

Fixing the failure modes above would be tuning on the validation split (a development use), so they are reported here and not changed. The extractor source was unchanged in all three FATURA runs.

## Limitations

- These are measurements on synthetic documents. They are not evidence of real-world accuracy.
- The table reader was adjusted after one validation document was inspected (the native route, `TX-ANY-192838-PO`), to read the "Line total" header and to keep long descriptions in one column. The validation split therefore served as a development set for this baseline. These numbers are development numbers, not a clean held-out estimate. The sealed locked test was not read.
- Localisation is measured on word boxes. Boxes on deskewed pages are mapped back to the original page, but a box under a turn is the envelope of its corners, so it is slightly larger than the source box.
- No GPU OCR result exists. The installed onnxruntime is the CPU build, with CPU and Azure providers only (`artifacts/phase02/gpu-deferral-check.txt`).
- Per-page latency is for this machine, with the CPU execution provider.
- The FATURA truth builder was corrected twice during this phase (R31, R32). v1 and v2 are kept as superseded evidence.

## Reproduce

```
LedgerLens\Scripts\python.exe scripts\ocr_smoke.py
LedgerLens\Scripts\python.exe scripts\run_ablation.py
LedgerLens\Scripts\python.exe scripts\run_baseline.py --dataset synthetic --route native
LedgerLens\Scripts\python.exe scripts\run_baseline.py --dataset synthetic --route ocr
LedgerLens\Scripts\python.exe scripts\run_baseline.py --dataset fatura --route ocr
LedgerLens\Scripts\python.exe -m pytest tests/phase02/test_fatura_truth.py -q
```
Models are fetched once with `scripts\fetch_ocr_models.py`.
