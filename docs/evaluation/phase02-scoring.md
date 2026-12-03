# Phase 02 scoring rules

Written 2026-12-03, before any phase 02 baseline run. Every rule above the section "FATURA truth" is implemented in `src/ledgerlens/eval/` and tested in `tests/phase02/test_scorer.py`. Changing a rule after a run needs a new receipt and a rerun of every affected baseline.

**Amendment, 2026-12-03 (after the FATURA v1 and v2 runs).** The section "FATURA truth" was added after commit `810185c` and is not pre-registered. It documents the FATURA truth builder as it stood for the final v3 run. Rulings R31 and R32 changed that builder after the v1 and v2 runs (both superseded; see `docs/evaluation/phase02-baseline.md`), and R33 and R34 record its `$` and `AMOUNT_DUE` handling (rulings in `planning/receipts/02.md`). The builder is `fatura_truth_header` in `scripts/run_baseline.py`, tested in `tests/phase02/test_fatura_truth.py`. It is not in `src/ledgerlens/eval/`.

## Normalisation (`eval/normalize.py`)

- Text (`norm_text`): NFKC, casefold, whitespace collapsed, stripped.
- Identifiers (`norm_identifier`, used for document number, PO reference and supplier tax ID): NFKC, casefold, then only `a-z` and `0-9` kept. `inv-1`, `INV 1` and `Inv1` compare equal.
- Supplier name: text rule.
- Currency: upper-case three-letter code.
- Dates: equality of the parsed calendar date.
- Money (`subtotal`, `tax_total`, `total`): same currency and the same Decimal amount.
- Quantities: compared as Decimal, from the canonical string the extractor writes.

## Header outcomes (`eval/scorer.py`, `score_header`)

| Ground-truth state | Prediction state | Outcome |
|---|---|---|
| PRESENT | PRESENT, equal | `correct` |
| PRESENT | PRESENT, different | `wrong` |
| PRESENT | NULL or UNKNOWN | `missing` |
| PRESENT | AMBIGUOUS, INVALID or UNSUPPORTED | `flagged` |
| NULL | PRESENT | `extra` |
| NULL | any other state | `both_absent` |
| any other state | any | `unscored` (excluded from micro metrics) |

## Micro metrics (`eval/scorer.py`, `summarise`)

- Precision = correct / (correct + wrong + extra).
- Recall = correct / (correct + wrong + missing + flagged).
- F1 = 2PR / (P + R).
- Each term is 0 when its denominator is 0.
- Per-field counts are reported next to the micro values.
- Whole-document exact match: every header field outcome is `correct` or `both_absent`.

## Line alignment (`eval/scorer.py`, `score_lines`)

- Similarity between a predicted line and a truth line = 0.5 × SequenceMatcher ratio of the normalised descriptions + 0.5 × amount match. The amount match is 1 when the line totals are equal, else 0.
- The Hungarian assignment (`scipy.optimize.linear_sum_assignment`) maximises total similarity.
- A pair counts as matched only at similarity ≥ 0.75.
- Line detection: `tp` = matched pairs, `fp` = unmatched predicted lines, `fn` = unmatched truth lines. Line precision and recall follow from these counts.
- Field accuracy = share of matched pairs whose description, quantity and line total are all equal.
- Line metrics are reported for the synthetic set only. The FATURA set has no line-item labels (phase 01 receipt).

## Localisation (`eval/localisation.py`)

- IoU = intersection area / union area of two boxes, in the px_topleft_v1 grid.
- A correct PRESENT field counts as localised when its evidence box has IoU ≥ 0.5 with the annotated box of the same field.
- Localisation is reported for the synthetic set only, because only that set has field boxes.
- Evidence boxes are word boxes. On the native route they are loose font-bounds boxes, taller than the ink. On the OCR route they are RapidOCR word boxes.
- Deskew is enabled by the pre-registered ablation (artifacts/phase02/ablation-deskew.json). A page is turned back before OCR, and the transform is recorded on each token's evidence. Localisation maps each evidence box back to the original page before the IoU test.
- A box under a turn is the envelope of its four corners, so it is slightly larger than the source box. This is a known approximation, and the localisation rate is reported together with it.

## Classification

- Accuracy on documents that were not abstained (label is not `unknown`).
- Abstention rate, and a confusion count between invoice, po, gr and unknown.

## Performance

- Per-page latency: p50 and p95 over the pages of a run, on this CPU, with the engine revision and model SHA-256 values recorded.
- Peak resident memory of the run (psutil).
- GPU latency: not measured in phase 02 (deferral, design D13).

## Pre-registered ablation rule (design D12)

Deskew is enabled only if, on the rotated ablation subset, mean line F1 rises by at least 0.01 and clean-subset line F1 falls by no more than 0.005. Otherwise deskew stays disabled and the report says `disabled: no measured gain`.

## FATURA truth (phase 02 builder, `scripts/run_baseline.py`)

- Only header fields with a mapped truth region are scored. The label map is phase 01's (`configs/fatura_label_map.json`); `AMOUNT_DUE` is not mapped to total. A document with no truth region for a field is unscored, so "extra" is structurally 0 on FATURA.
- The truth value is the text after the printed label: the part after the last `:` or `#`. A closed list of label phrases without a separator, "Invoice number" and "INVOICE ID", is removed first (R31, R32).
- Dates printed as `dd-Mon-yyyy` or `dd Mon yyyy` (abbreviated or full month name) are read for the truth. Other dates go through the extractor's date parser.
- Money needs an explicit code from USD, EUR, GBP or TRY in the printed text. A bare `$` does not determine the currency, so the value is UNKNOWN and unscored (R21 applied to truth; R33).
- Currency is not scored (R30).

## Datasets used for scoring

- Synthetic validation split: 202 documents (`data/synthetic/validation/index.jsonl`).
- FATURA validation split: 1,600 documents (validation rows of `manifests/index/fatura_dev_index.jsonl`).
- Never used: the calibration split, the sealed locked test, and any path containing `ledgerlens-sealed` or `locked_test`.
