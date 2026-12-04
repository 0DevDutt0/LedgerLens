# Phase 03 protocol (pre-registration)

Written 2026-12-04, before any validation document is run through a model. It is committed locally before the first validation run; the user authorised that commit on 2026-12-03. A later change is a dated amendment at the end of this file, never an edit to the text above it. Source documents: the design (`docs/superpowers/specs/2026-12-03-ledgerlens-phase-03-design.md`, including amendment A1) and the plan (`docs/superpowers/plans/2026-12-03-ledgerlens-phase-03-plan.md`).

## 1. Data

- Benchmark: the validation split only. Synthetic validation has 202 documents (217 pages: 69 invoices, 65 purchase orders, 68 goods receipts). FATURA validation has 1,600 documents from 8 templates, 200 each.
- Screening: all 202 synthetic documents plus a FATURA subset of 200 documents (25 per template, seed 0) in `manifests/index/phase03_fatura_screening.jsonl`. Its SHA-256 is `74b3a6601b8019603649d5df60fa98e5a916a9ed8ce370da665e5b4f5d756230`.
- The winning configuration then runs on all 1,600 FATURA documents. The 1,400 documents outside screening are the cleaner estimate, because they were not used to choose the winner. They come from the same 8 templates, so they are unseen documents, not unseen layouts.
- Development (the instruction, the exemplars, the pixel test, timing, the fit probe, the determinism check) used the train split only. The calibration split and the sealed locked test were never read.

## 2. Candidates and configurations

All pinned to the revision below, all Apache-2.0. Every file of a model is checked against a recorded SHA-256 before it is loaded.

| Name | Repository | Revision | License | Role |
|---|---|---|---|---|
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | apache-2.0 | primary candidate |
| `qwen3.5-2b` | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | apache-2.0 | fallback candidate |
| `qwen3-vl-4b` | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | apache-2.0 | contrast (ordinary attention, a different model family) |
| `qwen3.5-0.8b` | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | apache-2.0 | smoke tests only, never ranked |

A configuration is one model with one prompt mode (zero-shot or few-shot) at the frozen pixel budget. Three ranked models and two modes give six configurations. Qwen3-VL-2B would join only if the user approves a further download; it would be added by a dated amendment. Qwen3.5-8B is left out: BF16 fine-tuning is unlikely to fit in 24 GB, bitsandbytes is not installed, and nothing shows it is needed.

## 3. The instruction (frozen)

The first block below is the instruction, character for character. SHA-256 `78a6315899d5dda77c67ecafb79eeb2d0ea098e523662a051c3a792ea5ba0d86`, 2075 characters.

```text
Read the document in the image or images and return its fields as one JSON object.

Rules:
- Copy every value exactly as printed on the page. Do not calculate, convert, correct, translate or guess.
- Use null for a field that is not printed or cannot be read. Never use 0, "N/A", "unknown" or an empty string for a missing field.
- Every value is a string or null. Numbers and dates stay strings, in the form printed.
- Reply with the JSON object only: no text before or after it and no code fence.

Fields:
- "document_type": "invoice", "purchase_order", "goods_receipt" or "other".
- "supplier_name": the company that issued the document.
- "supplier_tax_id": that company's tax or VAT number.
- "document_number": the number that identifies this document itself: the invoice number, the purchase order number or the goods receipt number.
- "document_date": the date of the document, as printed.
- "due_date": the payment due date, as printed. null when there is none.
- "po_reference": the purchase order number that this document refers to. null on a purchase order itself and when none is referenced.
- "currency": the three-letter code (for example GBP, EUR, USD) when one is printed. null when only a symbol such as $ or € is shown.
- "subtotal", "tax_total", "total": the amounts as printed, with any currency code, symbol and thousands separators. null when absent.
- "lines": one object per line item, in printed order. Each object has the keys "sku", "description", "quantity", "unit", "unit_price", "tax_rate_percent", "line_total" and "tax_amount", each a string or null. Use null for a column the document does not print. Use [] when there are no line items.

Shape:
{"document_type": null, "supplier_name": null, "supplier_tax_id": null, "document_number": null, "document_date": null, "due_date": null, "po_reference": null, "currency": null, "subtotal": null, "tax_total": null, "total": null, "lines": [{"sku": null, "description": null, "quantity": null, "unit": null, "unit_price": null, "tax_rate_percent": null, "line_total": null, "tax_amount": null}]}
```

It was drafted on train documents. Round one, with Qwen3.5-4B at budget M, zero-shot, on 10 synthetic and 10 FATURA train documents, gave 20 of 20 replies that parsed on the first attempt. The rule for stopping was ten of ten parsing on the first attempt, so drafting ended there and the text was not edited afterwards. No validation document played a part. The instruction is the same for every candidate. Each model's own processor applies its chat template.

## 4. Few-shot exemplars

Three synthetic train documents, drawn with seed 0 from the single-page documents whose scenario label is exactly `valid`, with 3 or 4 lines, from three different vendors, one per kind:

- `TX-ANY-263563-INV1` (invoice, vendor V596307, 3 lines)
- `TX-ANY-430401-PO` (po, vendor V833786, 3 lines)
- `TX-ANY-514076-GR1` (gr, vendor V922501, 4 lines)

Each exemplar is shown as its page image and a gold answer built from the printed (annotation) values. The same three are used for every candidate and for both datasets, so FATURA few-shot is cross-domain. Prompt fingerprints (SHA-256 over the instruction and the exemplar ids): few-shot `40f349cb04adac438c8cadf33d98362de28c3dae880940c5092cd2c35abce977`, zero-shot `2d8e63186d9b27d989ec725aced4435d0c347e7ee74b965159483aaa08821c2e`.

## 5. Decoding, loading and failure rules

- Greedy decoding, `max_new_tokens=2048`, a 120 second limit per attempt, seed 0, no repetition or presence penalty. Qwen3.5 runs with thinking off (`enable_thinking=False`), passed to every template that defines it. End-of-sequence ids are passed explicitly, because the Qwen3.5 repositories ship no generation config and the default end id is not the one that closes a chat turn.
- BF16 weights, SDPA attention, `use_kernels=False`, `trust_remote_code=False`, `local_files_only=True`, offline. Models load from `models/vlm/<name>/` at the pinned revisions in `configs/vlm_candidates.json`.
- Input cap: 16384 tokens. A larger input is refused before generation and scored as unavailable.
- Reply rules: one JSON object under a strict, bounded schema (strings of at most 200 characters, at most 50 lines, at most 32768 characters, nesting at most 4). A missing key is NULL. At most one retry, with a fixed instruction naming the failure code. A document that is still invalid after the retry, unavailable, or an ingestion error scores as an empty prediction.
- Runs stop with exit code 3 after five unavailable results in a row (out of memory, no CUDA, a runtime error). An invalid reply never stops a run.

## 6. Pixel budget

The processors' defaults allow about 16.7 megapixels. Three budgets are tested once. One image token covers 32 by 32 pixels.

| Budget | min pixels | max pixels | Tokens per page |
|---|---|---|---|
| S | 524288 | 1048576 | 512 to 1024 |
| M | 1048576 | 2359296 | 1024 to 2304 |
| L | 2097152 | 4194304 | 2048 to 4096 |

Rule, fixed before the test: take the budget with the fewest image tokens whose mean header F1 is within 0.01 of the best. The mean is taken over two train samples (30 FATURA and 30 synthetic documents, seed 0), with Qwen3.5-4B zero-shot and the frozen instruction. The chosen budget is used for every candidate and both prompt modes. `max_pixels` never exceeds 4194304 whatever the outcome.

Result, finished 2026-12-04T07:01:51+00:00 (UTC), before this document was committed and before any validation document was run. Raw output: `artifacts/phase03/pixel-test.json` (git-ignored).

| Budget | Synthetic header F1 | FATURA header F1 | Mean | Image tokens per attempt |
|---|---|---|---|---|
| S | 0.9443 | 0.9886 | 0.9665 | 841 |
| M | 0.9734 | 0.9924 | 0.9829 | 1705 |
| L | 0.9734 | 0.9924 | 0.9829 | 2232 |

Replies valid on the first attempt: S: synthetic 30 of 30, FATURA 30 of 30; M: synthetic 30 of 30, FATURA 30 of 30; L: synthetic 30 of 30, FATURA 30 of 30.

Frozen budget: M

## 7. Metrics

The phase 02 scorer and truth builders (`docs/evaluation/phase02-scoring.md`): header outcomes with micro precision, recall and F1, per-field counts, line precision, recall and F1 with field accuracy (synthetic only), and classification accuracy and abstention. The FATURA scope is unchanged: header fields that have a truth region, money printed with a bare "$" unscored, `AMOUNT_DUE` unmapped, currency unscored. The VLM runs add the first-attempt and final valid-JSON rates, truncation and retry counts, input, image and output tokens, warm p50 and p95 latency per page and the cold first call, peak VRAM, RSS, a per-template and per-kind breakdown, and a currency audit on the synthetic documents labelled `ambiguous_currency`. The phase 02 baselines are re-summarised from their saved per-document outcomes over the documents each comparison covers; no phase 02 run is repeated.

Two scorer facts the report must carry. First, one phase 02 scorer defect was found and fixed during phase 03: ground-truth dates load as strings and extracted dates are date objects, so an extracted date that matched the truth would have scored wrong. No saved phase 02 result changes, because none of them holds a comparison of an extracted date with a true date (`artifacts/phase03/phase02-date-outcomes-check.txt`: the synthetic runs have every document date missing, and the FATURA runs have only missing and flagged document dates). Second, in the train split 344 of 1,623 printed synthetic dates (21%) are valid under both day-first and month-first readings, and of the 1,046 numeric dates the truth reads day-first 522 times and month-first 524 times, so an extractor that never guesses must flag them. Date-field recall on the synthetic set is therefore capped near 79% for any such extractor, the phase 02 baselines included. The figure comes from the train split.

## 8. Selection rule (design D15 with amendment A1)

1. Score: the mean of three numbers from the screening runs, weighted equally: synthetic header micro-F1, synthetic priced-line F1 and FATURA-subset header micro-F1. The priced-line F1 uses the invoices and purchase orders only, because a goods-receipt line carries no total and can never match in the phase 02 scorer. The all-documents line F1 is reported next to it. Each model counts with its better prompt mode.
2. Eligibility: a configuration is ineligible if it cannot load and run offline on CUDA in BF16, if its run is incomplete, if it produced no valid reply, or if its warm p50 latency per page is over 20 seconds. If every configuration is over the latency cap, the cap is dropped and the report says so.
3. Ranking: take the best remaining score; everything within 0.02 of it forms a group; the smallest model in the group (then the lower warm p50) ranks next; repeat on the rest.
4. The fit probe runs down the ranking until a candidate passes: the first passing candidate is the primary. The probe is one LoRA forward and backward pass (r=16, alpha=32, gradient checkpointing, microbatch 1, BF16, the language-model Linear layers only) on a two-page train document with logits computed at the answer positions only. It passes with at least 3 GiB of device memory free at its peak, a finite loss, finite gradients and no spill into shared system memory. The fallback is the highest-ranked passing 2B-class model, or, when the primary is itself 2B-class, the next passing candidate.
5. The gate sets no accuracy bar. A weak result is reported as weak.

## 9. Budget check and estimates

After the 10-document timing run of each candidate and prompt mode, total GPU time is re-estimated as (sum over configurations of 417 pages times the warm p50 per page, plus 1400 pages times the largest warm p50) divided by 3600. The run goes ahead at 15 GPU hours or less. Above that, work stops and the user decides. The estimate also fails if any measured input reaches the input cap.

Every figure in this section is an estimate, not a result. The design estimated 10 to 13 GPU hours for this protocol before any model was timed. One thing was seen before registration and is disclosed here: the draft round with Qwen3.5-4B (20 train documents, zero-shot, budget M) had a warm median of 17.5 seconds per page, with a range of 11.7 to 29.7 seconds and a median of 413 output tokens. The latency cap in section 8 is 20 seconds, and it is applied as written.

## 10. What the report will say

The synthetic results are selection-set numbers and run optimistic. The OCR baseline is the untuned phase 02 system. Part of any date-field gain comes from parser coverage (the adapter reads month-name dates; `extract/dates.py` does not). FATURA is public, so pretraining contamination is possible; the synthetic set was generated for this project. FATURA has 8 validation templates, so differences between candidates rest on 8 layouts, and the bootstrap interval is too narrow because documents inside a template are correlated. Localisation is not available for a VLM. The thinking mode is off for every run. Failure examples show the field, the expected value and the model output, for synthetic and FATURA documents only.

## 11. Amendments

None.
