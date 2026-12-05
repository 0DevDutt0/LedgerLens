# Phase 03 base VLM baseline (numbers only)

Status: the three zero-shot configurations were run on the screening documents, the pre-registered rule picked Qwen3.5-2B, and that model then ran on all 1,600 FATURA validation pages. The determinism and timing controls are done. Few-shot prompting was staged out and not run. The failure examples quote synthetic and FATURA field values; no other document text appears here.

## Result in brief

- Qwen3.5-2B, zero-shot, pixel budget M, reads FATURA headers at micro-F1 0.977 on all 1,600 validation pages and synthetic headers at 0.961 on the 202 validation documents. The untuned phase 02 OCR baseline scores 0.335 and 0.428 on the same documents.
- All 1,802 replies (1,600 FATURA pages and 202 synthetic documents) were valid JSON on the first attempt. There were no retries, no truncations and no spill into shared system memory.
- It is slower than the OCR baseline: a warm median of 10.72 s per FATURA page against 2.67 s for OCR, which runs on the CPU.
- The largest error is one pattern. 142 of 1,600 FATURA invoice numbers (8.9%) came back with the printed label in front, such as `INVOICE # 7775-094`. FATURA annotates the field with that label, and the phase 02 truth builder strips it from the expected value while nothing strips it from the reply. Every other FATURA header field together has 9 wrong values.
- Qwen3.5-2B is ranked first by the tie rule, not by accuracy. Qwen3-VL-4B scored higher (0.973 against 0.965). The 2B is the primary base model for phase 04 and Qwen3-VL-4B is the fallback.

## What was run

| Name | Repository | Revision | Licence | Use |
|---|---|---|---|---|
| qwen3.5-2b | `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | Apache-2.0 | screened, full FATURA run, primary |
| qwen3-vl-4b | `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0 | screened, fallback |
| qwen3.5-4b | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Apache-2.0 | screened, pixel-budget test |
| qwen3.5-0.8b | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | Apache-2.0 | GPU proof and fit-probe mechanics only |

- Prompt and decoding: the frozen zero-shot instruction (SHA-256 `78a6315899d5dda77c67ecafb79eeb2d0ea098e523662a051c3a792ea5ba0d86`, run fingerprint `2d8e63186d9b27d989ec725aced4435d0c347e7ee74b965159483aaa08821c2e`), greedy decoding, at most 2,048 new tokens and 120 s per call, seed 0, thinking mode off. BF16 weights, SDPA attention, no quantisation, `use_kernels=False`.
- Pixel budget M, 1,048,576 to 2,359,296 pixels per page, chosen before the validation runs by a 60-document train-split test on Qwen3.5-4B (`artifacts/phase03/pixel-test.json`) and applied unchanged to the other models.
- Offline: `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `USE_HUB_KERNELS=NO` are set before transformers loads. The GPU proof ran with the network blocked and saw 0 blocked attempts (`artifacts/phase03/gpu-proof.json`).
- Hardware and libraries: NVIDIA GeForce RTX 5090 Laptop GPU, compute capability 12.0, 24 GB; torch 2.14.1+cu130 (CUDA 13.0), transformers 5.25.1, huggingface_hub 2.5.0, peft 0.22.0, pillow 13.0.0, pydantic 2.14.4, numpy 2.5.4, scipy 1.18.1, psutil 7.2.2, accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.23.3, flash-linear-attention 0.6.1. `causal_conv1d` is not installed and falls back to PyTorch on every run.
- Machine state for the timed runs: GPU clocks locked with `nvidia-smi -lgc 1800,1800` and AC power throughout. Windows Update was paused from 2026-12-05 22:00 until 2027-01-01, so it was not paused during the screening runs.
- Split: validation only. The calibration split and the sealed locked test were not read.
- Synthetic validation: 202 documents (69 invoices, 65 purchase orders, 68 goods receipts; 15 with two pages). Index SHA-256 `21d5d91da39b149dae71b821c3d09b915202574ed2b20d1bd1064d84264b4f6`.
- FATURA validation: 1,600 pages from 8 templates (200 each), header labels only. Index SHA-256 `14281f95984d69c80b00c95ca7b1251953c83c2a77bc91aec890d8f00a69b21e`. The screening subset is 200 of those pages (25 per template, seed 0), SHA-256 `74b3a6601b8019603649d5df60fa98e5a916a9ed8ce370da665e5b4f5d756230`. The other 1,400 pages are called "not in screening" below.
- Scoring: the phase 02 scorer and truth builders (`docs/evaluation/phase02-scoring.md`). The baselines are the saved phase 02 outcomes, re-summarised over the same document IDs as each VLM row; no phase 02 run was repeated.
- Code: branch `phase-03-vlm-selection`, commits `8333da6` (runtime, harness, selection tooling, tests) and `f6c98b5`. The screening summaries record HEAD `8333da6` and the full-run summary records `f6c98b5`, each with one uncommitted file (the count is recorded, the name is not). Today `git diff HEAD -- src scripts tests configs` is empty, and each file listed below was last modified before the first surviving run record. SHA-256 prefixes of the working-tree files: `scripts/run_vlm_benchmark.py` 6f12ba78a1, `scripts/summarise_phase03.py` 3b19413612, `src/ledgerlens/vlm/runtime.py` f81627d546, `route.py` 043c373365, `parse.py` bc1eb7b004, `mapping.py` 26e4ce5eb2, `prompts.py` b8946e12ea, `schema.py` 592fd5e550, `src/ledgerlens/eval/scorer.py` aff5ea34ea, `configs/vlm_candidates.json` 058555977b.
- Outputs: `artifacts/phase03/` (git-ignored): `summary-*.json`, `runs/`, `selection.json`, `report-tables.md`.

## Selection (screening documents: 202 synthetic and 200 FATURA)

The score is the mean of synthetic header micro-F1, synthetic priced-line F1 and FATURA-subset header micro-F1. The priced-line F1 covers invoices and purchase orders only (design amendment A1), because a goods-receipt line carries no total and cannot match in the phase 02 scorer.

| Model | Synthetic header F1 | Synthetic priced-line F1 | FATURA-subset header F1 | Score | Warm p50 s per page (both sets pooled) | Valid on first try | Peak reserved MiB | Spilled |
|---|---|---|---|---|---|---|---|---|
| qwen3.5-2b | 0.961 | 0.957 | 0.976 | 0.965 | 10.12 | 402 of 402 | 5,338 | 0 |
| qwen3-vl-4b | 0.975 | 0.942 | 1.000 | 0.973 | 12.59 | 402 of 402 | 10,338 | 0 |
| qwen3.5-4b | 0.971 | 0.937 | 0.998 | 0.969 | 13.28 | 402 of 402 | 9,910 | 0 |

No configuration was over the 20 s latency cap, so none was ineligible. The three scores lie within 0.008 of each other. The rule puts everything within 0.02 of the best score into one group and ranks the smallest model in the group first, breaking ties by the lower warm p50. That gives 1 qwen3.5-2b, 2 qwen3-vl-4b, 3 qwen3.5-4b, which is a tie-rule outcome and not an accuracy win. A paired bootstrap over documents puts the 2B below Qwen3-VL-4B by 0.014 on synthetic header F1 (95% interval 0.009 to 0.020) and by 0.024 on the FATURA subset (0.015 to 0.035); the intervals are too narrow because pages of one template are correlated and there are only 8 templates. The 2B is ahead on priced-line F1.

Fit probe (budget M, 5,000 tokens of which 4,160 are image tokens, LoRA r=16, alpha=32, gradient checkpointing, microbatch 1, loss at the answer positions only; pass needs 3 GiB free at the peak, a finite loss and gradients, and no spill):

| Model | Result | Peak reserved | Headroom | Trainable parameters | Step time |
|---|---|---|---|---|---|
| qwen3.5-2b | pass | 6.77 GiB | 15.84 GiB | 16.8 million | 82.1 s first step (most likely one-off kernel compilation), 3.13 s on a repeat with the same loss, 0.0276558 |
| qwen3-vl-4b | pass | 11.65 GiB | 10.95 GiB | 33.0 million | 5.9 s, one run |

Qwen3.5-4B was not probed because the 2B passed first. Qwen3-VL-2B (stage 3) was never downloaded because Qwen3-VL-4B ranked below the Qwen3.5-2B. Computing the loss over the full sequence is too costly on this GPU: on the 0.8B it reserved 19.16 GiB at 5,000 tokens against 4.08 GiB at the answer positions only.

## Qwen3.5-2B on FATURA (header labels only)

| System | Pages | Header P | Header R | Header F1 | Abstention | Warm p50 s per page |
|---|---|---|---|---|---|---|
| qwen3.5-2b, screening subset | 200 | 0.976 | 0.976 | 0.976 | 1.0% | 10.13 |
| qwen3.5-2b, not in screening | 1,400 | 0.977 | 0.977 | 0.977 | 1.9% | 10.74 |
| qwen3.5-2b, all | 1,600 | 0.977 | 0.977 | 0.977 | 1.8% | 10.72 |
| OCR baseline, screening subset | 200 | 0.893 | 0.184 | 0.305 | 28.5% | 2.67 |
| OCR baseline, not in screening | 1,400 | 0.921 | 0.208 | 0.339 | 34.7% | 2.67 |
| OCR baseline, all | 1,600 | 0.918 | 0.205 | 0.335 | 33.9% | 2.67 |

The 1,400 pages outside the screening subset are the cleaner estimate: the subset helped pick the model, these did not. The 2B's score on them (0.977) matches its score on the subset (0.976). The paired bootstrap difference against the OCR baseline is 0.642 on all pages (95% interval 0.631 to 0.652) and 0.638 on the 1,400 (0.627 to 0.649); it is too narrow for the same reason as above.

Full run: 1,600 documents, 6,420 correct, 151 wrong, 0 missing, 0 flagged, 0 extra. Classification: 1,571 of 1,572 labelled documents right (one invoice read as a goods receipt), 28 abstentions (invoice to unknown). Tokens: 2,547,200 input (1,684,800 image), 697,587 output. Latency: cold 10.89 s, warm p50 10.72 s, warm p95 14.29 s. Memory: peak reserved 4,664 MiB of 24,435 MiB, peak resident 2,261 MiB, 0 spilled documents. Wall time for the 1,400 pages run in the last process: 14,855 s (4.13 h).

Header outcomes per field, all 1,600 pages. Unscored follows the phase 02 FATURA scope (`docs/evaluation/phase02-scoring.md`); money printed with a bare "$" is one of the unscored cases.

| Field | Correct | Wrong | Unscored |
|---|---|---|---|
| supplier_name | 1,199 | 1 | 400 |
| document_number | 1,458 | 142 | 0 |
| document_date | 1,600 | 0 | 0 |
| due_date | 999 | 1 | 600 |
| subtotal | 526 | 2 | 1,072 |
| tax_total | 124 | 0 | 1,476 |
| total | 514 | 5 | 1,081 |
| supplier_tax_id, po_reference, currency | 0 | 0 | 1,600 each |

Header micro-F1 per template:

| Template | OCR baseline | qwen3.5-2b |
|---|---|---|
| Template10 | 0.307 | 0.972 |
| Template18 | 0.350 | 0.976 |
| Template19 | 0.305 | 0.960 |
| Template25 | 0.379 | 0.960 |
| Template26 | 0.131 | 0.991 |
| Template30 | 0.229 | 0.991 |
| Template36 | 0.400 | 0.994 |
| Template45 | 0.526 | 0.990 |

FATURA labels no line items, so there is no line-level evaluation from FATURA.

## Qwen3.5-2B on the synthetic validation set (selection set, so these numbers run optimistic)

| Measure | qwen3.5-2b | Native baseline | OCR baseline |
|---|---|---|---|
| Header micro precision / recall / F1 | 0.980 / 0.943 / 0.961 | 0.882 / 0.336 / 0.487 | 0.820 / 0.290 / 0.428 |
| Header outcomes: correct / wrong / missing / flagged / extra | 1,451 / 25 / 9 / 53 / 5 | 517 / 4 / 1,017 / 0 / 65 | 446 / 36 / 1,016 / 40 / 62 |
| Line F1, all 202 documents (matched / extra / missing) | 0.633 (382 / 221 / 221) | 0.604 (369 / 249 / 234) | 0.604 (369 / 249 / 234) |
| Line F1, priced documents only (134 invoices and purchase orders) | 0.957 (382 / 17 / 17) | 0.908 | 0.908 |
| Line field accuracy on matched pairs | 0.995 | 0.816 | 0.786 |
| Classification: labelled / accuracy among them / abstention | 200 / 100% / 1.0% | 68 / 100% / 66.3% | 68 / 100% / 66.3% |
| Latency per page: p50 / p95 | 9.94 s / 13.23 s | 0.28 s / 0.29 s | 4.17 s / 4.76 s |

The all-documents line F1 is low for every system for one reason: the 68 goods receipts add 204 extra and 204 missing lines to the 2B's counts (221 of each in total, 17 of each on priced documents), because their lines carry no total and cannot match in the scorer. Header micro-F1 by document kind (native / OCR / qwen3.5-2b): goods receipt 0.333 / 0.230 / 0.958, invoice 0.543 / 0.503 / 0.958, purchase order 0.500 / 0.444 / 0.967. The paired bootstrap difference is 0.474 against native (0.463 to 0.487) and 0.533 against OCR (0.516 to 0.551).

Currency audit on the 6 synthetic documents labelled `ambiguous_currency`: qwen3.5-2b returned a definite currency on 3 and none on 3; qwen3-vl-4b the same, 3 and 3; qwen3.5-4b 2 and 4. No reply was missing or invalid.

## Failure examples

The rule was fixed before looking: the first three cases per field and outcome in document-ID order (`artifacts/phase03/failure-examples.txt`, script `failure_examples.py`). The full tables of counts are in that file.

FATURA, qwen3.5-2b:

| Document | Field | Expected | Reply |
|---|---|---|---|
| Template10_Instance104 | document_number | 7775-094 | INVOICE # 7775-094 |
| Template10_Instance106 | document_number | 0923-334 | INVOICE 0923-334 |
| Template10_Instance111 | document_number | 9201-095 | INVOICE ID 9201-095 |
| Template26_Instance45 | due_date | 05-Jul-2002 | 05-Jul-2022 |
| Template36_Instance124 | subtotal | 428.47 EUR | 424.57 EUR |
| Template36_Instance73 | subtotal | 305.34 USD | 301.50 USD |
| Template26_Instance90 | supplier_name | Jensen Group | Christopher Mullins |
| Template10_Instance115 | total | 1055.08 USD | 1082.48 |
| Template10_Instance136 | total | 875.04 USD | 888.77 |
| Template10_Instance140 | total | 537.93 USD | 559.74 |

All 142 document_number errors have the same shape: the expected number is the end of the reply and a label sits in front of it. The four prefixes are `INVOICE ID ` (69 pages), `INVOICE # ` (60), `INVOICE ` (10) and `INVOICE #` (3). In 129 of the 142 the reply is exactly the text FATURA annotates for the field, label included; 10 more shortened the annotated `INVOICE ID n` to `INVOICE n`, and 3 dropped the space after `#`. The phase 02 truth builder removes that label from the expected value (a closed phrase list for `INVOICE ID` and `INVOICE NUMBER`, then the text after the last `:` or `#`), and the scorer does not strip labels from replies, so these count as wrong. They were not rescored. The errors by template, out of 200 pages each: Template25 43, Template19 32, Template18 28, Template10 21, Template45 7, Template26 5, Template30 5, Template36 1. The other 9 wrong values (supplier_name 1, due_date 1, subtotal 2, total 5) are single misreads of a name, a year or a number.

Synthetic, qwen3.5-2b:

| Document | Field (outcome) | Expected | Reply |
|---|---|---|---|
| TX-ANY-219060-PO | supplier_name (wrong) | Tessaro Industrial Inc | Tessaró Industrial Inc |
| TX-ANY-410966-PO | supplier_name (wrong) | Tessaro Supply Co | Tessaró Supply Co |
| TX-ANY-413620-GR1 | supplier_name (wrong) | Kerrowen Components LLC | Kerowen Components LLC |
| TX-ANY-445693-INV1 | currency (wrong) | USD | EUR |
| TX-ANY-515990-INV1 | total (wrong) | 31382.87 EUR | €31,382.87, with currency USD |
| TX-ANY-247153-INV1 | total (missing) | 28829.46 USD | $28,829.46, with currency $ |
| TX-ANY-693989-INV1 | total (missing) | 42087.28 GBP | £42,087.28, with currency £ |
| TX-ANY-194770-PO | po_reference (extra) | no value | PO-194770 |
| TX-ANY-192838-GR1 | document_date (flagged) | 2026-06-11 | 11.06.2026 |
| TX-ANY-390854-INV1 | due_date (flagged) | 2026-10-11 | 11.10.2026 |

What the counts say (202 documents): supplier_name has 17 wrong values, the largest group; the three shown are one-letter changes to look-alike supplier names. Of the 5 documents labelled `currency_mismatch`, 4 had an error. In those 4 the stated currency is USD and the amounts are in euros, and each reply followed one of the two (two took EUR from the amounts, two copied USD and kept the € amounts), never both correctly. In the 6 `ambiguous_currency` documents, 3 replies carried only a currency symbol ($ or £); those 3 documents lost their subtotal, tax total and total as missing (9 fields). 39 document dates and 14 due dates are flagged; all 53 are numeric dates in which both parts are 12 or less, so they read day-first and month-first, and the adapter flags them instead of guessing (protocol section 7). 5 purchase orders have a po_reference in the reply where the truth has none; in the three shown it is the document's own PO number.

## Controls

- Determinism: 10 train documents run twice gave byte-identical replies on 10 of 10 (`determinism-qwen3.5-2b-zero_shot-M.json`).
- Rerun across the long run: the timing control (below) reran 10 pages after the full run, and all 10 replies, token counts and outcomes matched the saved records.
- Clock lock: every telemetry sample of every run has the SM clock between 1,740 and 1,792 MHz (limit 1,810) and AC power on; the audit printed `CLOCKS: PASS` on 2026-12-06 (`artifacts/phase03/clock-check.txt`).
- Timing control (`timing-control.json`, script `timing_control.py`): after the full run, a clock probe read 1,792 MHz (locked), one warm-up page was discarded, and 5 pages from the early warm part of the full run were rerun, picked by a rule fixed in the script (the 26th warm record the full-run process wrote, then every 40th). Median seconds per page: 10.79 in the long run, 11.00 on the rerun, drift +2.0%, under the 15% limit. The saved records were checked unchanged afterwards.
- A slow stretch inside the full run. Windows of 25 warm pages in write order show 8 consecutive windows (pages written 2026-12-06 01:04:27 to 01:47:08, 200 pages) at about 33 output tokens a second instead of the 40 to 44 seen in every other window. The GPU drew about 49.5 W instead of about 57 W, while the SM clock (1,762 to 1,770 MHz), temperature (66 to 68 degrees C) and AC power did not change. The warm median is 12.35 s inside the stretch and 10.53 s outside it (1,398 pages); over all 1,598 warm pages it is 10.72 s. The cause is unknown. Five pages of that stretch rerun in the normal state took a median 11.18 s instead of 14.69 s (-23.9%) with byte-identical replies, so the machine changed and the pages did not (`slow-stretch.txt`, and the diagnostic group in `timing-control.json`, which is not part of the 15% test). The clock audit flags this run (window spread 1.64, above its 1.5 line); the screening runs did not change state inside themselves (spread 1.24 to 1.34).

## Disclosures

- Staging. The protocol registered six configurations (three models, zero-shot and few-shot). The timing runs estimated 32.29 GPU hours for all six, over the 15-hour limit. On 2026-12-05 the owner approved running the three zero-shot configurations first and then the winner's full FATURA run. Few-shot was therefore never run: no few-shot accuracy exists, and the selection rests on zero-shot results only. Measured wall time: 5.97 h for the screening stage (including the superseded run and four records written before the restart) and 4.13 h for the full run, 10.10 h in all; timing runs, the pixel test, the fit probes and the controls are not in that sum.
- A Windows Update restart at 02:14 on 2026-12-05 killed the first run of the driver and reset the clock lock. The user re-locked at 02:34 and the driver resumed at 02:39. Windows Update was paused on the evening of 2026-12-05 (22:00), before the full run started. The 4B FATURA summary shows 196 documents executed in the resumed process; the other 4 were written before the restart.
- Two timing states. Before the restart, the Qwen3.5-4B synthetic run took 28.6 s per page at the median and the first FATURA pages 35 to 46 s; after it, the same model took 12.5 to 13.3 s. The cause was not found. The outputs of the re-run match the slow run byte for byte on 202 of 202 documents. The slow run is kept in `artifacts/phase03/superseded-slowstate/`, and the figures in this file use the re-run, so every configuration of the comparison sits in the fast state. The full run's slow stretch above looks like a smaller, shorter case of the same thing, but that is not established.
- The collapse seen in the first timing runs was traced, by sampling, to the CPU being clamped by the laptop's shared power budget once the GPU runs hot; the clock lock removed it. That trace was not confirmed by a controlled test and may not explain the later slowdowns. The pixel test and the first timings ran before flash-linear-attention 0.6.1 was installed (2026-12-04 22:08) and used the PyTorch fallback; every surviving validation record was written after the install. `causal_conv1d` stays on the fallback everywhere.
- Latencies hold for this machine in this state (locked clocks, AC power, nothing else heavy running) and are not a general speed claim.
- Cold records: the first call of each process is marked cold and left out of the warm latency figures. The 2B's 1,600 FATURA records hold 2 of them, one for the screening process and one for the full-run process.
- A scorer defect found during this phase (string truth dates compared with date objects) was fixed in `src/ledgerlens/eval/scorer.py`. No saved phase 02 result changes (`artifacts/phase03/phase02-date-outcomes-check.txt`).
- The pixel budget was chosen on Qwen3.5-4B and applied to the other models without a test of their own.
- Failure modes are measured, not fixed. Fixing them on the validation split would be development use of it.

## Limits

- The synthetic documents are the selection set and were generated for this project, so their scores run optimistic. They are not evidence about real invoices.
- FATURA is public, so the models may have seen it; the screening scores sit near the ceiling (Qwen3-VL-4B scored 1.000). FATURA has 8 validation templates, so differences between candidates rest on 8 layouts, and another 200-page subset could reorder the three candidates.
- The OCR baseline is the untuned phase 02 system. Part of any date-field gain comes from parser coverage: the VLM adapter reads month-name dates and `extract/dates.py` does not.
- Localisation is not available for a VLM, so there is no box or evidence result here.
- The FATURA scope is the phase 02 one: header labels only, money printed with a bare "$" unscored, `AMOUNT_DUE` unmapped, currency unscored.
- Date-field recall on the synthetic set is capped near 79% for any extractor that does not guess ambiguous numeric dates (21% of printed train-split dates read both ways).
- This phase sets no accuracy bar; the numbers are the base-model baseline that phase 04 will be compared against. Nothing here is a claim about extraction quality on real documents. In LedgerLens a model only proposes values, and deterministic policies decide export eligibility.

## Reproduce

```
LedgerLens\Scripts\python.exe scripts\fetch_vlm_models.py
LedgerLens\Scripts\python.exe scripts\vlm_dev.py pixel-test --model qwen3.5-4b
LedgerLens\Scripts\python.exe scripts\run_vlm_benchmark.py --dataset synthetic --model qwen3.5-2b --mode zero_shot --budget M --subset all
LedgerLens\Scripts\python.exe scripts\run_vlm_benchmark.py --dataset fatura --model qwen3.5-2b --mode zero_shot --budget M --subset all
LedgerLens\Scripts\python.exe scripts\vlm_fit_probe.py --model qwen3.5-2b --budget M
LedgerLens\Scripts\python.exe scripts\vlm_dev.py determinism --model qwen3.5-2b --mode zero_shot --budget M
LedgerLens\Scripts\python.exe scripts\summarise_phase03.py --stage final
LedgerLens\Scripts\python.exe -I artifacts\phase03\clock_guard.py audit
LedgerLens\Scripts\python.exe artifacts\phase03\timing_control.py
```

Lock the GPU clocks first in an administrator terminal (`nvidia-smi -lgc 1800,1800`; undo with `nvidia-smi -rgc`) and read the model revisions from `configs/vlm_candidates.json`. The screening runs repeat the two `run_vlm_benchmark.py` lines for each model, with `--subset screening` for FATURA.
